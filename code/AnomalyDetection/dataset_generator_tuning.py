
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.cluster import BisectingKMeans, KMeans, MiniBatchKMeans
from sklearn.covariance import LedoitWolf, OAS
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler


HERE = Path(__file__).resolve()
EXPERIMENT_ROOT = HERE.parents[1]
if str(EXPERIMENT_ROOT) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_ROOT))

from AnomalyDetection.utils import sha256_file, str2bool, write_json  # noqa: E402


EPS = 1e-6


def feature_columns(frame: pd.DataFrame) -> list[str]:
    columns = [c for c in frame.columns if str(c).startswith("combined_")]
    columns.sort(key=lambda c: int(str(c).split("_")[-1]))
    if not columns:
        raise ValueError("No combined_* embedding columns found")
    expected = [f"combined_{i}" for i in range(len(columns))]
    if columns != expected:
        raise ValueError("Embedding columns are incomplete or out of order")
    return columns


def read_embedding(path: Path) -> tuple[pd.DataFrame, list[str], np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(f"Embedding CSV not found: {path}")
    frame = pd.read_csv(path)
    columns = feature_columns(frame)
    values = frame[columns].to_numpy(dtype=np.float32, copy=True)
    if not np.isfinite(values).all():
        bad = np.argwhere(~np.isfinite(values))[:10].tolist()
        raise ValueError(f"NaN/Inf in embedding {path}; first positions={bad}")
    return frame, columns, values


def effective_cluster_max_iter(args: argparse.Namespace) -> int:
    if args.cluster_method == "bisecting_kmeans":
        return args.bisecting_max_iter
    if args.cluster_method == "gmm_diag":
        return args.gmm_max_iter
    return args.iters


def make_config_tag(args: argparse.Namespace) -> str:
    pca_tag = "pca0" if args.pca_dim == 0 else f"pca{args.pca_dim}"
    whiten_tag = "white" if args.pca_whiten else "nowhite"
    scaler_tag = args.scaler_type.lower()
    cov_tag = args.covariance_method.lower()
    return (
        f"{args.cluster_method}_{scaler_tag}_{pca_tag}_{whiten_tag}_"
        f"k{args.num_clusters}_{cov_tag}_iters{effective_cluster_max_iter(args)}"
    )


def make_scaler(args: argparse.Namespace):
    if args.scaler_type == "none":
        return None
    if args.scaler_type == "minmax":
        return MinMaxScaler()
    if args.scaler_type == "standard":
        return StandardScaler()
    if args.scaler_type == "robust":
        return RobustScaler()
    raise ValueError(f"Unsupported scaler_type: {args.scaler_type}")


def fit_preprocessor(train_values: np.ndarray, artifact_dir: Path, args: argparse.Namespace) -> tuple[Any, Any, np.ndarray]:
    scaler = make_scaler(args)
    values = scaler.fit_transform(train_values) if scaler is not None else train_values
    values = np.asarray(values, dtype=np.float32)

    pca = None
    if args.pca_dim and args.pca_dim > 0:
        if args.pca_dim >= values.shape[1]:
            raise ValueError(
                f"pca_dim={args.pca_dim} must be smaller than embedding dim={values.shape[1]}"
            )
        pca = PCA(n_components=args.pca_dim, whiten=args.pca_whiten, random_state=args.split_seed)
        values = pca.fit_transform(values)
        values = np.asarray(values, dtype=np.float32)

    if scaler is not None:
        joblib.dump(scaler, artifact_dir / f"embedding_{args.scaler_type}_scaler.joblib")
    if pca is not None:
        joblib.dump(pca, artifact_dir / "embedding_pca.joblib")
    return scaler, pca, values


def transform_preprocessor(values: np.ndarray, scaler, pca) -> np.ndarray:
    transformed = scaler.transform(values) if scaler is not None else values
    transformed = np.asarray(transformed, dtype=np.float32)
    if pca is not None:
        transformed = pca.transform(transformed)
        transformed = np.asarray(transformed, dtype=np.float32)
    return transformed


def fit_clusterer(values: np.ndarray, artifact_dir: Path, args: argparse.Namespace):
    print(
        f"Fitting clusterer={args.cluster_method}: rows={len(values)} dim={values.shape[1]} k={args.num_clusters}",
        flush=True,
    )
    if args.cluster_method == "kmeans":
        clusterer = KMeans(
            n_clusters=args.num_clusters,
            max_iter=args.iters,
            random_state=args.split_seed,
            n_init=args.n_init,
            verbose=args.kmeans_verbose,
        )
    elif args.cluster_method == "minibatch_kmeans":
        clusterer = MiniBatchKMeans(
            n_clusters=args.num_clusters,
            max_iter=args.iters,
            random_state=args.split_seed,
            n_init=args.n_init,
            batch_size=args.minibatch_size,
            verbose=args.kmeans_verbose,
        )
    elif args.cluster_method == "bisecting_kmeans":
        clusterer = BisectingKMeans(
            n_clusters=args.num_clusters,
            init=args.bisecting_init,
            max_iter=args.bisecting_max_iter,
            random_state=args.split_seed,
            n_init=args.bisecting_n_init,
            tol=args.bisecting_tol,
            bisecting_strategy=args.bisecting_strategy,
            verbose=args.kmeans_verbose,
        )
    elif args.cluster_method == "gmm_diag":
        clusterer = GaussianMixture(
            n_components=args.num_clusters,
            covariance_type="diag",
            max_iter=args.gmm_max_iter,
            random_state=args.split_seed,
            n_init=args.gmm_n_init,
            tol=args.gmm_tol,
            reg_covar=args.gmm_reg_covar,
            init_params=args.gmm_init_params,
            verbose=args.kmeans_verbose,
        )
    else:
        raise ValueError(f"Unsupported cluster_method: {args.cluster_method}")

    labels = clusterer.fit_predict(values)
    joblib.dump(clusterer, artifact_dir / "clusterer.joblib")
    return clusterer, labels


def get_centroids(clusterer) -> np.ndarray:
    if hasattr(clusterer, "cluster_centers_"):
        return np.asarray(clusterer.cluster_centers_, dtype=np.float32)
    if hasattr(clusterer, "means_"):
        return np.asarray(clusterer.means_, dtype=np.float32)
    raise ValueError(f"Cannot obtain centroids from clusterer={type(clusterer)}")


def predict_cluster(clusterer, values: np.ndarray) -> np.ndarray:
    labels = clusterer.predict(values)
    return np.asarray(labels, dtype=np.int64)


def _fit_precision_matrix(points: np.ndarray, method: str, global_values: np.ndarray, diag_eps: float):
    if len(points) < 2:
        print(
            f"Warning: cluster has {len(points)} sample; falling back to global {method} covariance",
            flush=True,
        )
        if method == "ledoitwolf":
            estimator = LedoitWolf(assume_centered=False).fit(global_values)
            return "matrix", np.asarray(estimator.precision_, dtype=np.float32)
        if method == "oas":
            estimator = OAS(assume_centered=False).fit(global_values)
            return "matrix", np.asarray(estimator.precision_, dtype=np.float32)
        var = np.var(global_values, axis=0) + diag_eps
        return "diagonal", (1.0 / var).astype(np.float32)

    if method == "ledoitwolf":
        estimator = LedoitWolf(assume_centered=False).fit(points)
        return "matrix", np.asarray(estimator.precision_, dtype=np.float32)
    if method == "oas":
        estimator = OAS(assume_centered=False).fit(points)
        return "matrix", np.asarray(estimator.precision_, dtype=np.float32)
    if method == "diagonal":
        var = np.var(points, axis=0) + diag_eps
        return "diagonal", (1.0 / var).astype(np.float32)
    raise ValueError(f"Unsupported per-cluster covariance method: {method}")


def fit_precisions(values: np.ndarray, labels: np.ndarray, centroids: np.ndarray, artifact_dir: Path, args: argparse.Namespace):
    k = args.num_clusters
    cluster_sizes = np.asarray([int(np.sum(labels == cid)) for cid in range(k)], dtype=np.int64)

    if args.covariance_method == "tied":
        print("Fitting tied LedoitWolf covariance on all training embeddings", flush=True)
        estimator = LedoitWolf(assume_centered=False).fit(values)
        precision = np.asarray(estimator.precision_, dtype=np.float32)
        precision_kind = "tied_matrix"
    else:
        precisions = []
        precision_kind = None
        for cluster_id in range(k):
            cluster = values[labels == cluster_id]
            print(f"Fitting covariance={args.covariance_method} cluster={cluster_id} n={len(cluster)}", flush=True)
            kind, precision = _fit_precision_matrix(cluster, args.covariance_method, values, args.diag_eps)
            if precision_kind is None:
                precision_kind = kind
            elif precision_kind != kind:
                raise RuntimeError(
                    "Mixed precision kinds are not supported; use larger clusters or diagonal covariance"
                )
            if not np.isfinite(precision).all():
                raise ValueError(f"Non-finite precision for cluster={cluster_id}")
            precisions.append(precision)
        precision = np.stack(precisions)
        precision_kind = str(precision_kind)

    np.savez_compressed(
        artifact_dir / "cluster_precision.npz",
        precision=precision,
        precision_kind=np.asarray(precision_kind),
        centroids=np.asarray(centroids, dtype=np.float32),
        cluster_sizes=cluster_sizes,
    )
    return precision, precision_kind, cluster_sizes


def fit_artifacts(train_values: np.ndarray, artifact_dir: Path, args: argparse.Namespace):
    artifact_dir.mkdir(parents=True, exist_ok=True)
    scaler, pca, processed = fit_preprocessor(train_values, artifact_dir, args)
    clusterer, labels = fit_clusterer(processed, artifact_dir, args)
    centroids = get_centroids(clusterer)
    precision, precision_kind, cluster_sizes = fit_precisions(processed, labels, centroids, artifact_dir, args)
    return scaler, pca, clusterer, precision, precision_kind, processed, labels, cluster_sizes


def load_artifacts(artifact_dir: Path):
    manifest_path = artifact_dir / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for artifact in manifest.get("artifacts", {}).values():
            path = artifact_dir / Path(artifact["path"]).name
            if sha256_file(path) != artifact["sha256"]:
                raise RuntimeError(f"Artifact hash mismatch: {path}")
    else:
        manifest = {}

    scaler = None
    scaler_type = manifest.get("scaler_type")
    if scaler_type and scaler_type != "none":
        scaler = joblib.load(artifact_dir / f"embedding_{scaler_type}_scaler.joblib")
    else:
        candidates = list(artifact_dir.glob("embedding_*_scaler.joblib"))
        if candidates:
            scaler = joblib.load(candidates[0])

    pca = joblib.load(artifact_dir / "embedding_pca.joblib") if (artifact_dir / "embedding_pca.joblib").exists() else None
    clusterer = joblib.load(artifact_dir / "clusterer.joblib")
    arrays = np.load(artifact_dir / "cluster_precision.npz")
    precision = arrays["precision"]
    precision_kind = str(arrays["precision_kind"])
    centroids = arrays["centroids"]
    if not np.allclose(centroids, get_centroids(clusterer), rtol=1e-5, atol=1e-6):
        raise RuntimeError("Centroids disagree between clusterer.joblib and NPZ")
    return scaler, pca, clusterer, precision, precision_kind


def mahalanobis_features(
    values: np.ndarray,
    centroids: np.ndarray,
    precisions: np.ndarray,
    precision_kind: str,
    device: torch.device,
    chunk_size: int,
) -> np.ndarray:
    n = len(values)
    k = len(centroids)
    output = np.empty((n, k), dtype=np.float32)
    centers_t = torch.as_tensor(centroids, dtype=torch.float32, device=device)

    with torch.no_grad():
        if precision_kind == "matrix":
            precision_t = torch.as_tensor(precisions, dtype=torch.float32, device=device)
            for start in range(0, n, chunk_size):
                end = min(start + chunk_size, n)
                x = torch.as_tensor(values[start:end], dtype=torch.float32, device=device)
                for cluster_id in range(k):
                    delta = x - centers_t[cluster_id]
                    squared = torch.sum((delta @ precision_t[cluster_id]) * delta, dim=1)
                    output[start:end, cluster_id] = torch.sqrt(torch.clamp(squared, min=0.0)).cpu().numpy()
                print(f"MD rows={end}/{n}", flush=True)
        elif precision_kind == "diagonal":
            precision_t = torch.as_tensor(precisions, dtype=torch.float32, device=device)
            for start in range(0, n, chunk_size):
                end = min(start + chunk_size, n)
                x = torch.as_tensor(values[start:end], dtype=torch.float32, device=device)
                for cluster_id in range(k):
                    delta = x - centers_t[cluster_id]
                    squared = torch.sum(delta * delta * precision_t[cluster_id], dim=1)
                    output[start:end, cluster_id] = torch.sqrt(torch.clamp(squared, min=0.0)).cpu().numpy()
                print(f"MD rows={end}/{n}", flush=True)
        elif precision_kind == "tied_matrix":
            precision_t = torch.as_tensor(precisions, dtype=torch.float32, device=device)
            for start in range(0, n, chunk_size):
                end = min(start + chunk_size, n)
                x = torch.as_tensor(values[start:end], dtype=torch.float32, device=device)
                for cluster_id in range(k):
                    delta = x - centers_t[cluster_id]
                    squared = torch.sum((delta @ precision_t) * delta, dim=1)
                    output[start:end, cluster_id] = torch.sqrt(torch.clamp(squared, min=0.0)).cpu().numpy()
                print(f"MD rows={end}/{n}", flush=True)
        else:
            raise ValueError(f"Unsupported precision_kind: {precision_kind}")

    if not np.isfinite(output).all():
        raise ValueError("Generated MD features contain NaN/Inf")
    return output


def transform_one(
    input_path: Path,
    output_path: Path,
    scaler,
    pca,
    clusterer,
    precisions: np.ndarray,
    precision_kind: str,
    args: argparse.Namespace,
):
    frame, _columns, values = read_embedding(input_path)
    processed = transform_preprocessor(values, scaler, pca)
    md = mahalanobis_features(
        processed,
        get_centroids(clusterer),
        precisions,
        precision_kind,
        torch.device(args.device),
        args.chunk_size,
    )
    if args.md_feature_prefix:
        md_columns = [f"{args.md_feature_prefix}{i}" for i in range(md.shape[1])]
    else:
        md_columns = [str(i) for i in range(md.shape[1])]
    result = pd.DataFrame(md, columns=md_columns)
    result["cluster_label"] = predict_cluster(clusterer, processed)

    for column in [
        "y_true",
        "y_pred",
        "SMILES",
        "uniprot|pfam",
        "record_id",
        "target",
        "source_id",
        "source_line",
        "activity_label",
        "canonical_smiles",
        "valid_smiles",
        "label_conflict",
        "Value",
        "Value_model",
        "pKi",
        "pKi_original",
        "pActivity",
        "measurement_type",
        "measurement_value_nM",
        "bindingdb_reactant_set_id",
        "target_name",
        "organism",
        "date_of_publication",
        "date_in_bindingdb",
    ]:
        if column in frame:
            result[column] = frame[column].to_numpy()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    return {"input": str(input_path), "output": str(output_path), "rows": len(result)}


def run_fit_transform(args: argparse.Namespace):
    embedding_dir = Path(args.embedding_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    artifact_dir = Path(args.artifact_dir).resolve()
    artifact_dir.mkdir(parents=True, exist_ok=True)

    paths = {
        split: embedding_dir / f"residual_attention_{split}_{args.data_split}_seed_{args.split_seed}_.csv"
        for split in ("train", "valid", "test")
    }
    _, columns, train_values = read_embedding(paths["train"])
    started = time.time()
    scaler, pca, clusterer, precisions, precision_kind, processed_train, labels, cluster_sizes = fit_artifacts(
        train_values, artifact_dir, args
    )

    config_tag = make_config_tag(args)
    outputs = {}
    for split, input_path in paths.items():
        output_path = output_dir / config_tag / f"md_dataset_{split}_{args.data_split}_seed_{args.split_seed}_{config_tag}.csv"
        outputs[split] = transform_one(
            input_path,
            output_path,
            scaler,
            pca,
            clusterer,
            precisions,
            precision_kind,
            args,
        )
        outputs[split]["sha256"] = sha256_file(output_path)

    artifact_files = {"clusterer": artifact_dir / "clusterer.joblib", "cluster_precision": artifact_dir / "cluster_precision.npz"}
    if scaler is not None:
        artifact_files["embedding_scaler"] = artifact_dir / f"embedding_{args.scaler_type}_scaler.joblib"
    if pca is not None:
        artifact_files["embedding_pca"] = artifact_dir / "embedding_pca.joblib"

    cluster_iter = getattr(clusterer, "n_iter_", None)
    manifest = {
        "mode": "fit_transform",
        "config_tag": config_tag,
        "split_seed": args.split_seed,
        "data_split": args.data_split,
        "num_clusters": args.num_clusters,
        "iters": effective_cluster_max_iter(args),
        "n_init": args.n_init,
        "scaler_type": args.scaler_type,
        "pca_dim": args.pca_dim,
        "pca_whiten": args.pca_whiten,
        "cluster_method": args.cluster_method,
        "bisecting_params": {
            "init": args.bisecting_init,
            "n_init": args.bisecting_n_init,
            "max_iter": args.bisecting_max_iter,
            "tol": args.bisecting_tol,
            "strategy": args.bisecting_strategy,
        } if args.cluster_method == "bisecting_kmeans" else None,
        "gmm_params": {
            "covariance_type": "diag",
            "init_params": args.gmm_init_params,
            "n_init": args.gmm_n_init,
            "max_iter": args.gmm_max_iter,
            "tol": args.gmm_tol,
            "reg_covar": args.gmm_reg_covar,
        } if args.cluster_method == "gmm_diag" else None,
        "cluster_converged": bool(clusterer.converged_) if hasattr(clusterer, "converged_") else None,
        "covariance_method": args.covariance_method,
        "precision_kind": precision_kind,
        "original_embedding_dim": len(columns),
        "transformed_embedding_dim": int(processed_train.shape[1]),
        "cluster_n_iter": int(cluster_iter) if cluster_iter is not None else None,
        "cluster_size_min": int(cluster_sizes.min()),
        "cluster_size_mean": float(cluster_sizes.mean()),
        "cluster_size_max": int(cluster_sizes.max()),
        "sklearn": sklearn.__version__,
        "torch": torch.__version__,
        "device": args.device,
        "train_embedding_sha256": sha256_file(paths["train"]),
        "artifacts": {name: {"path": path.name, "sha256": sha256_file(path)} for name, path in artifact_files.items()},
        "outputs": outputs,
        "elapsed_seconds": time.time() - started,
    }
    write_json(artifact_dir / "manifest.json", manifest)
    write_json(output_dir / config_tag / "manifest.json", manifest)


def run_transform(args: argparse.Namespace):
    if not args.input_path or not args.output_path:
        raise ValueError("transform mode requires --input_path and --output_path")
    scaler, pca, clusterer, precisions, precision_kind = load_artifacts(Path(args.artifact_dir))
    transform_one(
        Path(args.input_path),
        Path(args.output_path),
        scaler,
        pca,
        clusterer,
        precisions,
        precision_kind,
        args,
    )


def parse_args():
    parser = argparse.ArgumentParser(description="eMOSAIC MD dataset generator with scaler/PCA/covariance tuning")
    parser.add_argument("--mode", choices=["fit_transform", "transform"], required=True)
    parser.add_argument("--embedding_dir")
    parser.add_argument("--output_dir")
    parser.add_argument("--artifact_dir", required=True)
    parser.add_argument("--input_path")
    parser.add_argument("--output_path")
    parser.add_argument("--data_split", default="scaffold")
    parser.add_argument("--split_seed", type=int, required=True)
    parser.add_argument("--num_clusters", type=int, default=50)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--n_init", type=int, default=10)

    # Keep --scaling for older launch commands.
    parser.add_argument("--scaler_type", choices=["none", "minmax", "standard", "robust"], default="minmax")
    parser.add_argument("--scaling", type=str2bool, default=None, help="Legacy flag; if set, maps True->minmax, False->none unless --scaler_type is explicit")
    parser.add_argument("--pca_dim", type=int, default=0, help="0 disables PCA; recommended: 128 or 256")
    parser.add_argument("--pca_whiten", type=str2bool, default=False)
    parser.add_argument(
        "--cluster_method",
        choices=["kmeans", "minibatch_kmeans", "bisecting_kmeans", "gmm_diag"],
        default="kmeans",
    )
    parser.add_argument(
        "--bisecting_strategy",
        choices=["biggest_inertia", "largest_cluster"],
        default="largest_cluster",
    )
    parser.add_argument("--bisecting_init", choices=["random", "k-means++"], default="random")
    parser.add_argument("--bisecting_n_init", type=int, default=5)
    parser.add_argument("--bisecting_max_iter", type=int, default=100)
    parser.add_argument("--bisecting_tol", type=float, default=1e-4)
    parser.add_argument("--gmm_init_params", choices=["kmeans", "k-means++", "random", "random_from_data"], default="kmeans")
    parser.add_argument("--gmm_n_init", type=int, default=1)
    parser.add_argument("--gmm_max_iter", type=int, default=100)
    parser.add_argument("--gmm_tol", type=float, default=1e-3)
    parser.add_argument("--gmm_reg_covar", type=float, default=1e-6)
    parser.add_argument("--covariance_method", choices=["ledoitwolf", "oas", "diagonal", "tied"], default="ledoitwolf")
    parser.add_argument("--diag_eps", type=float, default=EPS)
    parser.add_argument("--minibatch_size", type=int, default=4096)
    parser.add_argument("--md_feature_prefix", default="", help="Use md_ for pairwise-head training with --feature_prefix md_; empty preserves original numeric columns")

    parser.add_argument("--chunk_size", type=int, default=512)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--kmeans_verbose", type=int, default=0)
    args = parser.parse_args()

    if args.scaling is not None and args.scaler_type == "minmax":
        args.scaler_type = "minmax" if args.scaling else "none"
    if args.num_clusters <= 0:
        raise ValueError("--num_clusters must be positive")
    if args.pca_dim < 0:
        raise ValueError("--pca_dim must be >= 0")
    if args.bisecting_n_init <= 0 or args.gmm_n_init <= 0:
        raise ValueError("cluster n_init values must be positive")
    if args.bisecting_max_iter <= 0 or args.gmm_max_iter <= 0:
        raise ValueError("cluster max_iter values must be positive")
    return args


def main():
    args = parse_args()
    if args.mode == "fit_transform":
        if not args.embedding_dir or not args.output_dir:
            raise ValueError("fit_transform requires --embedding_dir and --output_dir")
        run_fit_transform(args)
    else:
        run_transform(args)


if __name__ == "__main__":
    main()
