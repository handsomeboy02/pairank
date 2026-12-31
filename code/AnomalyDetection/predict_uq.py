from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch


HERE = Path(__file__).resolve()
EXPERIMENT_ROOT = HERE.parents[1]
if str(EXPERIMENT_ROOT) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_ROOT))

from AnomalyDetection.utils import build_head_model, get_head_config, sha256_file  # noqa: E402


def parse_method_dirs(values: list[str]) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for value in values:
        if "=" in value:
            method, path = value.split("=", 1)
        elif ":" in value:
            method, path = value.split(":", 1)
        else:
            raise ValueError(f"Invalid --method_dir entry: {value!r}; expected METHOD=PATH")
        method = method.strip()
        path = path.strip()
        if not method or not path:
            raise ValueError(f"Invalid --method_dir entry: {value!r}")
        out[method] = Path(path)
    return out


def resolve_artifact_path(config: dict, key: str, method_dir: Path, fallback_name: str) -> Path:
    raw = config.get(key)
    candidates = []
    if raw:
        candidates.append(method_dir / Path(raw).name)
    candidates.append(method_dir / fallback_name)
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"Could not resolve {key}; tried: {candidates}")


def apply_md_input_transform(x: np.ndarray, transform: str, md_dim: int) -> np.ndarray:
    if transform == "none":
        return x
    out = x.copy()
    md = out[:, :md_dim]
    if transform == "log1p":
        if np.any(md < -1):
            raise ValueError("log1p MD transform requires MD features >= -1")
        out[:, :md_dim] = np.log1p(np.clip(md, a_min=0.0, a_max=None)).astype(np.float32)
        return out
    raise ValueError(f"Unsupported md_input_transform in config: {transform}")


def predict_method(frame: pd.DataFrame, method_dir: Path, num_clusters: int, device):
    config = json.loads((method_dir / "config.json").read_text(encoding="utf-8"))
    md_columns = [str(i) for i in range(num_clusters)]
    x = frame[md_columns].to_numpy(dtype=np.float32, copy=True)
    if str(config["include_y_pred_flag"]) == "True":
        x = np.concatenate(
            [x, frame["y_pred"].to_numpy(dtype=np.float32)[:, None]], axis=1
        )
    x = apply_md_input_transform(x, str(config.get("md_input_transform", "none")), num_clusters)
    scaler_path = resolve_artifact_path(config, "md_standard_path", method_dir, "md_standard.joblib")
    checkpoint_path = resolve_artifact_path(config, "best_head_path", method_dir, "best_head.pt")
    if sha256_file(scaler_path) != config["md_standard_sha256"]:
        raise RuntimeError(f"Scaler hash mismatch: {scaler_path}")
    if sha256_file(checkpoint_path) != config["best_head_sha256"]:
        raise RuntimeError(f"Head hash mismatch: {checkpoint_path}")
    scaler = joblib.load(scaler_path)
    if isinstance(scaler, dict):
        if "scaler" not in scaler:
            raise KeyError(f"Scaler payload missing 'scaler': {scaler_path}")
        scaler = scaler["scaler"]
    if scaler is None:
        x = x.astype(np.float32, copy=False)
    else:
        x = scaler.transform(x).astype(np.float32, copy=False)
    payload = torch.load(checkpoint_path, map_location=device, weights_only=True)
    input_size = int(payload["input_size"])
    head_config = payload.get("head_config") or get_head_config(config, input_size=input_size)
    model = build_head_model(input_size=input_size, config=head_config).to(device)
    model.load_state_dict(payload["state_dict"], strict=True)
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(x), 8192):
            batch = torch.as_tensor(x[start : start + 8192], device=device)
            outputs.append(model(batch).squeeze(-1).cpu().numpy())
    return np.concatenate(outputs).astype(np.float64), config


def main() -> None:
    parser = argparse.ArgumentParser(description="Frozen UQ inference on an MD dataset")
    parser.add_argument("--input_md", type=Path, required=True)
    parser.add_argument("--run_dir", type=Path)
    parser.add_argument("--head_seed", type=int, default=1001)
    parser.add_argument("--methods", nargs="+", default=["pairwise"])
    parser.add_argument(
        "--method_dir",
        action="append",
        default=[],
        help=(
            "Explicit method directory, METHOD=PATH. Overrides --run_dir for that "
            "method and allows regression/pairwise heads from different roots."
        ),
    )
    parser.add_argument("--num_clusters", type=int, default=100)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if not args.method_dir and args.run_dir is None:
        parser.error("Specify --method_dir pairwise=PATH or --run_dir PATH")
    frame = pd.read_csv(args.input_md)
    keep = [
        column
        for column in [
            "y_true",
            "y_pred",
            "SMILES",
            "record_id",
            "target",
            "target_name",
            "activity_label",
            "Value",
            "Value_model",
            "pKi",
            "pKi_original",
            "pActivity",
            "measurement_type",
            "measurement_value_nM",
            "bindingdb_reactant_set_id",
            "canonical_smiles",
            "raw_SMILES",
            "label_conflict",
            "date_of_publication",
            "date_in_bindingdb",
        ]
        if column in frame.columns
    ]
    result = frame[keep].copy()
    manifests = {}
    device = torch.device(args.device)
    explicit_method_dirs = parse_method_dirs(args.method_dir)
    methods = list(explicit_method_dirs) if explicit_method_dirs else list(args.methods)
    for method in methods:
        method_dir = explicit_method_dirs.get(method)
        if method_dir is None:
            method_dir = args.run_dir / method / f"head_seed_{args.head_seed}"
        score, config = predict_method(frame, method_dir, args.num_clusters, device)
        result[f"risk_{method}"] = score
        manifests[method] = {
            "method_dir": str(method_dir),
            "split_seed": config["split_seed"],
            "head_seed": config["head_seed"],
        }
    if not np.isfinite(result[[f"risk_{m}" for m in methods]].to_numpy()).all():
        raise ValueError("UQ predictions contain NaN/Inf")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    (args.output.with_suffix(".manifest.json")).write_text(
        json.dumps({"input_md": str(args.input_md), "models": manifests}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
