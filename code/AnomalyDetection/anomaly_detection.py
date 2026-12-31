
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import joblib
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import RobustScaler, StandardScaler
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch.utils.data import DataLoader, TensorDataset

# Use full precision for matrix multiplications.
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
if hasattr(torch.backends.cuda.matmul, "allow_fp16_reduced_precision_reduction"):
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False

try:
    import sklearn.metrics as _sk_metrics

    if not hasattr(_sk_metrics, "root_mean_squared_error"):
        def _root_mean_squared_error(y_true, y_pred):
            return float(math.sqrt(mean_squared_error(y_true, y_pred)))

        _sk_metrics.root_mean_squared_error = _root_mean_squared_error
except Exception:
    _sk_metrics = None

HERE = Path(__file__).resolve()
CODE_DIR = None
for parent in HERE.parents:
    candidate = parent / "AnomalyDetection"
    if candidate.exists() and candidate.is_dir():
        CODE_DIR = parent
        break
if CODE_DIR is None:
    raise RuntimeError("Cannot find code/AnomalyDetection")
ANOMALY_DIR = CODE_DIR / "AnomalyDetection"
if str(ANOMALY_DIR) not in sys.path:
    sys.path.insert(0, str(ANOMALY_DIR))

from utils import build_head_model, get_head_config, load_and_split_data, sha256_file, str2bool  # noqa: E402


PRIMARY_COVERAGE = 0.15
COVERAGES = [PRIMARY_COVERAGE]
SPLIT_OFFSET = {"train": 0, "valid": 1, "test": 2, "test2019": 3}
EPS = 1e-12
def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        return torch.device("cuda")
    return torch.device("cpu")


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(math.sqrt(mean_squared_error(y_true, y_pred)))


def safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 2:
        return np.nan
    aa = a[mask]
    bb = b[mask]
    if np.std(aa) == 0 or np.std(bb) == 0:
        return np.nan
    return float(pearsonr(aa, bb)[0])


def safe_spearman(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 2:
        return np.nan
    aa = a[mask]
    bb = b[mask]
    if np.std(aa) == 0 or np.std(bb) == 0:
        return np.nan
    return float(spearmanr(aa, bb)[0])


def subset_affinity_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true = y_true[mask]
    y_pred = y_pred[mask]
    if len(y_true) == 0:
        return {"mae": np.nan, "rmse": np.nan, "pearson": np.nan, "spearman": np.nan}
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": rmse(y_true, y_pred),
        "pearson": safe_pearson(y_true, y_pred),
        "spearman": safe_spearman(y_true, y_pred),
    }


def get_retained_rejected_indices(score: np.ndarray, coverage: float) -> Tuple[np.ndarray, np.ndarray]:
    score = np.asarray(score, dtype=np.float64)
    n = len(score)
    order = np.argsort(score)
    k = min(max(int(round(n * coverage)), 1), n)
    retained_idx = order[:k]
    rejected_idx = order[k:]
    return retained_idx, rejected_idx


# The oracle uses observed errors for evaluation only.
def compute_ause(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    true_residue: np.ndarray,
    score: np.ndarray,
    metric: str,
    min_coverage: float = 0.05,
    n_steps: int = 96,
) -> float:
    if metric not in {"mae", "rmse"}:
        raise ValueError(f"Unsupported metric: {metric}")

    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    true_residue = np.asarray(true_residue, dtype=np.float64)
    score = np.asarray(score, dtype=np.float64)
    finite_mask = np.isfinite(y_true) & np.isfinite(y_pred) & np.isfinite(true_residue) & np.isfinite(score)
    y_true = y_true[finite_mask]
    y_pred = y_pred[finite_mask]
    true_residue = true_residue[finite_mask]
    score = score[finite_mask]

    n = len(score)
    if n == 0:
        return np.nan

    coverages = np.linspace(1.0, float(min_coverage), int(n_steps))
    reject_fractions = 1.0 - coverages
    ks = np.asarray([min(max(int(round(n * cov)), 1), n) for cov in coverages], dtype=np.int64)

    model_order = np.argsort(score)
    oracle_order = np.argsort(true_residue)

    diff = y_true - y_pred
    if metric == "mae":
        per_sample_error = np.abs(diff)
    else:
        per_sample_error = diff ** 2

    model_cumsum = np.cumsum(per_sample_error[model_order])
    oracle_cumsum = np.cumsum(per_sample_error[oracle_order])

    model_vals = model_cumsum[ks - 1] / ks
    oracle_vals = oracle_cumsum[ks - 1] / ks
    if metric == "rmse":
        model_vals = np.sqrt(model_vals)
        oracle_vals = np.sqrt(oracle_vals)

    sparsification_errors = model_vals - oracle_vals
    trapz = getattr(np, "trapezoid", np.trapz)
    return float(trapz(sparsification_errors, reject_fractions))


def detect_md_columns(cols: Sequence[str]) -> List[str]:
    out: List[str] = []
    for col in cols:
        s = str(col)
        low = s.lower()
        if s.isdigit() or low.startswith("md_") or low.startswith("distance_") or "mahalanobis" in low:
            out.append(s)
    return out


def ensure_true_residue(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "true_residue" not in out.columns:
        if {"y_true", "y_pred"}.issubset(out.columns):
            out["true_residue"] = (out["y_true"] - out["y_pred"]).abs()
        else:
            raise ValueError("CSV requires true_residue or both y_true and y_pred")
    return out


def load_features_and_target(df: pd.DataFrame, args: argparse.Namespace) -> Tuple[np.ndarray, np.ndarray, bool]:
    fallback = False
    df = ensure_true_residue(df)
    try:
        x, y = load_and_split_data(df, args)
        x = np.asarray(x, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        return x, y, fallback
    except Exception:
        fallback = True
        md_cols = detect_md_columns([str(c) for c in df.columns])
        if not md_cols:
            raise RuntimeError("Could not identify Mahalanobis distance columns")
        x = df[md_cols].to_numpy(dtype=np.float32)
        include_y_pred = str(args.include_y_pred_flag) == "True"
        if include_y_pred and "y_pred" in df.columns:
            x = np.concatenate([x, df["y_pred"].to_numpy(dtype=np.float32)[:, None]], axis=1)
        y = df["true_residue"].to_numpy(dtype=np.float32)
        return x, y, fallback


def clone_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def make_loader(x: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    x_tensor = torch.tensor(x, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.float32)[:, None]
    return DataLoader(TensorDataset(x_tensor, y_tensor), batch_size=batch_size, shuffle=shuffle)


def infer_outputs(
    model: nn.Module,
    x: np.ndarray,
    device: torch.device,
    batch_size: int = 2048,
) -> np.ndarray:
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            batch = torch.as_tensor(x[start : start + batch_size], dtype=torch.float32, device=device)
            outputs.append(model(batch).squeeze(-1).detach().cpu().numpy())
    return np.concatenate(outputs).astype(np.float64)


def apply_md_input_transform(x: np.ndarray, args: argparse.Namespace) -> np.ndarray:
    out = np.asarray(x, dtype=np.float32).copy()
    md_dim = min(int(args.num_clusters), out.shape[1])
    if args.md_input_transform == "none":
        return out
    if args.md_input_transform == "log1p":
        md = out[:, :md_dim]
        if np.nanmin(md) < -1.0:
            raise ValueError("log1p MD transform requires MD features >= -1")
        out[:, :md_dim] = np.log1p(np.clip(md, a_min=0.0, a_max=None)).astype(np.float32)
        return out
    raise ValueError(f"Unsupported md_input_transform: {args.md_input_transform}")


def make_md_scaler(name: str):
    if name == "standard":
        return StandardScaler()
    if name == "robust":
        return RobustScaler()
    if name == "none":
        return None
    raise ValueError(f"Unsupported md_scaler: {name}")


def extract_target_labels(df: pd.DataFrame) -> Optional[np.ndarray]:
    for column in ("target", "uniprot|pfam"):
        if column in df.columns:
            return df[column].fillna("NA").astype(str).to_numpy()
    return None


def extract_y_pred_values(df: pd.DataFrame) -> Optional[np.ndarray]:
    if "y_pred" not in df.columns:
        return None
    return df["y_pred"].to_numpy(dtype=np.float64)


def build_target_groups(targets: Optional[np.ndarray]) -> Optional[List[np.ndarray]]:
    if targets is None:
        return None
    groups: Dict[str, List[int]] = {}
    for idx, target in enumerate(np.asarray(targets, dtype=str)):
        groups.setdefault(str(target), []).append(idx)
    arrays = [np.asarray(v, dtype=np.int64) for v in groups.values() if len(v) >= 2]
    return arrays if arrays else None


def build_top_score_indices(scores: Optional[np.ndarray], top_fraction: float) -> Optional[np.ndarray]:
    if scores is None:
        return None
    if top_fraction >= 1.0:
        return None
    if top_fraction <= 0.0:
        return np.array([], dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    finite = np.flatnonzero(np.isfinite(scores))
    if len(finite) < 2:
        return finite.astype(np.int64)
    k = min(max(int(math.ceil(len(finite) * float(top_fraction))), 2), len(finite))
    order = np.argsort(-scores[finite], kind="stable")
    return finite[order[:k]].astype(np.int64)


def restrict_target_groups(
    groups: Optional[List[np.ndarray]],
    eligible_indices: Optional[np.ndarray],
) -> Optional[List[np.ndarray]]:
    if not groups or eligible_indices is None:
        return groups
    eligible_indices = np.asarray(eligible_indices, dtype=np.int64)
    if len(eligible_indices) < 2:
        return None
    max_idx = max(int(eligible_indices.max()), max(int(g.max()) for g in groups if len(g)))
    allowed = np.zeros(max_idx + 1, dtype=bool)
    allowed[eligible_indices] = True
    restricted = [g[allowed[g]] for g in groups if len(g) and int(g.max()) <= max_idx]
    restricted = [g for g in restricted if len(g) >= 2]
    return restricted if restricted else None


def sample_pair_indices(
    errors: np.ndarray,
    n_pairs: int,
    delta: float,
    rng: np.random.Generator,
    max_tries: int = 50,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(errors)
    if n < 2:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64), np.array([], dtype=np.float32)
    ii: List[int] = []
    jj: List[int] = []
    yy: List[float] = []
    tries = 0
    target_pairs = max(int(n_pairs), 1)
    while len(ii) < target_pairs and tries < max(target_pairs * max_tries, 1000):
        batch = min(target_pairs - len(ii), 4096)
        i = rng.integers(0, n, size=batch)
        j = rng.integers(0, n, size=batch)
        mask = i != j
        i = i[mask]
        j = j[mask]
        if len(i) == 0:
            tries += batch
            continue
        diff = errors[i] - errors[j]
        mask = np.abs(diff) > delta
        i = i[mask]
        j = j[mask]
        diff = diff[mask]
        if len(i) == 0:
            tries += batch
            continue
        ii.extend(i.tolist())
        jj.extend(j.tolist())
        yy.extend(np.where(diff > 0, 1.0, -1.0).tolist())
        tries += batch
    if not ii:
        order = np.argsort(errors)
        low = order[: max(1, n // 4)]
        high = order[-max(1, n // 4) :]
        size = min(len(low), len(high), target_pairs)
        if size == 0:
            return np.array([], dtype=np.int64), np.array([], dtype=np.int64), np.array([], dtype=np.float32)
        i = rng.choice(high, size=size, replace=True)
        j = rng.choice(low, size=size, replace=True)
        y = np.ones(size, dtype=np.float32)
        return i.astype(np.int64), j.astype(np.int64), y
    return (
        np.asarray(ii[:target_pairs], dtype=np.int64),
        np.asarray(jj[:target_pairs], dtype=np.int64),
        np.asarray(yy[:target_pairs], dtype=np.float32),
    )


def sample_pair_indices_from_pool(
    errors: np.ndarray,
    pool_indices: Optional[np.ndarray],
    n_pairs: int,
    delta: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if pool_indices is None:
        return sample_pair_indices(errors, n_pairs, delta, rng)
    pool_indices = np.asarray(pool_indices, dtype=np.int64)
    if len(pool_indices) < 2:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64), np.array([], dtype=np.float32)
    i, j, y = sample_pair_indices(errors[pool_indices], n_pairs, delta, rng)
    if len(i) == 0:
        return i, j, y
    return pool_indices[i], pool_indices[j], y


def sample_pair_indices_within_groups(
    errors: np.ndarray,
    groups: Optional[List[np.ndarray]],
    n_pairs: int,
    delta: float,
    rng: np.random.Generator,
    max_tries: int = 50,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not groups:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64), np.array([], dtype=np.float32)
    sizes = np.asarray([len(g) for g in groups], dtype=np.float64)
    probs = sizes / sizes.sum()
    ii: List[int] = []
    jj: List[int] = []
    yy: List[float] = []
    target_pairs = max(int(n_pairs), 1)
    tries = 0
    while len(ii) < target_pairs and tries < max(target_pairs * max_tries, 1000):
        remaining = target_pairs - len(ii)
        batch = min(remaining, 8192)
        counts = rng.multinomial(batch, probs)
        for group, count in zip(groups, counts):
            if count <= 0:
                continue
            i = rng.choice(group, size=count, replace=True)
            j = rng.choice(group, size=count, replace=True)
            mask = i != j
            i = i[mask]
            j = j[mask]
            if len(i) == 0:
                continue
            diff = errors[i] - errors[j]
            mask = np.abs(diff) > delta
            if not mask.any():
                continue
            i = i[mask]
            j = j[mask]
            diff = diff[mask]
            ii.extend(i.tolist())
            jj.extend(j.tolist())
            yy.extend(np.where(diff > 0, 1.0, -1.0).tolist())
        tries += batch
    if not ii:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64), np.array([], dtype=np.float32)
    return (
        np.asarray(ii[:target_pairs], dtype=np.int64),
        np.asarray(jj[:target_pairs], dtype=np.int64),
        np.asarray(yy[:target_pairs], dtype=np.float32),
    )


def sample_mixed_pair_indices(
    errors: np.ndarray,
    n_pairs: int,
    delta: float,
    rng: np.random.Generator,
    target_groups: Optional[List[np.ndarray]],
    within_target_fraction: float,
    eligible_indices: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    target_pairs = max(int(n_pairs), 1)
    within_n = int(round(target_pairs * float(within_target_fraction)))
    within_n = min(max(within_n, 0), target_pairs)
    global_n = target_pairs - within_n
    parts = []
    eligible_groups = restrict_target_groups(target_groups, eligible_indices)
    if global_n > 0:
        parts.append(sample_pair_indices_from_pool(errors, eligible_indices, global_n, delta, rng))
    if within_n > 0:
        parts.append(sample_pair_indices_within_groups(errors, eligible_groups, within_n, delta, rng))
    if not parts:
        parts.append(sample_pair_indices_from_pool(errors, eligible_indices, target_pairs, delta, rng))
    i = np.concatenate([p[0] for p in parts if len(p[0])]) if any(len(p[0]) for p in parts) else np.array([], dtype=np.int64)
    j = np.concatenate([p[1] for p in parts if len(p[1])]) if any(len(p[1]) for p in parts) else np.array([], dtype=np.int64)
    y = np.concatenate([p[2] for p in parts if len(p[2])]) if any(len(p[2]) for p in parts) else np.array([], dtype=np.float32)
    if len(i) < target_pairs:
        extra = sample_pair_indices_from_pool(errors, eligible_indices, target_pairs - len(i), delta, rng)
        if len(extra[0]):
            i = np.concatenate([i, extra[0]])
            j = np.concatenate([j, extra[1]])
            y = np.concatenate([y, extra[2]])
    if len(i) == 0:
        return i, j, y
    order = rng.permutation(len(i))[:target_pairs]
    return i[order].astype(np.int64), j[order].astype(np.int64), y[order].astype(np.float32)


def sample_focused_mixed_pair_indices(
    errors: np.ndarray,
    n_pairs: int,
    delta: float,
    rng: np.random.Generator,
    target_groups: Optional[List[np.ndarray]],
    within_target_fraction: float,
    focus_indices: Optional[np.ndarray],
    focus_pair_fraction: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    target_pairs = max(int(n_pairs), 1)
    focus_fraction = min(max(float(focus_pair_fraction), 0.0), 1.0)
    focus_n = int(round(target_pairs * focus_fraction))
    focus_n = min(max(focus_n, 0), target_pairs)
    base_n = target_pairs - focus_n

    parts = []
    if base_n > 0:
        parts.append(
            sample_mixed_pair_indices(
                errors,
                base_n,
                delta,
                rng,
                target_groups,
                within_target_fraction,
                eligible_indices=None,
            )
        )
    if focus_n > 0:
        parts.append(
            sample_mixed_pair_indices(
                errors,
                focus_n,
                delta,
                rng,
                target_groups,
                within_target_fraction,
                eligible_indices=focus_indices,
            )
        )

    if not parts:
        parts.append(
            sample_mixed_pair_indices(
                errors,
                target_pairs,
                delta,
                rng,
                target_groups,
                within_target_fraction,
                eligible_indices=None,
            )
        )

    i = np.concatenate([p[0] for p in parts if len(p[0])]) if any(len(p[0]) for p in parts) else np.array([], dtype=np.int64)
    j = np.concatenate([p[1] for p in parts if len(p[1])]) if any(len(p[1]) for p in parts) else np.array([], dtype=np.int64)
    y = np.concatenate([p[2] for p in parts if len(p[2])]) if any(len(p[2]) for p in parts) else np.array([], dtype=np.float32)

    if len(i) < target_pairs:
        extra = sample_mixed_pair_indices(
            errors,
            target_pairs - len(i),
            delta,
            rng,
            target_groups,
            within_target_fraction,
            eligible_indices=None,
        )
        if len(extra[0]):
            i = np.concatenate([i, extra[0]])
            j = np.concatenate([j, extra[1]])
            y = np.concatenate([y, extra[2]])

    if len(i) == 0:
        return i, j, y
    order = rng.permutation(len(i))[:target_pairs]
    return i[order].astype(np.int64), j[order].astype(np.int64), y[order].astype(np.float32)


def pairwise_accuracy_from_scores(
    scores: np.ndarray,
    true_residue: np.ndarray,
    delta: float,
    rng: np.random.Generator,
    n_pairs: Optional[int] = None,
) -> float:
    pairs = n_pairs or max(len(scores), 1)
    i, j, y = sample_pair_indices(true_residue, pairs, delta, rng)
    if len(i) == 0:
        return np.nan
    pred = np.sign(scores[i] - scores[j])
    pred[pred == 0] = 1
    return float((pred == y).mean())


def evaluate_common_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    true_residue: np.ndarray,
    uncertainty_score: np.ndarray,
) -> Dict[str, float]:
    return {
        "spearman_score_true_residue": safe_spearman(uncertainty_score, true_residue),
        "pearson_score_true_residue": safe_pearson(uncertainty_score, true_residue),
        "collapse_ratio": float(np.std(uncertainty_score, ddof=1) / (np.std(true_residue, ddof=1) + EPS)),
        "all_mae": float(mean_absolute_error(y_true, y_pred)),
        "all_rmse": rmse(y_true, y_pred),
    }


def build_random_baseline(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_samples: int,
    k: int,
    repeats: int,
    rng: np.random.Generator,
) -> Tuple[float, float, float, float]:
    if repeats is None or int(repeats) <= 0:
        return np.nan, np.nan, np.nan, np.nan
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    finite_mask = np.isfinite(y_true) & np.isfinite(y_pred)
    abs_err = np.abs(y_true[finite_mask] - y_pred[finite_mask])
    sq_err = (y_true[finite_mask] - y_pred[finite_mask]) ** 2
    n_eff = len(abs_err)
    if n_eff == 0:
        return np.nan, np.nan, np.nan, np.nan
    k = min(max(int(k), 1), n_eff)

    maes = np.empty(repeats, dtype=np.float64)
    rmses = np.empty(repeats, dtype=np.float64)
    for rep in range(repeats):
        idx = rng.choice(n_eff, size=k, replace=False)
        maes[rep] = float(abs_err[idx].mean())
        rmses[rep] = float(np.sqrt(sq_err[idx].mean()))
    return (
        float(maes.mean()),
        float(maes.std(ddof=1)) if len(maes) > 1 else 0.0,
        float(rmses.mean()),
        float(rmses.std(ddof=1)) if len(rmses) > 1 else 0.0,
    )


def selective_prediction_summary(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    true_residue: np.ndarray,
    score: np.ndarray,
    coverages: Sequence[float],
    random_repeats: int,
    rng: np.random.Generator,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    random_repeats = int(random_repeats or 0)
    n = len(score)
    sel_rows = []
    rnd_rows = []
    for cov in coverages:
        retained_idx, rejected_idx = get_retained_rejected_indices(score, float(cov))
        k = len(retained_idx)
        ret_metrics = subset_affinity_metrics(y_true[retained_idx], y_pred[retained_idx])
        rej_metrics = subset_affinity_metrics(y_true[rejected_idx], y_pred[rejected_idx]) if len(rejected_idx) else {
            "mae": np.nan,
            "rmse": np.nan,
            "pearson": np.nan,
            "spearman": np.nan,
        }
        rnd_mae_mean, rnd_mae_std, rnd_rmse_mean, rnd_rmse_std = build_random_baseline(
            y_true, y_pred, n, k, random_repeats, rng
        )
        sel_rows.append(
            {
                "coverage": cov,
                "retained_count": k,
                "rejected_count": n - k,
                "retained_mae": ret_metrics["mae"],
                "rejected_mae": rej_metrics["mae"],
                "retained_rmse": ret_metrics["rmse"],
                "rejected_rmse": rej_metrics["rmse"],
                "retained_pearson": ret_metrics["pearson"],
                "rejected_pearson": rej_metrics["pearson"],
                "retained_spearman": ret_metrics["spearman"],
                "rejected_spearman": rej_metrics["spearman"],
                "random_retained_mae_mean": rnd_mae_mean,
                "random_retained_mae_std": rnd_mae_std,
                "random_retained_rmse_mean": rnd_rmse_mean,
                "random_retained_rmse_std": rnd_rmse_std,
                "delta_mae_vs_random": (rnd_mae_mean - ret_metrics["mae"]) if pd.notna(rnd_mae_mean) else np.nan,
                "delta_rmse_vs_random": (rnd_rmse_mean - ret_metrics["rmse"]) if pd.notna(rnd_rmse_mean) else np.nan,
            }
        )
        rnd_rows.append(
            {
                "coverage": cov,
                "random_retained_mae_mean": rnd_mae_mean,
                "random_retained_mae_std": rnd_mae_std,
                "random_retained_rmse_mean": rnd_rmse_mean,
                "random_retained_rmse_std": rnd_rmse_std,
            }
        )
    return pd.DataFrame(sel_rows), pd.DataFrame(rnd_rows)


def format_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "(empty)"
    try:
        return df.to_markdown(index=False)
    except Exception:
        return df.to_csv(index=False)


def train_regression(
    model: nn.Module,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_valid: np.ndarray,
    y_valid: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
) -> Tuple[nn.Module, Dict[str, float]]:
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)
    loss_fn = nn.MSELoss()
    train_loader = make_loader(x_train, y_train, args.batch_size, shuffle=True)
    valid_loader = make_loader(x_valid, y_valid, args.batch_size, shuffle=False)
    best_valid_loss = np.inf
    best_state = clone_state_dict(model)
    best_epoch = 0
    epochs_without_improvement = 0
    epochs_trained = 0
    start_time = time.time()

    for epoch in range(args.epochs):
        model.train()
        for step, (data, target) in enumerate(train_loader):
            data = data.to(device)
            target = target.to(device)
            optimizer.zero_grad(set_to_none=True)
            output = model(data).squeeze(-1)
            loss = loss_fn(output, target.squeeze(-1))
            loss.backward()
            optimizer.step()
            scheduler.step(epoch + step / max(len(train_loader), 1))
        model.eval()
        total_loss = 0.0
        total_count = 0
        with torch.no_grad():
            for data, target in valid_loader:
                data = data.to(device)
                target = target.to(device)
                output = model(data).squeeze(-1)
                batch_loss = loss_fn(output, target.squeeze(-1))
                total_loss += float(batch_loss.item()) * len(data)
                total_count += len(data)
        valid_loss = total_loss / max(total_count, 1)
        improved = valid_loss < best_valid_loss - args.early_stopping_min_delta
        if improved:
            best_valid_loss = valid_loss
            best_state = clone_state_dict(model)
            best_epoch = epoch + 1
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        epochs_trained = epoch + 1
        elapsed = time.time() - start_time
        print(
            f"[regression] epoch {epoch + 1}/{args.epochs} "
            f"train_batches={len(train_loader)} valid_loss={valid_loss:.6f} "
            f"best_valid_loss={best_valid_loss:.6f} "
            f"patience={epochs_without_improvement}/{args.early_stopping_patience} "
            f"elapsed={elapsed:.1f}s",
            flush=True,
        )
        if epochs_without_improvement >= args.early_stopping_patience:
            print(
                f"[regression] early stopping at epoch {epoch + 1}; "
                f"best_epoch={best_epoch}",
                flush=True,
            )
            break

    model.load_state_dict(best_state)
    train_head = infer_outputs(model, x_train, device)
    valid_head = infer_outputs(model, x_valid, device)
    train_s15 = selective_prediction_summary(
        y_true=np.zeros_like(y_train),
        y_pred=np.abs(train_head - y_train),
        true_residue=y_train,
        score=train_head,
        coverages=[PRIMARY_COVERAGE],
        random_repeats=args.random_repeats,
        rng=np.random.default_rng(args.seed + SPLIT_OFFSET["valid"] + 2000),
    )[0]
    valid_s15 = selective_prediction_summary(
        y_true=np.zeros_like(y_valid),
        y_pred=np.abs(valid_head - y_valid),
        true_residue=y_valid,
        score=valid_head,
        coverages=[PRIMARY_COVERAGE],
        random_repeats=args.random_repeats,
        rng=np.random.default_rng(args.seed + SPLIT_OFFSET["valid"] + 3000),
    )[0]
    return model, {
        "best_valid_loss": float(best_valid_loss),
        "best_epoch": best_epoch,
        "epochs_trained": epochs_trained,
        "stopped_early": epochs_trained < args.epochs,
        "best_valid_selective_mae_15": float(valid_s15.iloc[0]["retained_mae"]) if not valid_s15.empty else np.nan,
        "train_head_rmse": rmse(y_train, train_head),
        "valid_head_rmse": rmse(y_valid, valid_head),
        "train_head_pearson": safe_pearson(train_head, y_train),
        "valid_head_pearson": safe_pearson(valid_head, y_valid),
    }


def train_binary(
    model: nn.Module,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_valid: np.ndarray,
    y_valid: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
) -> Tuple[nn.Module, float, Dict[str, float]]:
    threshold = float(np.median(y_train))
    train_label = (y_train > threshold).astype(np.float32)
    valid_label = (y_valid > threshold).astype(np.float32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)
    loss_fn = nn.BCEWithLogitsLoss()
    train_loader = make_loader(x_train, train_label, args.batch_size, shuffle=True)
    valid_loader = make_loader(x_valid, valid_label, args.batch_size, shuffle=False)
    best_valid_loss = np.inf
    best_state = clone_state_dict(model)
    best_epoch = 0
    epochs_without_improvement = 0
    epochs_trained = 0
    start_time = time.time()

    for epoch in range(args.epochs):
        model.train()
        for step, (data, target) in enumerate(train_loader):
            data = data.to(device)
            target = target.to(device)
            optimizer.zero_grad(set_to_none=True)
            logit = model(data).squeeze(-1)
            loss = loss_fn(logit, target.squeeze(-1))
            loss.backward()
            optimizer.step()
            scheduler.step(epoch + step / max(len(train_loader), 1))
        model.eval()
        total_loss = 0.0
        total_count = 0
        with torch.no_grad():
            for data, target in valid_loader:
                data = data.to(device)
                target = target.to(device)
                logit = model(data).squeeze(-1)
                batch_loss = loss_fn(logit, target.squeeze(-1))
                total_loss += float(batch_loss.item()) * len(data)
                total_count += len(data)
        valid_loss = total_loss / max(total_count, 1)
        improved = valid_loss < best_valid_loss - args.early_stopping_min_delta
        if improved:
            best_valid_loss = valid_loss
            best_state = clone_state_dict(model)
            best_epoch = epoch + 1
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        epochs_trained = epoch + 1
        elapsed = time.time() - start_time
        print(
            f"[binary] epoch {epoch + 1}/{args.epochs} "
            f"train_batches={len(train_loader)} valid_loss={valid_loss:.6f} "
            f"best_valid_loss={best_valid_loss:.6f} "
            f"patience={epochs_without_improvement}/{args.early_stopping_patience} "
            f"elapsed={elapsed:.1f}s",
            flush=True,
        )
        if epochs_without_improvement >= args.early_stopping_patience:
            print(
                f"[binary] early stopping at epoch {epoch + 1}; "
                f"best_epoch={best_epoch}",
                flush=True,
            )
            break

    model.load_state_dict(best_state)
    valid_logits = infer_outputs(model, x_valid, device)
    valid_prob = 1.0 / (1.0 + np.exp(-valid_logits))
    valid_sel = selective_prediction_summary(
        y_true=np.zeros_like(y_valid),
        y_pred=np.abs(valid_prob - valid_label),
        true_residue=y_valid,
        score=valid_prob,
        coverages=[PRIMARY_COVERAGE],
        random_repeats=args.random_repeats,
        rng=np.random.default_rng(args.seed + SPLIT_OFFSET["valid"] + 4000),
    )[0]
    auc = roc_auc_score(valid_label, valid_prob) if len(np.unique(valid_label)) > 1 else np.nan
    auprc = average_precision_score(valid_label, valid_prob) if len(np.unique(valid_label)) > 1 else np.nan
    pred_label = (valid_prob > 0.5).astype(int)
    return model, threshold, {
        "best_valid_loss": float(best_valid_loss),
        "best_epoch": best_epoch,
        "epochs_trained": epochs_trained,
        "stopped_early": epochs_trained < args.epochs,
        "best_valid_selective_mae_15": float(valid_sel.iloc[0]["retained_mae"]) if not valid_sel.empty else np.nan,
        "threshold": threshold,
        "valid_auc": float(auc) if pd.notna(auc) else np.nan,
        "valid_auprc": float(auprc) if pd.notna(auprc) else np.nan,
        "valid_accuracy": float(accuracy_score(valid_label, pred_label)),
        "valid_precision": float(precision_score(valid_label, pred_label, zero_division=0)),
        "valid_recall": float(recall_score(valid_label, pred_label, zero_division=0)),
        "valid_f1": float(f1_score(valid_label, pred_label, zero_division=0)),
    }


def train_pairwise(
    model: nn.Module,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_valid: np.ndarray,
    y_valid: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
    train_targets: Optional[np.ndarray] = None,
    valid_targets: Optional[np.ndarray] = None,
    train_y_pred: Optional[np.ndarray] = None,
    valid_y_pred: Optional[np.ndarray] = None,
) -> Tuple[nn.Module, Dict[str, float]]:
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)
    loss_fn = nn.MarginRankingLoss(margin=args.pair_margin)
    pairs_per_epoch = args.pairs_per_epoch if args.pairs_per_epoch is not None else len(x_train)
    pair_batch_size = args.pair_batch_size or args.batch_size
    train_tensor = torch.tensor(x_train, dtype=torch.float32, device=device)
    valid_tensor = torch.tensor(x_valid, dtype=torch.float32, device=device)
    train_target_groups = build_target_groups(train_targets)
    valid_target_groups = build_target_groups(valid_targets)
    train_focus_indices = build_top_score_indices(train_y_pred, args.pair_focus_top_fraction)
    valid_focus_indices = build_top_score_indices(valid_y_pred, args.pair_focus_top_fraction)
    valid_rng = np.random.default_rng(args.seed + SPLIT_OFFSET["valid"] + 5000)
    vi, vj, vy = sample_focused_mixed_pair_indices(
        y_valid,
        max(len(x_valid), 1),
        args.pair_delta,
        valid_rng,
        valid_target_groups,
        args.within_target_pair_fraction,
        valid_focus_indices,
        args.pair_focus_pair_fraction,
    )
    if len(vi) == 0:
        raise RuntimeError("No validation pairs passed the error-gap threshold; check pair_delta")
    vi_tensor = torch.as_tensor(vi, dtype=torch.long, device=device)
    vj_tensor = torch.as_tensor(vj, dtype=torch.long, device=device)
    valid_target = torch.as_tensor(vy, dtype=torch.float32, device=device)

    best_valid_loss = np.inf
    best_state = clone_state_dict(model)
    best_epoch = 0
    epochs_without_improvement = 0
    epochs_trained = 0
    start_time = time.time()

    for epoch in range(args.epochs):
        model.train()
        epoch_rng = np.random.default_rng(args.seed + epoch + 6000)
        i_idx, j_idx, target = sample_focused_mixed_pair_indices(
            y_train,
            pairs_per_epoch,
            args.pair_delta,
            epoch_rng,
            train_target_groups,
            args.within_target_pair_fraction,
            train_focus_indices,
            args.pair_focus_pair_fraction,
        )
        if len(i_idx) == 0:
            raise RuntimeError("No training pairs passed the error-gap threshold; check pair_delta")
        order = epoch_rng.permutation(len(i_idx))
        i_idx = i_idx[order]
        j_idx = j_idx[order]
        target = target[order]
        i_tensor = torch.as_tensor(i_idx, dtype=torch.long, device=device)
        j_tensor = torch.as_tensor(j_idx, dtype=torch.long, device=device)
        target_tensor = torch.as_tensor(target, dtype=torch.float32, device=device)
        n_batches = max(int(math.ceil(len(i_idx) / pair_batch_size)), 1)
        for batch_id in range(n_batches):
            st = batch_id * pair_batch_size
            ed = min((batch_id + 1) * pair_batch_size, len(i_idx))
            bi = i_tensor[st:ed]
            bj = j_tensor[st:ed]
            by = target_tensor[st:ed]
            optimizer.zero_grad(set_to_none=True)
            pair_features = torch.cat((train_tensor[bi], train_tensor[bj]), dim=0)
            pair_scores = model(pair_features).squeeze(-1)
            s_i, s_j = pair_scores.split(ed - st)
            loss = loss_fn(s_i, s_j, by)
            loss.backward()
            optimizer.step()
            scheduler.step(epoch + batch_id / n_batches)
        model.eval()
        with torch.no_grad():
            valid_loss_sum = 0.0
            valid_count = 0
            for valid_start in range(0, len(vi), pair_batch_size):
                valid_end = min(valid_start + pair_batch_size, len(vi))
                bi = vi_tensor[valid_start:valid_end]
                bj = vj_tensor[valid_start:valid_end]
                by = valid_target[valid_start:valid_end]
                pair_features = torch.cat((valid_tensor[bi], valid_tensor[bj]), dim=0)
                valid_scores = model(pair_features).squeeze(-1)
                s_i, s_j = valid_scores.split(valid_end - valid_start)
                batch_loss = loss_fn(s_i, s_j, by)
                valid_loss_sum += float(batch_loss.item()) * (valid_end - valid_start)
                valid_count += valid_end - valid_start
            valid_loss = valid_loss_sum / max(valid_count, 1)
        improved = valid_loss < best_valid_loss - args.early_stopping_min_delta
        if improved:
            best_valid_loss = valid_loss
            best_state = clone_state_dict(model)
            best_epoch = epoch + 1
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        epochs_trained = epoch + 1
        elapsed = time.time() - start_time
        print(
            f"[pairwise] epoch {epoch + 1}/{args.epochs} "
            f"pairs={len(i_idx)} batches={n_batches} valid_loss={valid_loss:.6f} "
            f"best_valid_loss={best_valid_loss:.6f} "
            f"patience={epochs_without_improvement}/{args.early_stopping_patience} "
            f"elapsed={elapsed:.1f}s",
            flush=True,
        )
        if epochs_without_improvement >= args.early_stopping_patience:
            print(
                f"[pairwise] early stopping at epoch {epoch + 1}; "
                f"best_epoch={best_epoch}",
                flush=True,
            )
            break

    model.load_state_dict(best_state)
    valid_scores = infer_outputs(model, x_valid, device)
    valid_sel = selective_prediction_summary(
        y_true=np.zeros_like(y_valid),
        y_pred=np.abs(valid_scores - y_valid),
        true_residue=y_valid,
        score=valid_scores,
        coverages=[PRIMARY_COVERAGE],
        random_repeats=args.random_repeats,
        rng=np.random.default_rng(args.seed + SPLIT_OFFSET["valid"] + 7000),
    )[0]
    return model, {
        "best_valid_loss": float(best_valid_loss),
        "best_epoch": best_epoch,
        "epochs_trained": epochs_trained,
        "stopped_early": epochs_trained < args.epochs,
        "best_valid_selective_mae_15": float(valid_sel.iloc[0]["retained_mae"]) if not valid_sel.empty else np.nan,
        "valid_pairwise_accuracy": pairwise_accuracy_from_scores(
            valid_scores,
            y_valid,
            args.pair_delta,
            np.random.default_rng(args.seed + 8000),
            n_pairs=max(len(y_valid), 1),
        ),
        "pair_focus_top_fraction": args.pair_focus_top_fraction,
        "pair_focus_pair_fraction": args.pair_focus_pair_fraction,
        "train_focus_count": int(len(train_focus_indices)) if train_focus_indices is not None else int(len(x_train)),
        "valid_focus_count": int(len(valid_focus_indices)) if valid_focus_indices is not None else int(len(x_valid)),
    }


def train_one_method(
    method: str,
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    test_df: pd.DataFrame,
    args: argparse.Namespace,
    method_out_dir: Path,
    device: torch.device,
) -> Dict[str, object]:
    train_df = ensure_true_residue(train_df)
    valid_df = ensure_true_residue(valid_df)
    test_df = ensure_true_residue(test_df)
    x_train, y_train, fb_train = load_features_and_target(train_df, args)
    x_valid, y_valid, fb_valid = load_features_and_target(valid_df, args)
    x_test, y_test, fb_test = load_features_and_target(test_df, args)
    fallback_used = bool(fb_train or fb_valid or fb_test)

    x_train = apply_md_input_transform(x_train, args)
    x_valid = apply_md_input_transform(x_valid, args)
    x_test = apply_md_input_transform(x_test, args)

    scaler = make_md_scaler(args.md_scaler)
    if scaler is None:
        x_train_scaled = x_train
        x_valid_scaled = x_valid
        x_test_scaled = x_test
    else:
        x_train_scaled = scaler.fit_transform(x_train)
        x_valid_scaled = scaler.transform(x_valid)
        x_test_scaled = scaler.transform(x_test)

    method_out_dir.mkdir(parents=True, exist_ok=True)
    model = build_head_model(input_size=x_train_scaled.shape[1], config=args).to(device)
    threshold = np.nan
    train_info: Dict[str, float]
    if method == "regression":
        model, train_info = train_regression(model, x_train_scaled, y_train, x_valid_scaled, y_valid, args, device)
    elif method == "binary":
        model, threshold, train_info = train_binary(model, x_train_scaled, y_train, x_valid_scaled, y_valid, args, device)
    elif method == "pairwise":
        model, train_info = train_pairwise(
            model,
            x_train_scaled,
            y_train,
            x_valid_scaled,
            y_valid,
            args,
            device,
            extract_target_labels(train_df),
            extract_target_labels(valid_df),
            extract_y_pred_values(train_df),
            extract_y_pred_values(valid_df),
        )
    else:
        raise RuntimeError(f"Unknown method: {method}")

    scaler_name = f"md_{args.md_input_transform}_{args.md_scaler}.joblib"
    scaler_path = method_out_dir / scaler_name
    checkpoint_path = method_out_dir / "best_head.pt"
    joblib.dump(
        {
            "scaler": scaler,
            "md_input_transform": args.md_input_transform,
            "md_scaler": args.md_scaler,
            "num_clusters": args.num_clusters,
        },
        scaler_path,
    )
    torch.save(
        {
            "state_dict": clone_state_dict(model),
            "method": method,
            "input_size": int(x_train_scaled.shape[1]),
            "head_config": get_head_config(args, input_size=int(x_train_scaled.shape[1])),
            "split_seed": int(args.split_seed),
            "head_seed": int(args.head_seed),
            "train_info": train_info,
            "uncertainty_smaller_is_more_confident": True,
        },
        checkpoint_path,
    )
    splits = {
        "train": (train_df, x_train_scaled, y_train),
        "valid": (valid_df, x_valid_scaled, y_valid),
        "test": (test_df, x_test_scaled, y_test),
    }
    metric_rows = []
    selective_rows = []
    random_rows = []
    pred_paths: Dict[str, str] = {}

    for split, (df, x_scaled, y_residue) in splits.items():
        raw_output = infer_outputs(model, x_scaled, device)
        if method == "binary":
            uncertainty_score = 1.0 / (1.0 + np.exp(-raw_output))
            logit = raw_output
        else:
            uncertainty_score = raw_output
            logit = raw_output

        preds = pd.DataFrame(
            {
                "y_true": df["y_true"].to_numpy(dtype=np.float64),
                "y_pred": df["y_pred"].to_numpy(dtype=np.float64),
                "true_residue": df["true_residue"].to_numpy(dtype=np.float64),
                "uncertainty_score": uncertainty_score,
                "raw_output": raw_output,
                "logit": logit,
                "method": method,
            }
        )
        if "predicted_residue" in df.columns:
            preds["predicted_residue_existing"] = df["predicted_residue"].to_numpy(dtype=np.float64)
        if method == "regression":
            preds["predicted_residue_from_head"] = raw_output
        pred_path = method_out_dir / f"predictions_{split}.csv"
        preds.to_csv(pred_path, index=False)
        pred_paths[split] = str(pred_path)

        common = evaluate_common_metrics(
            preds["y_true"].to_numpy(dtype=np.float64),
            preds["y_pred"].to_numpy(dtype=np.float64),
            preds["true_residue"].to_numpy(dtype=np.float64),
            preds["uncertainty_score"].to_numpy(dtype=np.float64),
        )
        row = {
            "split": split,
            "n_samples": int(len(preds)),
            "feature_count": int(x_train_scaled.shape[1]),
            **common,
            "threshold": threshold,
            "auc": np.nan,
            "auprc": np.nan,
            "accuracy": np.nan,
            "precision": np.nan,
            "recall": np.nan,
            "f1": np.nan,
            "pairwise_accuracy": np.nan,
        }
        if method == "binary":
            labels = (preds["true_residue"].to_numpy(dtype=np.float64) > threshold).astype(int)
            prob = preds["uncertainty_score"].to_numpy(dtype=np.float64)
            pred_label = (prob > 0.5).astype(int)
            if len(np.unique(labels)) > 1:
                row["auc"] = float(roc_auc_score(labels, prob))
                row["auprc"] = float(average_precision_score(labels, prob))
            row["accuracy"] = float(accuracy_score(labels, pred_label))
            row["precision"] = float(precision_score(labels, pred_label, zero_division=0))
            row["recall"] = float(recall_score(labels, pred_label, zero_division=0))
            row["f1"] = float(f1_score(labels, pred_label, zero_division=0))
        if method == "pairwise":
            row["pairwise_accuracy"] = pairwise_accuracy_from_scores(
                preds["uncertainty_score"].to_numpy(dtype=np.float64),
                preds["true_residue"].to_numpy(dtype=np.float64),
                args.pair_delta,
                np.random.default_rng(args.seed + SPLIT_OFFSET[split] + 9000),
                n_pairs=max(len(preds), 1),
            )
        sel_df, rnd_df = selective_prediction_summary(
            preds["y_true"].to_numpy(dtype=np.float64),
            preds["y_pred"].to_numpy(dtype=np.float64),
            preds["true_residue"].to_numpy(dtype=np.float64),
            preds["uncertainty_score"].to_numpy(dtype=np.float64),
            COVERAGES,
            args.random_repeats,
            np.random.default_rng(args.seed + SPLIT_OFFSET[split] + 10000),
        )
        sel_df.insert(0, "split", split)
        rnd_df.insert(0, "split", split)
        selective_rows.append(sel_df)
        random_rows.append(rnd_df)
        row["best_valid_loss"] = train_info.get("best_valid_loss", np.nan)
        metric_rows.append(row)

    metrics_df = pd.DataFrame(metric_rows)
    selective_df = pd.concat(selective_rows, ignore_index=True)
    random_df = pd.concat(random_rows, ignore_index=True)
    metrics_df.to_csv(method_out_dir / "metrics.csv", index=False)
    selective_df.to_csv(method_out_dir / "selective_prediction_summary.csv", index=False)
    random_df.to_csv(method_out_dir / "random_baseline_summary.csv", index=False)

    cfg = {
        "train_csv": str(args.train_csv),
        "valid_csv": str(args.valid_csv),
        "test_csv": str(args.test_csv),
        "out_dir": str(method_out_dir),
        "method": method,
        "seed": args.split_seed,
        "split_seed": args.split_seed,
        "head_seed": args.head_seed,
        **get_head_config(args, input_size=int(x_train_scaled.shape[1])),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "early_stopping_patience": args.early_stopping_patience,
        "early_stopping_min_delta": args.early_stopping_min_delta,
        "num_clusters": args.num_clusters,
        "iters": args.iters,
        "scaling": args.scaling,
        "data_split": args.data_split,
        "include_y_pred_flag": args.include_y_pred_flag,
        "md_input_transform": args.md_input_transform,
        "md_scaler": args.md_scaler,
        "within_target_pair_fraction": args.within_target_pair_fraction,
        "pair_focus_top_fraction": args.pair_focus_top_fraction,
        "pair_focus_pair_fraction": args.pair_focus_pair_fraction,
        "device": str(device),
        "random_repeats": args.random_repeats,
        "pair_delta": args.pair_delta,
        "pair_margin": args.pair_margin,
        "pairs_per_epoch": args.pairs_per_epoch if args.pairs_per_epoch is not None else len(x_train_scaled),
        "pair_batch_size": args.pair_batch_size or args.batch_size,
        "pair_sampling": (
            "focused_mixed_global_within_target"
            if args.pair_focus_pair_fraction > 0
            else ("mixed_global_within_target" if args.within_target_pair_fraction > 0 else "global")
        ),
        "coverages": COVERAGES,
        "feature_count": int(x_train_scaled.shape[1]),
        "fallback": fallback_used,
        "train_info": train_info,
        "threshold": threshold,
        "uncertainty_smaller_is_more_confident": True,
        "files": pred_paths,
        "md_standard_path": str(scaler_path),
        "md_standard_sha256": sha256_file(scaler_path),
        "best_head_path": str(checkpoint_path),
        "best_head_sha256": sha256_file(checkpoint_path),
    }
    with open(method_out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)

    report_lines = [
        f"# {method} (split_seed={args.split_seed}, head_seed={args.head_seed})",
        "",
        "## Config",
        json.dumps(cfg, ensure_ascii=False, indent=2),
        "",
        "## Metrics",
        format_table(metrics_df),
        "",
        "## Selective Prediction",
        format_table(selective_df),
    ]
    (method_out_dir / "report.md").write_text("\n".join(report_lines), encoding="utf-8")

    return {
        "method": method,
        "seed": args.split_seed,
        "out_dir": str(method_out_dir),
        "metrics_df": metrics_df,
        "selective_df": selective_df,
        "config": cfg,
        "test_predictions_df": pd.read_csv(method_out_dir / "predictions_test.csv"),
    }


def build_15coverage_summary(
    out_root: Path, runs: Sequence[Dict[str, object]]
) -> pd.DataFrame:
    rows = []
    for run in runs:
        method = str(run["method"])
        metrics_df = run["metrics_df"]
        selective_df = run["selective_df"]
        cfg = run["config"]
        pred_test = run["test_predictions_df"]

        test_metrics = metrics_df[metrics_df["split"] == "test"].iloc[0]
        selected = selective_df[
            (selective_df["split"] == "test")
            & np.isclose(
                pd.to_numeric(selective_df["coverage"], errors="coerce"),
                PRIMARY_COVERAGE,
            )
        ]
        if len(selected) != 1:
            raise RuntimeError(
                f"Expected one test row at coverage={PRIMARY_COVERAGE}, got {len(selected)}"
            )
        retained = selected.iloc[0]
        full = subset_affinity_metrics(
            pred_test["y_true"].to_numpy(dtype=np.float64),
            pred_test["y_pred"].to_numpy(dtype=np.float64),
        )
        ause_mae = compute_ause(
            pred_test["y_true"].to_numpy(dtype=np.float64),
            pred_test["y_pred"].to_numpy(dtype=np.float64),
            pred_test["true_residue"].to_numpy(dtype=np.float64),
            pred_test["uncertainty_score"].to_numpy(dtype=np.float64),
            metric="mae",
        )
        ause_rmse = compute_ause(
            pred_test["y_true"].to_numpy(dtype=np.float64),
            pred_test["y_pred"].to_numpy(dtype=np.float64),
            pred_test["true_residue"].to_numpy(dtype=np.float64),
            pred_test["uncertainty_score"].to_numpy(dtype=np.float64),
            metric="rmse",
        )
        rows.append(
            {
                "method": method,
                "head_architecture": cfg.get("head_architecture", "mlp"),
                "split_seed": int(cfg["split_seed"]),
                "head_seed": int(cfg["head_seed"]),
                "full_n": int(len(pred_test)),
                "full_mae": full["mae"],
                "full_rmse": full["rmse"],
                "full_pearson": full["pearson"],
                "full_spearman": full["spearman"],
                "retained15_n": int(retained["retained_count"]),
                "retained15_mae": retained["retained_mae"],
                "retained15_rmse": retained["retained_rmse"],
                "retained15_pearson": retained["retained_pearson"],
                "retained15_spearman": retained["retained_spearman"],
                "uncertainty_residue_pearson": test_metrics["pearson_score_true_residue"],
                "uncertainty_residue_spearman": test_metrics["spearman_score_true_residue"],
                "pairwise_accuracy": test_metrics.get("pairwise_accuracy", np.nan),
                "ause_mae": ause_mae,
                "ause_rmse": ause_rmse,
            }
        )

    summary = pd.DataFrame(rows)
    summary.to_csv(out_root / "summary_15coverage.csv", index=False)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Three residual uncertainty heads on existing md_dataset CSV")
    parser.add_argument("--train_csv", type=Path, required=True)
    parser.add_argument("--valid_csv", type=Path, required=True)
    parser.add_argument("--test_csv", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--method", type=str, default="all", choices=["regression", "binary", "pairwise", "all"])
    parser.add_argument("--split_seed", type=int, required=True)
    parser.add_argument("--head_seed", type=int)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--early_stopping_patience", type=int, default=15)
    parser.add_argument("--early_stopping_min_delta", type=float, default=0.0)
    parser.add_argument("--num_clusters", type=int, default=50)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--scaling", type=str2bool, nargs="?", const=True, default=True)
    parser.add_argument("--data_split", type=str, default="scaffold")
    parser.add_argument("--include_y_pred_flag", type=str, default="False")
    parser.add_argument("--md_input_transform", type=str, default="none", choices=["none", "log1p"])
    parser.add_argument("--md_scaler", type=str, default="standard", choices=["standard", "robust", "none"])
    parser.add_argument(
        "--head_architecture",
        type=str,
        default="mlp",
        choices=["mlp", "dropout_mlp", "residual_mlp", "gated_mlp", "tiny_transformer"],
    )
    parser.add_argument("--head_hidden_size", type=int, default=128)
    parser.add_argument("--head_dropout", type=float, default=0.1)
    parser.add_argument("--transformer_d_model", type=int, default=64)
    parser.add_argument("--transformer_nhead", type=int, default=4)
    parser.add_argument("--transformer_layers", type=int, default=2)
    parser.add_argument("--device", type=str, default="auto", choices=["cpu", "cuda", "auto"])
    parser.add_argument("--random_repeats", type=int, default=0)
    parser.add_argument("--pair_delta", type=float, default=0.5)
    parser.add_argument("--pair_margin", type=float, default=0.05)
    parser.add_argument("--pairs_per_epoch", type=int, default=None)
    parser.add_argument("--pair_batch_size", type=int, default=None)
    parser.add_argument("--within_target_pair_fraction", type=float, default=0.0)
    parser.add_argument(
        "--pair_focus_top_fraction",
        type=float,
        default=1.0,
        help="Top y_pred fraction eligible for focused pair sampling. 1.0 disables focus pool restriction.",
    )
    parser.add_argument(
        "--pair_focus_pair_fraction",
        type=float,
        default=0.0,
        help="Fraction of pair samples drawn from the high-y_pred focus pool.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.head_seed is None:
        args.head_seed = args.split_seed
    if args.early_stopping_patience < 1:
        raise ValueError("--early_stopping_patience must be at least 1")
    if args.early_stopping_min_delta < 0:
        raise ValueError("--early_stopping_min_delta cannot be negative")
    if not 0.0 <= args.within_target_pair_fraction <= 1.0:
        raise ValueError("--within_target_pair_fraction must be in [0, 1]")
    if not 0.0 < args.pair_focus_top_fraction <= 1.0:
        raise ValueError("--pair_focus_top_fraction must be in (0, 1]")
    if not 0.0 <= args.pair_focus_pair_fraction <= 1.0:
        raise ValueError("--pair_focus_pair_fraction must be in [0, 1]")
    if args.head_hidden_size < 2:
        raise ValueError("--head_hidden_size must be at least 2")
    if not 0.0 <= args.head_dropout < 1.0:
        raise ValueError("--head_dropout must be in [0, 1)")
    if args.transformer_d_model % args.transformer_nhead != 0:
        raise ValueError("--transformer_d_model must be divisible by --transformer_nhead")
    args.seed = args.head_seed
    seed_everything(args.head_seed)
    device = resolve_device(args.device)
    print(
        f"torch={torch.__version__} cuda_available={torch.cuda.is_available()} "
        f"device={device} tf32_matmul={torch.backends.cuda.matmul.allow_tf32} "
        f"head_architecture={args.head_architecture}"
    )

    args.out_dir = Path(args.out_dir)

    train_df = pd.read_csv(args.train_csv)
    valid_df = pd.read_csv(args.valid_csv)
    test_df = pd.read_csv(args.test_csv)
    methods = ["regression", "pairwise"] if args.method == "all" else [args.method]
    runs = []

    for method in methods:
        method_out_dir = args.out_dir / method / f"head_seed_{args.head_seed}"
        print(
            f"Running method={method} split_seed={args.split_seed} "
            f"head_seed={args.head_seed} device={device}"
        )
        run = train_one_method(method, train_df, valid_df, test_df, args, method_out_dir, device)
        runs.append(run)

    build_15coverage_summary(args.out_dir, runs)


if __name__ == "__main__":
    main()
