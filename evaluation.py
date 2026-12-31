"""Recompute PAIRank retention from saved numeric predictions; no model loading."""
from pathlib import Path
import argparse
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
INPUTS = ROOT / "data/evaluation"
METRICS = ["mae", "rmse", "pearson", "spearman"]
KEY = ["dataset", "model", "method", "split_seed", "head_seed", "coverage"]
MODELS = ("trustaffinity", "bacpi", "mgraphdta", "mmsgdta")
SEEDS = (0, 11, 42)
HEADS = range(1001, 1011)
METHODS = ("pairwise", "regression")
DATASETS = ("chembl", "bindingdb")
RATES = (.15, .30, .50, .70, .90, 1.)


def rank(x):
    return pd.Series(x).rank(method="average").to_numpy()


def corr(x, y):
    return np.corrcoef(x, y)[0, 1]


def evaluate(y, pred, risk, dataset, model, sample_id=None):
    # The NumPy ChEMBL runner rounds; the CSV and external runners truncate.
    rounded = dataset == "chembl" and model in ("mgraphdta", "mmsgdta")
    order = np.lexsort((sample_id, risk)) if rounded else np.argsort(risk, kind="stable")
    for rate in RATES:
        k = (round if rounded else int)(len(y) * rate)
        idx = order[:k]
        a, b = y[idx], pred[idx]
        e = a - b
        yield (rate, len(y), k, np.abs(e).mean(), np.sqrt(np.mean(e**2)),
               corr(a, b), corr(rank(a), rank(b)))


def case_study():
    case = pd.read_csv(INPUTS / "removed.csv")
    assert len(case) == 150 and case.groupby("seed").size().to_dict() == {0: 51, 11: 48, 42: 51}
    error = (case.y_true - case.y_pred).abs()
    selected = error.nlargest(30).index
    ranks = rank(case.risk_pairwise_percentile.to_numpy())
    auc = (ranks[selected].sum() - 30 * 31 / 2) / (30 * 120)
    example = pd.read_csv(INPUTS / "example.csv").set_index("record_id")
    delta = example.loc[149324, "y_true"] - example.loc[147355, "y_true"]
    err = (example.y_true - example.y_pred).abs()
    print(f"Removed: {len(case)}, high-error: {len(selected)}, AUROC: {auc:.6f}")
    print(f"147355 to 149324: affinity change {delta:.3f}; error reduction {err.loc[147355]-err.loc[149324]:.3f}")
    assert abs(auc - 0.6177777777777778) < 1e-10


def evaluate_predictions(path, dataset, model, score):
    frame = pd.read_csv(path)
    cols = ["y_true", "y_pred", score]
    if not set(cols).issubset(frame.columns):
        raise ValueError(f"Expected columns: {', '.join(cols)}")
    values = frame[cols].to_numpy(dtype=float)
    if len(frame) < 14 or not np.isfinite(values).all():
        raise ValueError("Provide at least 14 predictions with finite labels, predictions and scores.")
    ids = frame["sample_id"].to_numpy() if "sample_id" in frame else None
    if dataset == "chembl" and model in MODELS[2:] and ids is None:
        raise ValueError("sample_id is required to break ties for this model.")
    results = list(evaluate(*values.T, dataset, model, ids))
    return pd.DataFrame(results, columns=["coverage", "total", "retained"] + METRICS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, help="Evaluate one CSV instead of replaying all archived results.")
    parser.add_argument("--score", default="risk_pairwise")
    parser.add_argument("--model", choices=MODELS, default="trustaffinity")
    parser.add_argument("--dataset", choices=DATASETS, default="chembl")
    parser.add_argument("--out", type=Path, default=ROOT / "results/evaluation")
    args = parser.parse_args()
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    if args.predictions:
        result = evaluate_predictions(args.predictions, args.dataset, args.model, args.score)
        result.to_csv(out / "retention.csv", index=False)
        print(result.to_string(index=False))
        return
    rows = []
    for dataset in DATASETS:
        for model in MODELS:
            for seed in SEEDS:
                with np.load(INPUTS / f"{dataset}_{model}_{seed}.npz", allow_pickle=False) as z:
                    y, pred = z["y_true"], z["y_pred"]
                    ids = z.get("sample_id")
                    for method in METHODS:
                        for head in HEADS:
                            scores = z[f"{method}_{head}"]
                            assert np.isfinite([y, pred, scores]).all()
                            for result in evaluate(y, pred, scores, dataset, model, ids):
                                rows.append((dataset, model, method, seed, head, *result))
            print(dataset, model, "n =", len(y), flush=True)
    df = pd.DataFrame(rows, columns=KEY + ["total", "retained"] + METRICS)
    df.to_csv(out / "per_run.csv", index=False)
    keys = ["dataset", "model", "method", "coverage"]
    by_split = df.groupby(keys + ["split_seed"])[METRICS].mean()
    by_split.to_csv(out / "per_split.csv")
    summary = by_split.groupby(keys)[METRICS].mean()
    summary.to_csv(out / "summary.csv")
    ref = pd.read_csv(INPUTS / "reference_per_run.csv").set_index(KEY)[METRICS]
    actual = df.set_index(KEY)[METRICS]
    assert ref.index.is_unique and len(actual) == len(ref) == 2880
    delta = (actual - ref).abs()
    assert len(delta) == 2880 and np.isfinite(delta.to_numpy()).all()
    delta.to_csv(out / "absolute_differences.csv")
    print("Largest per-run differences:", delta.max().to_dict())
    print(summary.reset_index().query("method == 'pairwise' and coverage == 0.15").round(4).to_string(index=False))
    case_study()
    if delta.to_numpy().max() > 1e-6:
        raise ValueError(f"Check {out / 'absolute_differences.csv'}: tolerance 1e-6 exceeded")


if __name__ == "__main__":
    main()
