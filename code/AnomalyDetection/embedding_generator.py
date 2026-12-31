from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from rdkit import Chem


HERE = Path(__file__).resolve()
EXPERIMENT_ROOT = HERE.parents[1]
if str(EXPERIMENT_ROOT) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_ROOT))

from BindingAffinityModule.dataset import BindingInferenceDataset, collate_fn  # noqa: E402
from BindingAffinityModule.model import BindingModel2  # noqa: E402
from AnomalyDetection.utils import seed_everything, sha256_file, write_json  # noqa: E402
from models.ligand_graph_features import mol_to_graph_data_obj_simple  # noqa: E402


EMBEDDING_DIM = 1004


def csv_data_rows(path: Path) -> int:
    line_count = 0
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            line_count += chunk.count(b"\n")
    return max(line_count - 1, 0)


def load_model(checkpoint: Path, device: torch.device, args) -> BindingModel2:
    model = BindingModel2(
        num_layer=args.num_layers,
        emb_dim=args.chem_embed_dim,
        dropout=args.dropout,
        gnn_type=args.gnn_type,
        combined_dim=args.combined_dim,
    ).to(device)
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def export_frame(
    frame: pd.DataFrame,
    output_path: Path,
    model: BindingModel2,
    protein_embedding_dir: Path,
    device: torch.device,
    args,
    target_to_embedding=None,
) -> dict:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if args.overwrite and args.resume:
        raise ValueError("--overwrite and --resume are mutually exclusive")
    if output_path.exists() and not (args.overwrite or args.resume):
        raise FileExistsError(f"Refusing to overwrite existing output: {output_path}")

    existing_rows = csv_data_rows(output_path) if output_path.exists() and args.resume else 0
    if existing_rows > len(frame):
        raise RuntimeError(
            f"Partial output has more rows than input: {existing_rows} > {len(frame)}"
        )
    if existing_rows == len(frame):
        print(f"resume: output already complete rows={existing_rows}", flush=True)
        return {
            "rows": existing_rows,
            "embedding_dim": EMBEDDING_DIM,
            "elapsed_seconds": 0.0,
            "output": str(output_path),
            "resumed_from_rows": existing_rows,
        }

    dataset = BindingInferenceDataset(
        frame.iloc[existing_rows:].reset_index(drop=True),
        protein_embedding_dir=protein_embedding_dir,
        target_to_embedding=target_to_embedding,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size_extractor,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=lambda batch: collate_fn(batch, args.max_length),
    )
    start = time.time()
    rows_written = existing_rows
    with torch.no_grad():
        for batch_id, batch in enumerate(loader):
            proteins, masks, graphs, targets, record_ids, target_names, keys = batch
            proteins = proteins.to(device)
            masks = masks.to(device)
            graphs = graphs.to(device)
            predictions, embeddings = model(
                proteins, graphs, masks, return_embedding=True
            )
            emb = embeddings.detach().cpu().numpy().astype(np.float32, copy=False)
            if emb.shape[1] != EMBEDDING_DIM:
                raise RuntimeError(
                    f"Expected {EMBEDDING_DIM}-d embedding, got {emb.shape}"
                )
            pred = predictions.detach().cpu().numpy().astype(np.float32, copy=False)
            target_values = targets.numpy().astype(np.float32, copy=False)
            chunk = pd.DataFrame(
                emb, columns=[f"combined_{i}" for i in range(EMBEDDING_DIM)]
            )
            chunk["y_true"] = target_values
            chunk["y_pred"] = pred
            chunk["SMILES"] = frame.iloc[
                rows_written : rows_written + len(chunk)
            ]["SMILES"].to_numpy()
            chunk["uniprot|pfam"] = keys
            chunk["record_id"] = record_ids
            chunk["target"] = target_names
            source_rows = frame.iloc[rows_written : rows_written + len(chunk)]
            for metadata_column in [
                "source_id",
                "source_line",
                "activity_label",
                "raw_SMILES",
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
                if metadata_column in source_rows.columns:
                    chunk[metadata_column] = source_rows[metadata_column].to_numpy()
            chunk.to_csv(
                output_path,
                mode="a" if rows_written > 0 or batch_id > 0 else "w",
                header=rows_written == 0 and batch_id == 0,
                index=False,
            )
            rows_written += len(chunk)
            if batch_id % args.log_every == 0:
                print(
                    f"batch={batch_id} rows={rows_written}/{len(frame)} ",
                    f"elapsed={time.time() - start:.1f}s",
                    flush=True,
                )
    return {
        "rows": rows_written,
        "embedding_dim": EMBEDDING_DIM,
        "elapsed_seconds": time.time() - start,
        "output": str(output_path),
        "resumed_from_rows": existing_rows,
    }


def run_chembl(args) -> None:
    project_root = Path(args.project_root).resolve()
    data_root = project_root / "data" / "datasets" / args.data_split
    output_dir = Path(args.output_dir).resolve()
    checkpoint = Path(args.pretrained_model_path).resolve()
    protein_dir = Path(args.protein_embedding_dir).resolve()
    device = torch.device(args.device)
    model = load_model(checkpoint, device, args)
    manifest = {
        "mode": "chembl",
        "split_seed": args.split_seed,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256_file(checkpoint),
        "protein_embedding_dir": str(protein_dir),
        "device": str(device),
        "torch": torch.__version__,
        "outputs": {},
    }
    for split in args.splits:
        input_path = data_root / f"{split}_rs_{args.split_seed}_{args.data_split}.csv"
        frame = pd.read_csv(input_path)
        if args.limit is not None:
            frame = frame.iloc[: args.limit].copy()
        unnamed = [c for c in frame.columns if str(c).startswith("Unnamed:")]
        if "record_id" not in frame:
            frame["record_id"] = frame[unnamed[0]].astype(str) if unnamed else frame.index.astype(str)
        frame["target"] = frame["uniprot|pfam"].astype(str)
        output_path = output_dir / (
            f"residual_attention_{split}_{args.data_split}_seed_{args.split_seed}_.csv"
        )
        manifest["outputs"][split] = export_frame(
            frame, output_path, model, protein_dir, device, args
        )
    write_json(output_dir / "embedding_manifest.json", manifest)


def run_lit_pcba(args) -> None:
    if not args.input_csv or not args.target_manifest:
        raise ValueError("lit_pcba mode requires --input_csv and --target_manifest")
    frame = pd.read_csv(args.input_csv)
    mapping = json.loads(Path(args.target_manifest).read_text(encoding="utf-8"))[
        "target_to_embedding"
    ]
    checkpoint = Path(args.pretrained_model_path).resolve()
    device = torch.device(args.device)
    model = load_model(checkpoint, device, args)
    output = Path(args.output_dir) / (
        f"residual_attention_litpcba_{args.target_name}_{args.data_split}_"
        f"seed_{args.split_seed}_.csv"
    )
    result = export_frame(
        frame,
        output,
        model,
        Path(args.protein_embedding_dir),
        device,
        args,
        target_to_embedding=mapping,
    )
    write_json(
        output.with_suffix(".manifest.json"),
        {
            "mode": "lit_pcba",
            "target": args.target_name,
            "split_seed": args.split_seed,
            "input_csv": str(Path(args.input_csv).resolve()),
            "target_manifest": str(Path(args.target_manifest).resolve()),
            "protein_embedding_key": mapping[args.target_name],
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": sha256_file(checkpoint),
            "device": str(device),
            "torch": torch.__version__,
            "output": result,
        },
    )


def run_external(args) -> None:
    if not args.input_csv:
        raise ValueError("external mode requires --input_csv")
    frame = pd.read_csv(args.input_csv)
    required = {"SMILES", "uniprot|pfam"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"External CSV missing columns: {sorted(missing)}")
    if "pKi" not in frame.columns:
        if "Value" in frame.columns:
            frame["pKi"] = pd.to_numeric(frame["Value"], errors="coerce")
        elif "pActivity" in frame.columns:
            frame["pKi"] = pd.to_numeric(frame["pActivity"], errors="coerce")
        else:
            raise ValueError("External CSV needs pKi, Value, or pActivity as y_true")
    frame = frame.copy()
    frame["pKi"] = pd.to_numeric(frame["pKi"], errors="coerce")
    if args.external_label_transform == "pki_to_log10_uM":
        frame["pKi_original"] = frame["pKi"].to_numpy()
        frame["pKi"] = 6.0 - frame["pKi"]
        frame["Value_model"] = frame["pKi"].to_numpy()
    elif args.external_label_transform == "pki_to_neglog10_nM":
        frame["pKi_original"] = frame["pKi"].to_numpy()
        frame["pKi"] = frame["pKi"] - 9.0
        frame["Value_model"] = frame["pKi"].to_numpy()
    elif args.external_label_transform != "none":
        raise ValueError(f"Unsupported --external_label_transform: {args.external_label_transform}")
    if "record_id" not in frame.columns:
        if "bindingdb_reactant_set_id" in frame.columns:
            frame["record_id"] = frame["bindingdb_reactant_set_id"].astype(str)
        else:
            frame["record_id"] = frame.index.astype(str)
    if "raw_SMILES" not in frame.columns:
        frame["raw_SMILES"] = frame["SMILES"].astype(str)
    frame["SMILES"] = frame["SMILES"].astype(str).str.strip().str.split().str[0]
    before_graph_filter = len(frame)
    valid_graph = []
    for smiles in frame["SMILES"].astype(str):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            valid_graph.append(False)
            continue
        try:
            mol_to_graph_data_obj_simple(mol)
            valid_graph.append(True)
        except Exception:
            valid_graph.append(False)
    frame = frame.loc[np.asarray(valid_graph, dtype=bool)].reset_index(drop=True)
    dropped_graph_invalid = before_graph_filter - len(frame)
    if len(frame) == 0:
        raise ValueError("External CSV has no graph-compatible molecules after filtering")
    if "target" not in frame.columns:
        if "target_name" in frame.columns:
            frame["target"] = frame["target_name"].astype(str)
        else:
            frame["target"] = frame["uniprot|pfam"].astype(str)
    if args.limit is not None:
        frame = frame.iloc[: args.limit].copy()

    checkpoint = Path(args.pretrained_model_path).resolve()
    device = torch.device(args.device)
    model = load_model(checkpoint, device, args)
    output_name = args.output_name or (
        f"residual_attention_external_{args.data_split}_seed_{args.split_seed}_.csv"
    )
    output = Path(args.output_dir) / output_name
    result = export_frame(
        frame,
        output,
        model,
        Path(args.protein_embedding_dir),
        device,
        args,
    )
    write_json(
        output.with_suffix(".manifest.json"),
        {
            "mode": "external",
            "split_seed": args.split_seed,
            "input_csv": str(Path(args.input_csv).resolve()),
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": sha256_file(checkpoint),
            "protein_embedding_dir": str(Path(args.protein_embedding_dir).resolve()),
            "graph_filter": {
                "input_rows": int(before_graph_filter),
                "output_rows": int(len(frame)),
                "dropped_rows": int(dropped_graph_invalid),
            },
            "external_label_transform": args.external_label_transform,
            "device": str(device),
            "torch": torch.__version__,
            "output": result,
        },
    )


def parse_args():
    parser = argparse.ArgumentParser(description="TrustAffinity embedding generator")
    parser.add_argument("--mode", choices=["chembl", "lit_pcba", "external"], default="chembl")
    parser.add_argument("--project_root", type=Path, default=HERE.parents[2])
    parser.add_argument("--data_split", default="scaffold")
    parser.add_argument("--split_seed", type=int, choices=[0, 11, 42], required=True)
    parser.add_argument("--pretrained_model_path", required=True)
    parser.add_argument(
        "--protein_embedding_dir",
        type=Path,
        help="Defaults to data/protein_embeddings/{chembl,bindingdb} under the project root.",
    )
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--input_csv")
    parser.add_argument("--output_name")
    parser.add_argument(
        "--external_label_transform",
        choices=["none", "pki_to_log10_uM", "pki_to_neglog10_nM"],
        default="none",
        help=(
            "For external Ki data: pki_to_log10_uM maps pKi to log10(Ki_uM)=6-pKi; "
            "pki_to_neglog10_nM maps pKi to -log10(Ki_nM)=pKi-9."
        ),
    )
    parser.add_argument("--target_manifest")
    parser.add_argument("--target_name")
    parser.add_argument("--splits", nargs="+", default=["train", "valid", "test"])
    parser.add_argument("--limit", type=int)
    parser.add_argument("--batch_size_extractor", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--max_length", type=int, default=700)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--chem_embed_dim", type=int, default=300)
    parser.add_argument("--combined_dim", type=int, default=1004)
    parser.add_argument("--gnn_type", default="gin")
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--log_every", type=int, default=30)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.protein_embedding_dir is None:
        subset = "bindingdb" if args.mode == "external" else args.mode
        args.protein_embedding_dir = args.project_root / "data/protein_embeddings" / subset
    return args


def main() -> None:
    args = parse_args()
    seed_everything(args.split_seed)
    if args.mode == "chembl":
        run_chembl(args)
    elif args.mode == "lit_pcba":
        run_lit_pcba(args)
    else:
        run_external(args)


if __name__ == "__main__":
    main()
