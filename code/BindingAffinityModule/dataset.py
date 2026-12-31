from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path
from typing import Dict, Sequence

import pandas as pd
import torch
import torch_geometric
from rdkit import Chem
from torch.utils.data import Dataset


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ORIGINAL_DIR = PROJECT_ROOT / "code" / "BindingAffinityModule"
if str(ORIGINAL_DIR) not in sys.path:
    sys.path.insert(0, str(ORIGINAL_DIR))

from models.ligand_graph_features import mol_to_graph_data_obj_simple  # noqa: E402


class BindingInferenceDataset(Dataset):
    """Lazy, path-configurable dataset for labeled ChEMBL or unlabeled LIT data."""

    def __init__(
        self,
        frame: pd.DataFrame,
        protein_embedding_dir: Path,
        target_to_embedding: Dict[str, str] | None = None,
    ) -> None:
        self.frame = frame.reset_index(drop=True).copy()
        self.embedding_dir = Path(protein_embedding_dir)
        self.target_to_embedding = target_to_embedding or {}
        required = {"SMILES"}
        missing = required - set(self.frame.columns)
        if missing:
            raise ValueError(f"Dataset missing columns: {sorted(missing)}")

    def __len__(self) -> int:
        return len(self.frame)

    def _embedding_key(self, row: pd.Series) -> str:
        if "uniprot|pfam" in row and pd.notna(row["uniprot|pfam"]):
            return str(row["uniprot|pfam"])
        target = str(row.get("target", ""))
        if target not in self.target_to_embedding:
            raise KeyError(f"No protein embedding mapping for target={target!r}")
        return self.target_to_embedding[target]

    @lru_cache(maxsize=256)
    def _load_embedding(self, key: str) -> torch.Tensor:
        filename = f"{key.replace('|', '_')}_seq_emb_2.pt"
        path = self.embedding_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"Protein embedding not found: {path}")
        value = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(value, (list, tuple)):
            value = value[0]
        if value.ndim == 3 and value.shape[0] == 1:
            value = value[0]
        if value.ndim != 2:
            raise ValueError(f"Unexpected embedding shape {tuple(value.shape)}: {path}")
        return value.float()

    def __getitem__(self, index: int):
        row = self.frame.iloc[index]
        smiles = str(row["SMILES"])
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            record_id = row.get("record_id", index)
            raise ValueError(f"Invalid SMILES for record_id={record_id}: {smiles}")
        key = self._embedding_key(row)
        target = float(row["pKi"]) if "pKi" in row and pd.notna(row["pKi"]) else float("nan")
        record_id = str(row.get("record_id", row.get("source_index", index)))
        target_name = str(row.get("target", key))
        return self._load_embedding(key), mol, target, record_id, target_name, key


def collate_fn(batch: Sequence, max_length: int):
    embeddings, mols, targets, record_ids, target_names, embedding_keys = zip(*batch)
    padded = []
    masks = []
    for emb in embeddings:
        emb = emb[:max_length]
        length, width = emb.shape
        pad_len = max_length - length
        padded.append(torch.cat((emb, torch.zeros((pad_len, width))), dim=0))
        masks.append(
            torch.cat((torch.ones((length, width)), torch.zeros((pad_len, width))), dim=0)
        )
    graphs = [mol_to_graph_data_obj_simple(mol) for mol in mols]
    graph_batch = torch_geometric.data.Batch.from_data_list(graphs)
    return (
        torch.stack(padded),
        torch.stack(masks),
        graph_batch,
        torch.tensor(targets, dtype=torch.float32),
        list(record_ids),
        list(target_names),
        list(embedding_keys),
    )
