from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def seed_everything(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sha256_file(path: Path, block_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(block_size):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def str2bool(value):
    if isinstance(value, bool):
        return value
    value = value.lower()
    if value in {"yes", "true", "t", "y", "1"}:
        return True
    if value in {"no", "false", "f", "n", "0"}:
        return False
    raise ValueError(f"Boolean value expected, got {value!r}")


def load_and_split_data(data, args):
    md_columns = [str(i) for i in range(args.num_clusters)]
    missing = [column for column in md_columns if column not in data.columns]
    if missing:
        raise ValueError(f"Missing MD feature columns: {missing[:10]}")
    x = data[md_columns].to_numpy(dtype=np.float32, copy=True)
    if str(args.include_y_pred_flag) == "True":
        x = np.concatenate(
            [x, data["y_pred"].to_numpy(dtype=np.float32)[:, None]], axis=1
        )
    y = np.abs(
        data["y_true"].to_numpy(dtype=np.float32)
        - data["y_pred"].to_numpy(dtype=np.float32)
    )
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("MD features or residual targets contain NaN/Inf")
    return x, y


class SimpleMLP(nn.Module):
    def __init__(self, input_size: int = 50):
        super().__init__()
        self.fc1 = nn.Linear(input_size, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


class DropoutMLP(nn.Module):
    def __init__(self, input_size: int = 50, dropout: float = 0.1):
        super().__init__()
        self.fc1 = nn.Linear(input_size, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.dropout(F.relu(self.fc1(x)))
        x = self.dropout(F.relu(self.fc2(x)))
        return self.fc3(x)


class ResidualBlock(nn.Module):
    def __init__(self, hidden_size: int, dropout: float):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size),
        )

    def forward(self, x):
        return F.silu(x + self.block(x))


class ResidualMLP(nn.Module):
    def __init__(self, input_size: int = 50, hidden_size: int = 128, dropout: float = 0.1):
        super().__init__()
        self.input = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.blocks = nn.Sequential(
            ResidualBlock(hidden_size, dropout),
            ResidualBlock(hidden_size, dropout),
        )
        self.output = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, 64),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        x = self.input(x)
        x = self.blocks(x)
        return self.output(x)


class GatedMLP(nn.Module):
    def __init__(self, input_size: int = 50, hidden_size: int = 128, dropout: float = 0.1):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(input_size, input_size),
            nn.Sigmoid(),
        )
        self.backbone = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.LayerNorm(hidden_size // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 1),
        )

    def forward(self, x):
        return self.backbone(x * self.gate(x))


class TinyTransformerHead(nn.Module):
    def __init__(
        self,
        input_size: int = 50,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError("transformer_d_model must be divisible by transformer_nhead")
        self.input_size = int(input_size)
        self.value_proj = nn.Linear(1, d_model)
        self.position = nn.Parameter(torch.zeros(1, self.input_size, d_model))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.pool_score = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 1),
        )
        self.output = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    def forward(self, x):
        tokens = self.value_proj(x.unsqueeze(-1)) + self.position[:, : x.shape[1], :]
        encoded = self.encoder(tokens)
        weights = torch.softmax(self.pool_score(encoded).squeeze(-1), dim=-1)
        pooled = torch.sum(encoded * weights.unsqueeze(-1), dim=1)
        return self.output(pooled)


def _config_value(config: Any, key: str, default: Any) -> Any:
    if config is None:
        return default
    if isinstance(config, dict):
        return config.get(key, default)
    return getattr(config, key, default)


def get_head_config(config: Any = None, input_size: int | None = None) -> dict[str, Any]:
    out = {
        "head_architecture": str(_config_value(config, "head_architecture", "mlp")),
        "head_hidden_size": int(_config_value(config, "head_hidden_size", 128)),
        "head_dropout": float(_config_value(config, "head_dropout", 0.1)),
        "transformer_d_model": int(_config_value(config, "transformer_d_model", 64)),
        "transformer_nhead": int(_config_value(config, "transformer_nhead", 4)),
        "transformer_layers": int(_config_value(config, "transformer_layers", 2)),
    }
    if input_size is not None:
        out["input_size"] = int(input_size)
    return out


def build_head_model(input_size: int, config: Any = None) -> nn.Module:
    head_config = get_head_config(config, input_size=input_size)
    architecture = head_config["head_architecture"]
    hidden_size = head_config["head_hidden_size"]
    dropout = head_config["head_dropout"]
    if architecture == "mlp":
        return SimpleMLP(input_size=input_size)
    if architecture == "dropout_mlp":
        return DropoutMLP(input_size=input_size, dropout=dropout)
    if architecture == "residual_mlp":
        return ResidualMLP(input_size=input_size, hidden_size=hidden_size, dropout=dropout)
    if architecture == "gated_mlp":
        return GatedMLP(input_size=input_size, hidden_size=hidden_size, dropout=dropout)
    if architecture == "tiny_transformer":
        return TinyTransformerHead(
            input_size=input_size,
            d_model=head_config["transformer_d_model"],
            nhead=head_config["transformer_nhead"],
            num_layers=head_config["transformer_layers"],
            dropout=dropout,
        )
    raise ValueError(f"Unsupported head_architecture: {architecture}")
