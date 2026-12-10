"""Frozen-token Q heads for the registered Stage 6 W2-Q pilot."""
from __future__ import annotations

import torch
from torch import nn

ARMS = ("Q0", "Q1", "Q2", "Q3")
LAYERS = (4, 8, 12)
N_COLS = 15
TOKEN_DIM = 896
POINTS_PER_COL = 16


class W2QModel(nn.Module):
    """P5 APP point head, with only Q1-Q3 receiving the three-layer input."""

    def __init__(self, arm: str):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(f"unknown W2-Q arm: {arm}")
        self.arm = arm
        input_dim = TOKEN_DIM if arm == "Q0" else len(LAYERS) * TOKEN_DIM
        self.norm = nn.LayerNorm(input_dim)
        self.proj = nn.Linear(input_dim, 128)
        self.position = nn.Parameter(torch.empty(1, N_COLS, 128))
        nn.init.normal_(self.position, std=0.02)
        self.layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=128,
                    nhead=4,
                    dim_feedforward=512,
                    dropout=0.1,
                    activation="relu",
                    batch_first=True,
                )
                for _ in range(2)
            ]
        )
        self.head = nn.Linear(128, 1)

    def column_logits(self, tokens: torch.Tensor) -> torch.Tensor:
        if tokens.ndim != 4 or tokens.shape[1:] != (3, N_COLS, TOKEN_DIM):
            raise ValueError("tokens must have shape [B,3,15,896]")
        if not torch.isfinite(tokens).all():
            raise FloatingPointError("W2-Q tokens must be finite")
        if self.arm == "Q0":
            features = tokens[:, 2]
        else:
            # Layer order is the registered (4, 8, 12) order.
            features = tokens.permute(0, 2, 1, 3).reshape(
                tokens.shape[0], N_COLS, len(LAYERS) * TOKEN_DIM
            )
        hidden = torch.relu(self.proj(self.norm(features)))
        hidden = hidden + self.position
        for layer in self.layers:
            hidden = layer(hidden)
        return self.head(hidden).squeeze(-1)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Return 240 point logits by repeating each 16-point column logit."""
        return self.column_logits(tokens).repeat_interleave(POINTS_PER_COL, dim=1)


def create_w2q_model(arm: str) -> W2QModel:
    return W2QModel(arm)


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


__all__ = [
    "ARMS",
    "LAYERS",
    "N_COLS",
    "POINTS_PER_COL",
    "TOKEN_DIM",
    "W2QModel",
    "count_parameters",
    "create_w2q_model",
]
