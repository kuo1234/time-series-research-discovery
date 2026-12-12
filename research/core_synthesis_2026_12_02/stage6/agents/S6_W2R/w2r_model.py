"""Uniform Stage 6 W2-R heads and reference-pair set encoder."""
from __future__ import annotations

from typing import Literal

import torch
from torch import nn
import torch.nn.functional as F

ARM_NAMES = ("A", "B", "C", "C-shuffle", "C-xshuffle", "C-scalar")
PRIMARY_TRAINING_ARMS = ("C", "C-shuffle")
CORE_ANALYSIS_ARMS = ("A", "B", *PRIMARY_TRAINING_ARMS)
N_COLS = 15
N_ROWS = 15
PATCH_COUNT = N_COLS * N_ROWS
TOKEN_DIM = 896
PAIR_K = 8
PAIR_DIM = 64
PAIR_INPUT_DIM = 138
RR_DIM = 40
E_DIM = 42
POINTS_PER_COLUMN = 16


class PairSetEncoder(nn.Module):
    """Encode eight reference pairs for each patch, then reduce to 15 columns."""

    def __init__(self):
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(TOKEN_DIM, PAIR_DIM), nn.GELU())
        self.pair_projection = nn.Linear(PAIR_INPUT_DIM, PAIR_DIM)

    def forward(
        self,
        query_tokens: torch.Tensor,
        reference_tokens: torch.Tensor,
        distances: torch.Tensor,
        delta_t_points: torch.Tensor,
        mask: torch.Tensor,
        *,
        scalar_only: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return column pair vectors [B,15,128] and attention [B,225,8]."""
        if query_tokens.ndim != 3 or query_tokens.shape[1:] != (PATCH_COUNT, TOKEN_DIM):
            raise ValueError("query_tokens must have shape [B,225,896]")
        batch = query_tokens.shape[0]
        expected = (batch, PATCH_COUNT, PAIR_K)
        if reference_tokens.shape != (*expected, TOKEN_DIM):
            raise ValueError("reference_tokens must have shape [B,225,8,896]")
        if distances.shape != expected or delta_t_points.shape != expected or mask.shape != expected:
            raise ValueError("pair scalar and mask tensors must have shape [B,225,8]")
        mask = mask.to(dtype=torch.bool, device=query_tokens.device)
        if not torch.isfinite(query_tokens).all() or not torch.isfinite(
            reference_tokens
        ).all():
            raise FloatingPointError("pair encoder received nonfinite tokens")
        if not torch.isfinite(distances).all() or not torch.isfinite(
            delta_t_points
        ).all():
            raise FloatingPointError("pair encoder received nonfinite pair scalars")
        if torch.any(reference_tokens[~mask] != 0) or torch.any(
            distances[~mask] != 0
        ) or torch.any(delta_t_points[~mask] != 0):
            raise ValueError("masked pair padding must be exactly zero")

        phi_q = self.phi(query_tokens)
        phi_r = self.phi(reference_tokens)
        phi_residual = self.phi(query_tokens[:, :, None, :] - reference_tokens)
        if scalar_only:
            phi_r = torch.zeros_like(phi_r)
            phi_residual = torch.zeros_like(phi_residual)
        encoded_dt = torch.sign(delta_t_points) * torch.log1p(
            torch.abs(delta_t_points) / 240.0
        )
        ranks = torch.eye(PAIR_K, dtype=query_tokens.dtype, device=query_tokens.device)
        ranks = ranks.view(1, 1, PAIR_K, PAIR_K).expand(batch, PATCH_COUNT, -1, -1)
        joined = torch.cat(
            (
                phi_r,
                phi_residual,
                distances.unsqueeze(-1),
                encoded_dt.unsqueeze(-1),
                ranks,
            ),
            dim=-1,
        )
        if joined.shape[-1] != PAIR_INPUT_DIM:
            raise AssertionError("pair feature width must be 138")
        pair_tokens = self.pair_projection(joined)
        logits = (phi_q.unsqueeze(2) * pair_tokens).sum(dim=-1) / (PAIR_DIM**0.5)

        # Empty rows are legal after the registered shuffle-overlap mask. They
        # contribute an exact zero vector and cannot create an all--inf softmax.
        has_any = mask.any(dim=-1, keepdim=True)
        safe_mask = mask.clone()
        safe_mask[..., 0] |= ~has_any.squeeze(-1)
        logits = logits.masked_fill(~safe_mask, float("-inf"))
        weights = torch.softmax(logits, dim=-1)
        weights = torch.where(mask, weights, torch.zeros_like(weights))
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        patch_vectors = torch.sum(weights.unsqueeze(-1) * pair_tokens, dim=2)
        patch_vectors = torch.where(
            has_any, patch_vectors, torch.zeros_like(patch_vectors)
        )

        by_grid = patch_vectors.view(batch, N_ROWS, N_COLS, PAIR_DIM)
        column_mean = by_grid.mean(dim=1)
        column_max = by_grid.max(dim=1).values
        columns = torch.cat((column_mean, column_max), dim=-1)
        if not torch.isfinite(columns).all():
            raise FloatingPointError("pair set pooling produced nonfinite values")
        return columns, weights


class W2RModel(nn.Module):
    """One identical APP-derived architecture instantiated for each W2-R arm."""

    def __init__(self, arm: str):
        super().__init__()
        if arm not in ARM_NAMES:
            raise ValueError(f"unknown W2-R arm: {arm}")
        self.arm = arm
        self.norm = nn.LayerNorm(TOKEN_DIM)
        self.proj = nn.Linear(TOKEN_DIM, 128)
        self.rr_projection = nn.Linear(E_DIM, 128)
        self.pair_encoder = PairSetEncoder()
        self.pair_projection = nn.Linear(128, 128)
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

    def encode_pair(
        self,
        query_tokens: torch.Tensor,
        reference_tokens: torch.Tensor,
        distances: torch.Tensor,
        delta_t_points: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.pair_encoder(
            query_tokens,
            reference_tokens,
            distances,
            delta_t_points,
            mask,
            scalar_only=self.arm == "C-scalar",
        )

    def forward(
        self,
        query_tokens: torch.Tensor,
        e_features: torch.Tensor | None = None,
        pair_columns: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return 240 repeated point logits; e and p are zeroed by arm contract."""
        if query_tokens.ndim != 3 or query_tokens.shape[1:] != (
            PATCH_COUNT,
            TOKEN_DIM,
        ):
            raise ValueError("W2-R query tokens must have shape [B,225,896]")
        batch = query_tokens.shape[0]
        if not torch.isfinite(query_tokens).all():
            raise FloatingPointError("W2-R model inputs must be finite")

        token_grid = query_tokens.view(batch, N_ROWS, N_COLS, TOKEN_DIM)
        column_tokens = token_grid.mean(dim=1)
        hidden = torch.relu(self.proj(self.norm(column_tokens)))
        if self.arm == "A":
            # Do not inspect either auxiliary input in the query-only baseline.
            e_used = query_tokens.new_zeros((batch, N_COLS, E_DIM))
            p_used = query_tokens.new_zeros((batch, N_COLS, 128))
        elif self.arm == "B":
            if e_features is None:
                raise ValueError("B requires its standardized e_features input")
            if e_features.shape != (batch, N_COLS, E_DIM):
                raise ValueError("e_features must have shape [B,15,42]")
            if not torch.isfinite(e_features).all():
                raise FloatingPointError("W2-R model inputs must be finite")
            e_used = e_features
            p_used = query_tokens.new_zeros((batch, N_COLS, 128))
        else:
            if e_features is None:
                raise ValueError(f"{self.arm} requires its standardized e_features input")
            if pair_columns is None:
                raise ValueError(f"{self.arm} requires its encoded pair_columns input")
            if e_features.shape != (batch, N_COLS, E_DIM):
                raise ValueError("e_features must have shape [B,15,42]")
            if pair_columns.shape != (batch, N_COLS, 128):
                raise ValueError("pair_columns must have shape [B,15,128]")
            if not torch.isfinite(e_features).all() or not torch.isfinite(
                pair_columns
            ).all():
                raise FloatingPointError("W2-R model inputs must be finite")
            e_used = e_features
            p_used = pair_columns
        hidden = hidden + self.rr_projection(e_used) + self.pair_projection(p_used)
        hidden = hidden + self.position
        for layer in self.layers:
            hidden = layer(hidden)
        column_logits = self.head(hidden).squeeze(-1)
        return column_logits.repeat_interleave(POINTS_PER_COLUMN, dim=1)


def create_w2r_model(arm: str) -> W2RModel:
    return W2RModel(arm)


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def column_logits(point_logits: torch.Tensor) -> torch.Tensor:
    if point_logits.ndim != 2 or point_logits.shape[1] != N_COLS * POINTS_PER_COLUMN:
        raise ValueError("point logits must have shape [B,240]")
    return point_logits.view(-1, N_COLS, POINTS_PER_COLUMN).mean(dim=-1)


__all__ = [
    "ARM_NAMES",
    "CORE_ANALYSIS_ARMS",
    "E_DIM",
    "PAIR_K",
    "PairSetEncoder",
    "PRIMARY_TRAINING_ARMS",
    "W2RModel",
    "column_logits",
    "count_parameters",
    "create_w2r_model",
]
