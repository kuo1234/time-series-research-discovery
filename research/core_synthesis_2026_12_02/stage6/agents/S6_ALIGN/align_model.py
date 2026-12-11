"""W2-R-capacity models for the preregistered time/phase matching pilot.

The column head and pair-set encoder dimensions mirror ``S6_W2R/w2r_model.py``.
The four registered arms differ only in whether and how the common C selection
is encoded; the parameter inventory is identical.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import nn

W2R_DIR = Path(__file__).resolve().parents[1] / "S6_W2R"
if str(W2R_DIR) not in sys.path:
    sys.path.insert(0, str(W2R_DIR))

from w2r_model import (  # noqa: E402
    E_DIM,
    N_COLS,
    N_ROWS,
    PAIR_DIM,
    PAIR_INPUT_DIM,
    PAIR_K,
    POINTS_PER_COLUMN,
    TOKEN_DIM,
)

try:
    from .align_contract import ALIGNMENT_ARMS, ARM_FEATURE_MODE, ARM_MATCH_MODE
except ImportError:  # direct script/test invocation from this directory
    from align_contract import ALIGNMENT_ARMS, ARM_FEATURE_MODE, ARM_MATCH_MODE


class AlignmentPairSetEncoder(nn.Module):
    """Exact W2-R dimensions with explicit scalar/time-only controls."""

    def __init__(self, feature_mode: str):
        super().__init__()
        if feature_mode not in ("full", "scalar", "time_distance"):
            raise ValueError(f"unknown alignment feature mode {feature_mode!r}")
        self.feature_mode = feature_mode
        self.phi = nn.Sequential(nn.Linear(TOKEN_DIM, PAIR_DIM), nn.GELU())
        self.pair_projection = nn.Linear(PAIR_INPUT_DIM, PAIR_DIM)

    def forward(
        self,
        query_tokens: torch.Tensor,
        reference_tokens: torch.Tensor,
        distances: torch.Tensor,
        delta_t_points: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if query_tokens.ndim != 3 or query_tokens.shape[1:] != (
            N_ROWS * N_COLS,
            TOKEN_DIM,
        ):
            raise ValueError("query_tokens must have shape [B,225,896]")
        batch = query_tokens.shape[0]
        expected = (batch, N_ROWS * N_COLS, PAIR_K)
        if (
            reference_tokens.shape != (*expected, TOKEN_DIM)
            or distances.shape != expected
            or delta_t_points.shape != expected
            or mask.shape != expected
        ):
            raise ValueError("reference pair tensors must match [B,225,8,(896)]")
        mask = mask.to(device=query_tokens.device, dtype=torch.bool)
        if not torch.isfinite(query_tokens).all() or not torch.isfinite(
            reference_tokens
        ).all():
            raise FloatingPointError("alignment pair encoder received nonfinite tokens")
        if not torch.isfinite(distances).all() or not torch.isfinite(
            delta_t_points
        ).all():
            raise FloatingPointError("alignment pair scalars are nonfinite")
        if torch.any(reference_tokens[~mask] != 0) or torch.any(
            distances[~mask] != 0
        ) or torch.any(delta_t_points[~mask] != 0):
            raise ValueError("masked pair padding must be exactly zero")

        phi_q = self.phi(query_tokens)
        phi_r = self.phi(reference_tokens)
        phi_residual = self.phi(
            query_tokens[:, :, None, :] - reference_tokens
        )
        encoded_distance = distances
        ranks = torch.eye(
            PAIR_K, dtype=query_tokens.dtype, device=query_tokens.device
        ).view(1, 1, PAIR_K, PAIR_K).expand(batch, N_ROWS * N_COLS, -1, -1)
        if self.feature_mode in ("scalar", "time_distance"):
            phi_r = torch.zeros_like(phi_r)
            phi_residual = torch.zeros_like(phi_residual)
        if self.feature_mode == "time_distance":
            encoded_distance = torch.zeros_like(encoded_distance)
            ranks = torch.zeros_like(ranks)
        encoded_dt = torch.sign(delta_t_points) * torch.log1p(
            torch.abs(delta_t_points) / 240.0
        )
        joined = torch.cat(
            (
                phi_r,
                phi_residual,
                encoded_distance.unsqueeze(-1),
                encoded_dt.unsqueeze(-1),
                ranks,
            ),
            dim=-1,
        )
        if joined.shape[-1] != PAIR_INPUT_DIM:
            raise AssertionError("pair feature width diverged from W2-R's 138")
        pair_tokens = self.pair_projection(joined)
        logits = (phi_q.unsqueeze(2) * pair_tokens).sum(dim=-1) / (PAIR_DIM**0.5)

        has_any = mask.any(dim=-1, keepdim=True)
        safe_mask = mask.clone()
        safe_mask[..., 0] |= ~has_any.squeeze(-1)
        weights = torch.softmax(logits.masked_fill(~safe_mask, float("-inf")), dim=-1)
        weights = torch.where(mask, weights, torch.zeros_like(weights))
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        patch_vectors = torch.sum(weights.unsqueeze(-1) * pair_tokens, dim=2)
        patch_vectors = torch.where(has_any, patch_vectors, torch.zeros_like(patch_vectors))
        by_grid = patch_vectors.view(batch, N_ROWS, N_COLS, PAIR_DIM)
        columns = torch.cat((by_grid.mean(dim=1), by_grid.max(dim=1).values), dim=-1)
        if not torch.isfinite(columns).all():
            raise FloatingPointError("alignment pair pooling produced nonfinite values")
        return columns, weights


class AlignmentModel(nn.Module):
    """APP-derived W2-R head for one preregistered S6_ALIGN arm."""

    def __init__(self, arm: str):
        super().__init__()
        if arm not in ALIGNMENT_ARMS:
            raise ValueError(f"unknown S6_ALIGN arm: {arm}")
        self.arm = arm
        self.match_mode = ARM_MATCH_MODE[arm]
        self.feature_mode = (
            "full" if ARM_FEATURE_MODE[arm] == "summary" else ARM_FEATURE_MODE[arm]
        )
        self.norm = nn.LayerNorm(TOKEN_DIM)
        self.proj = nn.Linear(TOKEN_DIM, 128)
        self.rr_projection = nn.Linear(E_DIM, 128)
        self.pair_encoder = AlignmentPairSetEncoder(self.feature_mode)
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
        )

    def forward(
        self,
        query_tokens: torch.Tensor,
        e_features: torch.Tensor | None = None,
        pair_columns: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if query_tokens.ndim != 3 or query_tokens.shape[1:] != (
            N_ROWS * N_COLS,
            TOKEN_DIM,
        ):
            raise ValueError("query_tokens must have shape [B,225,896]")
        if not torch.isfinite(query_tokens).all():
            raise FloatingPointError("alignment model received nonfinite query tokens")
        batch = query_tokens.shape[0]
        if e_features is None or pair_columns is None:
            raise ValueError("all S6_ALIGN arms require e_features and pair_columns")
        if e_features.shape != (batch, N_COLS, E_DIM):
            raise ValueError("e_features must have shape [B,15,42]")
        if pair_columns.shape != (batch, N_COLS, 128):
            raise ValueError("pair_columns must have shape [B,15,128]")
        if not torch.isfinite(e_features).all() or not torch.isfinite(
            pair_columns
        ).all():
            raise FloatingPointError("alignment model auxiliary inputs are nonfinite")

        token_grid = query_tokens.view(batch, N_ROWS, N_COLS, TOKEN_DIM)
        column_tokens = token_grid.mean(dim=1)
        hidden = torch.relu(self.proj(self.norm(column_tokens)))
        hidden = (
            hidden
            + self.rr_projection(e_features)
            + self.pair_projection(pair_columns)
            + self.position
        )
        for layer in self.layers:
            hidden = layer(hidden)
        return self.head(hidden).squeeze(-1).repeat_interleave(
            POINTS_PER_COLUMN, dim=1
        )


def create_alignment_model(arm: str) -> AlignmentModel:
    return AlignmentModel(arm)


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


__all__ = [
    "ALIGNMENT_ARMS",
    "ARM_FEATURE_MODE",
    "ARM_MATCH_MODE",
    "AlignmentModel",
    "create_alignment_model",
    "count_parameters",
]
