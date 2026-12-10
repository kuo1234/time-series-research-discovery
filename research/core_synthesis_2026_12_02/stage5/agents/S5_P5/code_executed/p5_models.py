"""S5-P5 model-arm definitions and synthetic forward-only helpers.

No optimizer, training loop, labels, or evaluation metric is imported here.
EGR-old delegates to P4's frozen ``EGRv2`` and ``OldTransformStore`` at runtime.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
STAGE5 = HERE.parents[1]
_P4_CANDIDATES = (
    HERE.parent / "S5_P4",
    HERE.parent.parent / "S5_P4" / "code",
)
S5_P4_CODE = next(
    (candidate for candidate in _P4_CANDIDATES if (candidate / "s5_p4.py").is_file()),
    _P4_CANDIDATES[0],
)
N_COLS = 15
COL_POINTS = 16
D_TOKEN = 896
RR_LOCAL_DIM = 40
RR_CONTEXT_DIM = 4
RR_GATE_INPUT_DIM = 128 + 8 + 44 + RR_LOCAL_DIM + RR_CONTEXT_DIM
SHUFFLE_SEED = 20261211
MODEL_ARMS = ("EGR-old", "RR-gate-only", "RR-shuffle", "EGR-RR", "APP")


def _load_module(module_name: str, source: Path):
    source = source.resolve()
    if str(source.parent) not in sys.path:
        sys.path.insert(0, str(source.parent))
    spec = importlib.util.spec_from_file_location(module_name, source)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {source}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def create_old_transform_store(index):
    """Construct the exact P4 A1 ``OldTransformStore``; do not reimplement it."""
    module = _load_module("s5_p4_a1_dev_for_s5p5", S5_P4_CODE / "s5_p4_a1_dev.py")
    return module.OldTransformStore(index)


def create_model(arm: str) -> nn.Module:
    """Build one registered model arm without creating an optimizer."""
    if arm not in MODEL_ARMS:
        raise ValueError(f"Unknown S5-P5 model arm: {arm}")
    if arm == "APP":
        return APPPointModel()

    p4_module = _load_module("s5_p4_for_s5p5_models", S5_P4_CODE / "s5_p4.py")
    frozen_egr_class = p4_module.EGRv2
    if arm == "EGR-old":
        return frozen_egr_class()

    add_profile_expert = arm in ("RR-shuffle", "EGR-RR")
    gate_outputs = 6 if add_profile_expert else 5

    class RRArmModel(frozen_egr_class):
        def __init__(self):
            super().__init__()
            self.rr_profile_expert = (
                nn.Sequential(
                    nn.Linear(RR_LOCAL_DIM, 64),
                    nn.GELU(),
                    nn.Linear(64, 1),
                )
                if add_profile_expert
                else None
            )
            self.gate = nn.Sequential(
                nn.Linear(RR_GATE_INPUT_DIM, 64),
                nn.GELU(),
                nn.Linear(64, gate_outputs),
            )
            self.s5p5_arm = arm

        def forward(
            self,
            token: torch.Tensor,
            novelty8: torch.Tensor,
            point_expert_logits: torch.Tensor,
            sequence_stats: torch.Tensor,
            sequence_hidden_mean: torch.Tensor,
            rr_features: torch.Tensor,
            rr_context: torch.Tensor,
            *,
            return_gate: bool = False,
            return_details: bool = False,
        ):
            hidden = self.encode_features(token)
            x = hidden + self.position
            for layer in self.layers:
                x = layer(x)
            appearance = self.appearance_head(x).squeeze(-1)
            ctx32 = self.context_proj(sequence_hidden_mean)
            ctx44 = torch.cat((sequence_stats, ctx32), dim=-1)
            ctx44 = ctx44[:, None, :].expand(-1, N_COLS, -1)
            rr_ctx = rr_context[:, None, :].expand(-1, N_COLS, -1)
            gate_input = torch.cat(
                (hidden, novelty8, ctx44, rr_features, rr_ctx), dim=-1
            )
            gate_weights = torch.softmax(self.gate(gate_input), dim=-1)

            experts_by_column = [
                point_expert_logits.reshape(
                    len(token), N_COLS, COL_POINTS, 4
                ).mean(dim=2),
                appearance.unsqueeze(-1),
            ]
            if self.rr_profile_expert is not None:
                rr_profile = self.rr_profile_expert(rr_features)
                experts_by_column.append(rr_profile)
            expert_columns = torch.cat(experts_by_column, dim=-1)
            point_weights = gate_weights.repeat_interleave(COL_POINTS, dim=1)
            point_experts = torch.cat(
                (
                    point_expert_logits,
                    appearance.repeat_interleave(COL_POINTS, dim=1).unsqueeze(-1),
                ),
                dim=-1,
            )
            if self.rr_profile_expert is not None:
                point_experts = torch.cat(
                    (
                        point_experts,
                        rr_profile.repeat_interleave(COL_POINTS, dim=1),
                    ),
                    dim=-1,
                )
            point_logits = torch.sum(point_weights * point_experts, dim=-1)

            if not (return_gate or return_details):
                return point_logits
            if return_details:
                contributions = gate_weights * expert_columns
                entropy = -torch.sum(
                    gate_weights
                    * torch.log(torch.clamp(gate_weights, min=1e-12)),
                    dim=-1,
                )
                return {
                    "point_logits": point_logits,
                    "gate_weights": gate_weights,
                    "expert_logits_by_column": expert_columns,
                    "weighted_logit_contributions": contributions,
                    "gate_entropy_by_column": entropy,
                }
            return point_logits, gate_weights

    RRArmModel.__name__ = f"S5P5_{arm.replace('-', '_')}"
    return RRArmModel()


class APPPointModel(nn.Module):
    """P1 M3 architecture: appearance-only transformer readout, repeated to points."""

    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(D_TOKEN)
        self.proj = nn.Linear(D_TOKEN, 128)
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

    def forward(self, token: torch.Tensor) -> torch.Tensor:
        if token.ndim != 3 or token.shape[1:] != (N_COLS, D_TOKEN):
            raise ValueError(f"APP expects [B,15,896], got {tuple(token.shape)}")
        x = torch.relu(self.proj(self.norm(token)))
        x = x + self.position
        for layer in self.layers:
            x = layer(x)
        column_logits = self.head(x).squeeze(-1)
        return column_logits.repeat_interleave(COL_POINTS, dim=1)


def shuffle_rr_windows(
    rr_features: torch.Tensor | Any,
    valid_windows: torch.Tensor | Any,
    sequence_index: int,
) -> tuple[torch.Tensor, np.ndarray]:
    """Permute whole [15,40] RR window blocks, leaving context untouched."""
    is_tensor = isinstance(rr_features, torch.Tensor)
    values = (
        rr_features.detach().cpu().numpy()
        if is_tensor
        else np.asarray(rr_features, dtype=np.float32)
    )
    valid = (
        valid_windows.detach().cpu().numpy().astype(bool)
        if isinstance(valid_windows, torch.Tensor)
        else np.asarray(valid_windows, dtype=bool)
    )
    if values.ndim != 3 or values.shape[1:] != (N_COLS, RR_LOCAL_DIM):
        raise ValueError("RR shuffle expects [n_windows,15,40]")
    if valid.shape != (len(values),):
        raise ValueError("valid window mask shape mismatch")
    valid_indices = np.flatnonzero(valid)
    permutation = np.arange(len(values), dtype=np.int64)
    if len(valid_indices):
        rng = np.random.default_rng(SHUFFLE_SEED + int(sequence_index))
        permutation[valid_indices] = rng.permutation(valid_indices)
    shuffled = values.copy()
    shuffled[valid_indices] = values[permutation[valid_indices]]
    if is_tensor:
        return torch.as_tensor(shuffled, dtype=rr_features.dtype), permutation
    return torch.from_numpy(shuffled), permutation


def count_parameters(model: nn.Module) -> dict[str, int]:
    return {
        "total": sum(parameter.numel() for parameter in model.parameters()),
        "trainable": sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        ),
    }


def synthetic_forward_checks(device: str = "cpu") -> dict[str, Any]:
    """Forward/shape-only checks; synthetic tensors, no training or metrics."""
    batch = 2
    token = torch.randn(batch, N_COLS, D_TOKEN, device=device)
    novelty8 = torch.randn(batch, N_COLS, 8, device=device)
    point_experts = torch.randn(batch, N_COLS * COL_POINTS, 4, device=device)
    sequence_stats = torch.randn(batch, 12, device=device)
    sequence_hidden_mean = torch.randn(batch, 128, device=device)
    rr_features = torch.randn(batch, N_COLS, RR_LOCAL_DIM, device=device)
    rr_context = torch.randn(batch, RR_CONTEXT_DIM, device=device)
    outputs: dict[str, Any] = {}
    for arm in MODEL_ARMS:
        model = create_model(arm).to(device).eval()
        with torch.no_grad():
            if arm == "APP":
                logits = model(token)
                gates = None
            elif arm == "EGR-old":
                logits, gates = model(
                    token,
                    novelty8,
                    point_experts,
                    sequence_stats,
                    sequence_hidden_mean,
                    return_gate=True,
                )
            else:
                details = model(
                    token,
                    novelty8,
                    point_experts,
                    sequence_stats,
                    sequence_hidden_mean,
                    rr_features,
                    rr_context,
                    return_details=True,
                )
                logits = details["point_logits"]
                gates = details["gate_weights"]
                expected_experts = 5 if arm == "RR-gate-only" else 6
                if details["weighted_logit_contributions"].shape != (
                    batch,
                    N_COLS,
                    expected_experts,
                ):
                    raise AssertionError(f"{arm}: contribution shape mismatch")
                if details["gate_entropy_by_column"].shape != (batch, N_COLS):
                    raise AssertionError(f"{arm}: entropy shape mismatch")
            if logits.shape != (batch, N_COLS * COL_POINTS):
                raise AssertionError(f"{arm}: unexpected point-logit shape {logits.shape}")
            if not torch.isfinite(logits).all():
                raise AssertionError(f"{arm}: nonfinite synthetic forward")
            if gates is not None:
                expected = 5 if arm in ("EGR-old", "RR-gate-only") else 6
                if gates.shape != (batch, N_COLS, expected):
                    raise AssertionError(f"{arm}: unexpected gate shape {gates.shape}")
                if not torch.allclose(
                    gates.sum(dim=-1),
                    torch.ones(batch, N_COLS, device=device),
                    atol=1e-6,
                ):
                    raise AssertionError(f"{arm}: gate weights do not sum to one")
        outputs[arm] = {
            "logits_shape": list(logits.shape),
            "gate_shape": None if gates is None else list(gates.shape),
            "parameter_count": count_parameters(model),
        }
    shuffle_fixture = torch.randn(7, N_COLS, RR_LOCAL_DIM, device=device)
    shuffle_valid = torch.ones(7, dtype=torch.bool, device=device)
    shuffled, permutation = shuffle_rr_windows(
        shuffle_fixture, shuffle_valid, 7
    )
    shuffled_again, permutation_again = shuffle_rr_windows(
        shuffle_fixture, shuffle_valid, 7
    )
    if not np.array_equal(permutation, permutation_again) or not torch.equal(
        shuffled, shuffled_again
    ):
        raise AssertionError("RR-shuffle must be reproducible for a fixed sequence index")
    return {
        "status": "PASS_SYNTHETIC_FORWARD_ONLY",
        "device": device,
        "model_arms": outputs,
        "rr_shuffle_seed_rule": "20261211 + sequence_index",
        "training_performed": False,
        "labels_read": False,
        "metrics_computed": False,
    }


__all__ = [
    "APPPointModel",
    "MODEL_ARMS",
    "count_parameters",
    "create_model",
    "create_old_transform_store",
    "shuffle_rr_windows",
    "synthetic_forward_checks",
]
