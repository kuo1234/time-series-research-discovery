#!/usr/bin/env python3
"""Phase 2 supervised readout models and P5-compatible fitting primitives.

The fixed expert inputs are sequence-wise, column-wise rank logits.  The APP
module is loaded from the read-only P5 implementation; no P5 source is copied
or modified.
"""
from __future__ import annotations

import importlib.util
import random
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


HERE = Path(__file__).resolve().parent
STAGE7 = HERE.parents[1]
S5_P5_MODELS = (
    STAGE7.parent
    / "stage5"
    / "agents"
    / "S5_P5"
    / "code_executed"
    / "p5_models.py"
)
N_COLS = 15
COL_POINTS = 16
D_TOKEN = 896
CONTEXT_STATS_DIM = 6
HIDDEN_CONTEXT_DIM = 32
SEQUENCE_CONTEXT_DIM = CONTEXT_STATS_DIM + HIDDEN_CONTEXT_DIM
SEEDS = (20261208, 20261209, 20261210)


def _load_p5_models():
    """Load P5 model definitions without importing its training/data pipeline."""
    path = S5_P5_MODELS.resolve(strict=True)
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    name = "s7_p2_readonly_p5_models"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load read-only P5 model definitions: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


P5_MODELS = _load_p5_models()


class P2EGRModel(nn.Module):
    """P5 APP backbone plus a softmax gate over fixed experts and APP.

    S7-P2 has no registered source for P5's legacy ``novelty8`` input and does
    not fabricate one.  The gate therefore sees the learned 128-D token
    features and the registered 38-D sequence context (6 fixed-score
    statistics + projected 32-D sequence feature mean).
    """

    def __init__(self, n_fixed_experts: int):
        super().__init__()
        if n_fixed_experts != 2:
            raise ValueError("S7-P2-A1 requires exactly two fixed expert slots")
        self.n_fixed_experts = int(n_fixed_experts)
        self.app = P5_MODELS.APPPointModel()
        self.context_proj = nn.Linear(128, HIDDEN_CONTEXT_DIM)
        self.gate = nn.Sequential(
            nn.Linear(128 + SEQUENCE_CONTEXT_DIM, 64),
            nn.GELU(),
            nn.Linear(64, self.n_fixed_experts + 1),
        )

    def encode_features(self, token: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.app.proj(self.app.norm(token)))

    def forward(
        self,
        token: torch.Tensor,
        fixed_expert_logits: torch.Tensor,
        sequence_stats: torch.Tensor,
        sequence_hidden_mean: torch.Tensor,
        *,
        return_gate: bool = False,
    ):
        if token.ndim != 3 or token.shape[1:] != (N_COLS, D_TOKEN):
            raise ValueError(f"expected token [B,15,896], got {tuple(token.shape)}")
        if fixed_expert_logits.shape != (
            len(token), N_COLS, self.n_fixed_experts
        ):
            raise ValueError("fixed expert logits do not align to the P2 model")
        if sequence_stats.shape != (len(token), CONTEXT_STATS_DIM):
            raise ValueError("sequence_stats must have shape [B,6]")
        if sequence_hidden_mean.shape != (len(token), 128):
            raise ValueError("sequence_hidden_mean must have shape [B,128]")

        hidden = self.encode_features(token)
        app_point_logits = self.app(token)
        app_column_logits = app_point_logits.reshape(
            len(token), N_COLS, COL_POINTS
        ).mean(dim=-1)
        ctx32 = self.context_proj(sequence_hidden_mean)
        context38 = torch.cat((sequence_stats, ctx32), dim=-1)
        context38 = context38[:, None, :].expand(-1, N_COLS, -1)
        gate_weights = torch.softmax(
            self.gate(torch.cat((hidden, context38), dim=-1)), dim=-1
        )
        all_experts = torch.cat(
            (fixed_expert_logits, app_column_logits.unsqueeze(-1)), dim=-1
        )
        column_logits = torch.sum(gate_weights * all_experts, dim=-1)
        if return_gate:
            return column_logits, gate_weights, all_experts
        return column_logits


class GateOnlyModel(nn.Module):
    """Contextual gate-only control; the learned APP expert is omitted."""

    def __init__(self, n_fixed_experts: int):
        super().__init__()
        if n_fixed_experts != 2:
            raise ValueError("S7-P2-A1 requires exactly two fixed expert slots")
        self.n_fixed_experts = int(n_fixed_experts)
        self.norm = nn.LayerNorm(D_TOKEN)
        self.proj = nn.Linear(D_TOKEN, 128)
        self.context_proj = nn.Linear(128, HIDDEN_CONTEXT_DIM)
        self.gate = nn.Sequential(
            nn.Linear(128 + SEQUENCE_CONTEXT_DIM, 64),
            nn.GELU(),
            nn.Linear(64, self.n_fixed_experts),
        )

    def encode_features(self, token: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.proj(self.norm(token)))

    def forward(
        self,
        token: torch.Tensor,
        fixed_expert_logits: torch.Tensor,
        sequence_stats: torch.Tensor,
        sequence_hidden_mean: torch.Tensor,
        *,
        return_gate: bool = False,
    ):
        hidden = self.encode_features(token)
        ctx32 = self.context_proj(sequence_hidden_mean)
        context38 = torch.cat((sequence_stats, ctx32), dim=-1)
        context38 = context38[:, None, :].expand(-1, N_COLS, -1)
        gate_weights = torch.softmax(
            self.gate(torch.cat((hidden, context38), dim=-1)), dim=-1
        )
        if fixed_expert_logits.shape != (
            len(token), N_COLS, self.n_fixed_experts
        ):
            raise ValueError("fixed expert logits do not align to the gate")
        column_logits = torch.sum(gate_weights * fixed_expert_logits, dim=-1)
        if return_gate:
            return column_logits, gate_weights, fixed_expert_logits
        return column_logits


class APPOnlyModel(P5_MODELS.APPPointModel):
    """The registered P5 APPPointModel, exposed under the Phase 2 arm name."""


@dataclass(frozen=True)
class TrainingRecipe:
    """Frozen P5 A1-2 training recipe; tests may inject a smaller fixture."""

    epochs: int = 10
    batch_size: int = 256
    windows_per_group_per_epoch: int = 256
    learning_rate: float = 1e-3
    weight_decay: float = 1e-2
    pos_weight_cap: float = 50.0
    gradient_clip_norm: float = 1.0

    def receipt(self) -> dict:
        return {
            **asdict(self),
            "optimizer": "AdamW",
            "sampling": "256 windows per source group per epoch; equal group loss mass",
            "target": "mean of labels over each 16-point column",
            "checkpoint_selection": "last epoch",
        }


DEFAULT_RECIPE = TrainingRecipe()


def make_model(mode: str, n_fixed_experts: int) -> nn.Module:
    if mode == "P2":
        return P2EGRModel(n_fixed_experts)
    if mode == "APP":
        return APPOnlyModel()
    if mode == "gate-only":
        return GateOnlyModel(n_fixed_experts)
    raise ValueError(f"unknown Phase 2 model mode {mode!r}")


def _set_seed(seed: int, device: torch.device) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed) % (2**32))
    torch.manual_seed(int(seed))
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False


def window_targets(
    labels: np.ndarray, starts: np.ndarray,
) -> np.ndarray:
    y = np.asarray(labels, dtype=np.float32).reshape(-1)
    starts = np.asarray(starts, dtype=np.int64)
    targets = np.empty((len(starts), N_COLS), dtype=np.float32)
    for index, start in enumerate(starts):
        window = y[int(start):int(start) + N_COLS * COL_POINTS]
        if window.shape != (N_COLS * COL_POINTS,):
            raise ValueError("label array does not cover a complete 240-point window")
        targets[index] = window.reshape(N_COLS, COL_POINTS).mean(axis=1)
    if not np.isfinite(targets).all():
        raise FloatingPointError("non-finite S7-P2 column targets")
    return targets


def _positive_weight(
    train_ids: Sequence[str],
    group_by_id: Mapping[str, str],
    targets_by_id: Mapping[str, np.ndarray],
    cap: float,
) -> float:
    values_by_group: dict[str, list[float]] = {}
    for sid in map(str, train_ids):
        values = np.asarray(targets_by_id[sid], dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != N_COLS:
            raise ValueError(f"{sid}: invalid target shape {values.shape}")
        values_by_group.setdefault(str(group_by_id[sid]), []).append(float(values.mean()))
    if not values_by_group:
        raise ValueError("positive weight requires at least one training group")
    prevalence = float(np.mean([
        np.mean(values_by_group[group]) for group in sorted(values_by_group)
    ]))
    if not np.isfinite(prevalence) or prevalence < 0.0 or prevalence > 1.0:
        raise FloatingPointError(f"invalid group-macro positive rate {prevalence}")
    return min(float(cap), (1.0 - prevalence) / prevalence) if prevalence > 0 else float(cap)


def _sample_group_epoch(
    refs: Mapping[str, Sequence[tuple[str, int]]],
    rng: np.random.Generator,
    windows_per_group: int,
) -> tuple[list[tuple[str, int]], np.ndarray]:
    groups = sorted(refs)
    if not groups or any(not refs[group] for group in groups):
        raise ValueError("every training source group must have at least one window")
    samples: list[tuple[str, int]] = []
    weights: list[float] = []
    for group in groups:
        pool = refs[group]
        indices = rng.choice(
            len(pool), size=int(windows_per_group), replace=len(pool) < windows_per_group
        )
        samples.extend(pool[int(i)] for i in indices)
        weights.extend([1.0 / (len(groups) * windows_per_group)] * windows_per_group)
    order = rng.permutation(len(samples))
    return (
        [samples[int(i)] for i in order],
        np.asarray(weights, dtype=np.float32)[order],
    )


def _batch_arrays(
    refs: Sequence[tuple[str, int]],
    inputs_by_id: Mapping[str, object],
    targets_by_id: Mapping[str, np.ndarray],
    transformed_context_by_id: Mapping[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    tokens, experts, targets, contexts = [], [], [], []
    for sid, window_index in refs:
        item = inputs_by_id[str(sid)]
        tokens.append(np.asarray(item.tokens[int(window_index)], dtype=np.float32))
        experts.append(np.asarray(item.expert_logits[int(window_index)], dtype=np.float32))
        targets.append(np.asarray(targets_by_id[str(sid)][int(window_index)], dtype=np.float32))
        contexts.append(transformed_context_by_id[str(sid)])
    return (
        np.stack(tokens).astype(np.float32, copy=False),
        np.stack(experts).astype(np.float32, copy=False),
        np.stack(targets).astype(np.float32, copy=False),
        np.stack(contexts).astype(np.float32, copy=False),
    )


def _model_hidden_mean(
    model: nn.Module,
    token_rows: np.ndarray,
    device: torch.device,
    *,
    batch_size: int = 128,
) -> np.ndarray:
    total = torch.zeros(128, dtype=torch.float64, device=device)
    count = 0
    with torch.no_grad():
        for start in range(0, len(token_rows), batch_size):
            values = np.asarray(token_rows[start:start + batch_size], dtype=np.float32)
            tensor = torch.from_numpy(np.ascontiguousarray(values)).to(device)
            if hasattr(model, "encode_features"):
                hidden = model.encode_features(tensor)
            else:  # APP-only has the exact P5 norm/projection under the same names.
                hidden = torch.relu(model.proj(model.norm(tensor)))
            total += hidden.double().sum(dim=(0, 1))
            count += int(hidden.shape[0] * hidden.shape[1])
    if count < 1:
        raise ValueError("cannot compute hidden context for an empty sequence")
    return (total / count).float().cpu().numpy()


def _predict_one(
    model: nn.Module,
    mode: str,
    inputs,
    transformed_context: np.ndarray,
    device: torch.device,
    *,
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray | None]:
    model.eval()
    n_windows = len(inputs.tokens)
    window_probabilities = np.empty(
        (n_windows, N_COLS * COL_POINTS), dtype=np.float32
    )
    gate_sums = None
    with torch.no_grad():
        for start in range(0, n_windows, batch_size):
            stop = min(n_windows, start + batch_size)
            tokens = torch.from_numpy(np.asarray(
                inputs.tokens[start:stop], dtype=np.float32
            )).to(device)
            if mode == "APP":
                point_logits = model(tokens)
                gate = None
            else:
                fixed = torch.from_numpy(np.asarray(
                    inputs.expert_logits[start:stop], dtype=np.float32
                )).to(device)
                context = torch.from_numpy(np.repeat(
                    transformed_context[None, :], stop - start, axis=0
                ).astype(np.float32)).to(device)
                hidden_mean = torch.from_numpy(np.repeat(
                    inputs.hidden_mean[None, :], stop - start, axis=0
                ).astype(np.float32)).to(device)
                if mode == "P2":
                    columns, gate, _details = model(
                        tokens, fixed, context, hidden_mean, return_gate=True
                    )
                    point_logits = columns.repeat_interleave(COL_POINTS, dim=1)
                elif mode == "gate-only":
                    columns, gate, _details = model(
                        tokens, fixed, context, hidden_mean, return_gate=True
                    )
                    point_logits = columns.repeat_interleave(COL_POINTS, dim=1)
                else:
                    raise ValueError(f"unknown model mode {mode!r}")
            window_probabilities[start:stop] = torch.sigmoid(
                point_logits
            ).float().cpu().numpy()
            if gate is not None:
                gate_np = gate.float().cpu().numpy()
                if gate_sums is None:
                    gate_sums = np.zeros(
                        (n_windows, N_COLS, gate_np.shape[-1]), dtype=np.float64
                    )
                gate_sums[start:stop] = gate_np
    point_probabilities = stitch_window_probabilities(
        window_probabilities, np.asarray(inputs.starts), int(inputs.length)
    )
    if gate_sums is None:
        return point_probabilities, None
    return point_probabilities, gate_sums.mean(axis=(0, 1)).astype(np.float32)


def stitch_window_probabilities(
    window_probabilities: np.ndarray,
    starts: np.ndarray,
    length: int,
) -> np.ndarray:
    """S4_BENCH point alignment for window-level sigmoid predictions.

    First average overlapping point probabilities, then use the same linear
    interpolation and slope extrapolation as ``s4_vit4ts.align_upstream``.
    This keeps the point-vector geometry identical to the S7/S4 readout.
    """
    values = np.asarray(window_probabilities, dtype=np.float32)
    starts = np.asarray(starts, dtype=np.int64)
    length = int(length)
    if values.shape != (len(starts), N_COLS * COL_POINTS):
        raise ValueError("window predictions and starts have incompatible shapes")
    expected_starts = np.arange(
        0, max(0, length - N_COLS * COL_POINTS + 1), 60, dtype=np.int64
    )
    if not np.array_equal(starts, expected_starts):
        raise ValueError("window starts do not match the registered 240/60 geometry")
    total = np.zeros(length, dtype=np.float64)
    count = np.zeros(length, dtype=np.int32)
    for start, row in zip(starts, values):
        lo = int(start)
        hi = min(length, lo + N_COLS * COL_POINTS)
        if lo < 0 or hi <= lo:
            raise ValueError("invalid window start in point stitching")
        total[lo:hi] += row[:hi - lo]
        count[lo:hi] += 1
    covered = count > 0
    if not covered.any():
        raise ValueError("no model window covers any sequence point")
    first, last = np.flatnonzero(covered)[[0, -1]]
    if first != 0 or not np.all(covered[:last + 1]):
        raise ValueError("model windows leave an interior point uncovered")
    stitched = total[:last + 1] / count[:last + 1]
    # Match S4_BENCH's align_upstream tail contract.
    covered_length = N_COLS * COL_POINTS + (len(starts) - 1) * 60
    if covered_length != len(stitched):
        raise ValueError("window starts are not the registered 240/60 geometry")
    if covered_length < length:
        slope = float(stitched[-1] - stitched[-2]) if covered_length > 1 else 0.0
        tail = stitched[-1] + slope * np.arange(
            1, length - covered_length + 1, dtype=np.float64
        )
        stitched = np.concatenate((stitched, tail))
    if len(stitched) != length or not np.isfinite(stitched).all():
        raise FloatingPointError("stitched P2 point probabilities are malformed")
    return stitched.astype(np.float32)


def _train_predict_seed_once(
    *,
    mode: str,
    seed: int,
    train_records: Sequence[Mapping],
    test_records: Sequence[Mapping],
    train_labels: Mapping[str, np.ndarray],
    inputs_by_id: Mapping[str, object],
    transformed_context_by_id: Mapping[str, np.ndarray],
    recipe: TrainingRecipe = DEFAULT_RECIPE,
    device: str | torch.device = "cpu",
    checkpoint_path: Path | None = None,
    resource_check=None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict]:
    """Fit one P5-style model and return held-out probabilities and gate means."""
    device = torch.device(device)
    train_ids = [str(row["id"]) for row in train_records]
    test_ids = [str(row["id"]) for row in test_records]
    if not train_ids:
        raise ValueError("model requires at least one training sequence")
    if set(train_ids) & set(test_ids):
        raise ValueError("outer train/test partitions overlap")
    if set(train_ids) - set(train_labels):
        raise ValueError("training labels do not cover the training partition")
    _set_seed(seed, device)

    targets_by_id = {
        sid: window_targets(
            np.asarray(train_labels[sid], dtype=np.uint8),
            np.asarray(inputs_by_id[sid].starts, dtype=np.int64),
        )
        for sid in train_ids
    }
    group_by_id = {str(row["id"]): str(row["group_id"]) for row in train_records}
    positive_weight = _positive_weight(
        train_ids, group_by_id, targets_by_id, recipe.pos_weight_cap
    )
    refs: dict[str, list[tuple[str, int]]] = {}
    for sid in train_ids:
        refs.setdefault(group_by_id[sid], []).extend(
            (sid, index) for index in range(len(inputs_by_id[sid].tokens))
        )
    if any(not values for values in refs.values()):
        raise ValueError("empty source-group training window pool")
    n_fixed = int(inputs_by_id[train_ids[0]].expert_logits.shape[-1])
    if any(
        int(inputs_by_id[sid].expert_logits.shape[-1]) != n_fixed
        for sid in (*train_ids, *test_ids)
    ):
        raise ValueError("fixed expert count differs within the fold")
    model = make_model(mode, n_fixed).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=recipe.learning_rate,
        weight_decay=recipe.weight_decay,
    )
    rng = np.random.default_rng(int(seed))
    epoch_losses: list[float] = []
    steps_per_epoch = len(refs)

    for _epoch in range(recipe.epochs):
        if resource_check is not None:
            resource_check()
        # P5 refreshes this label-free sequence context once per epoch.
        model.eval()
        for sid in train_ids:
            inputs_by_id[sid].hidden_mean = _model_hidden_mean(
                model, inputs_by_id[sid].tokens, device
            )
        samples, sample_weights = _sample_group_epoch(
            refs, rng, recipe.windows_per_group_per_epoch
        )
        weighted_loss = 0.0
        model.train()
        for batch_start in range(0, len(samples), recipe.batch_size):
            batch_refs = samples[batch_start:batch_start + recipe.batch_size]
            batch_weights = sample_weights[
                batch_start:batch_start + recipe.batch_size
            ]
            token_np, expert_np, target_np, context_np = _batch_arrays(
                batch_refs, inputs_by_id, targets_by_id,
                transformed_context_by_id,
            )
            token = torch.from_numpy(token_np).to(device)
            target = torch.from_numpy(target_np).to(device)
            if mode == "APP":
                point_logits = model(token)
                columns = point_logits.reshape(
                    len(token), N_COLS, COL_POINTS
                ).mean(dim=-1)
            else:
                experts = torch.from_numpy(expert_np).to(device)
                context = torch.from_numpy(context_np).to(device)
                sequence_means = torch.from_numpy(np.stack([
                    inputs_by_id[sid].hidden_mean for sid, _ in batch_refs
                ]).astype(np.float32)).to(device)
                columns = model(
                    token, experts, context, sequence_means
                )
            row_loss = F.binary_cross_entropy_with_logits(
                columns,
                target,
                pos_weight=torch.tensor(
                    positive_weight, dtype=torch.float32, device=device
                ),
                reduction="none",
            ).mean(dim=1)
            weights = torch.as_tensor(
                batch_weights, dtype=torch.float32, device=device
            )
            loss = torch.sum(row_loss * weights) * float(steps_per_epoch)
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"nonfinite loss: mode={mode}, seed={seed}, epoch={_epoch + 1}"
                )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), recipe.gradient_clip_norm
            )
            if not torch.isfinite(torch.as_tensor(grad_norm)):
                raise FloatingPointError(
                    f"nonfinite gradient norm: mode={mode}, seed={seed}, "
                    f"epoch={_epoch + 1}"
                )
            optimizer.step()
            weighted_loss += float(torch.sum(row_loss.detach() * weights).item())
        if not np.isfinite(weighted_loss):
            raise FloatingPointError(
                f"nonfinite epoch loss: mode={mode}, seed={seed}, epoch={_epoch + 1}"
            )
        epoch_losses.append(weighted_loss)

    # Retain the final epoch, matching P5 (no best-checkpoint selection).
    model.eval()
    for sid in test_ids:
        inputs_by_id[sid].hidden_mean = _model_hidden_mean(
            model, inputs_by_id[sid].tokens, device
        )
    probabilities: dict[str, np.ndarray] = {}
    gate_means: dict[str, np.ndarray] = {}
    for sid in test_ids:
        score, gates = _predict_one(
            model,
            mode,
            inputs_by_id[sid],
            transformed_context_by_id[sid],
            device,
        )
        probabilities[sid] = score
        if gates is not None:
            gate_means[sid] = gates

    training = {
        "status": "PASS_TRAINED",
        "mode": mode,
        "seed": int(seed),
        "train_ids": train_ids,
        "test_ids": test_ids,
        "train_groups": len(refs),
        "epochs": int(recipe.epochs),
        "steps_per_epoch": int(steps_per_epoch),
        "steps": int(steps_per_epoch * recipe.epochs),
        "positive_weight": float(positive_weight),
        "epoch_weighted_losses": epoch_losses,
        "device": str(device),
        "recipe": recipe.receipt(),
        "last_epoch_used": True,
        "train_ids_sha256": id_list_sha256(train_ids),
        "test_ids_sha256": id_list_sha256(test_ids),
    }
    if checkpoint_path is not None:
        checkpoint_path = Path(checkpoint_path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        staged = checkpoint_path.with_name(checkpoint_path.name + ".tmp")
        torch.save(
            {
                "state_dict": model.cpu().state_dict(),
                "training": training,
                "mode": mode,
                "seed": int(seed),
                "fixed_expert_count": n_fixed,
            },
            staged,
        )
        staged.replace(checkpoint_path)
        training["checkpoint"] = str(checkpoint_path)
    return probabilities, gate_means, training


def train_predict_seed(
    *,
    mode: str,
    seed: int,
    train_records: Sequence[Mapping],
    test_records: Sequence[Mapping],
    train_labels: Mapping[str, np.ndarray],
    inputs_by_id: Mapping[str, object],
    transformed_context_by_id: Mapping[str, np.ndarray],
    recipe: TrainingRecipe = DEFAULT_RECIPE,
    device: str | torch.device = "cpu",
    checkpoint_path: Path | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict]:
    """Fit one seed, retrying exactly once after a numerical failure."""
    last_error = None
    for attempt in range(2):
        try:
            probabilities, gates, receipt = _train_predict_seed_once(
                mode=mode,
                seed=seed,
                train_records=train_records,
                test_records=test_records,
                train_labels=train_labels,
                inputs_by_id=inputs_by_id,
                transformed_context_by_id=transformed_context_by_id,
                recipe=recipe,
                device=device,
                checkpoint_path=checkpoint_path,
            )
            receipt["numerical_retry_count"] = attempt
            return probabilities, gates, receipt
        except FloatingPointError as exc:
            last_error = exc
            if attempt == 1:
                break
    raise FloatingPointError(
        f"seed {seed} failed after one deterministic retry"
    ) from last_error


def id_list_sha256(ids: Sequence[str]) -> str:
    import hashlib

    return hashlib.sha256(
        "\n".join(sorted(map(str, ids))).encode("utf-8")
    ).hexdigest()


def mean_seed_probabilities(
    scores_by_seed: Mapping[int, Mapping[str, np.ndarray]],
) -> dict[str, np.ndarray]:
    seeds = sorted(scores_by_seed)
    if not seeds:
        raise ValueError("cannot average an empty seed ensemble")
    ids = set(map(str, scores_by_seed[seeds[0]]))
    if any(set(map(str, scores_by_seed[s])) != ids for s in seeds):
        raise ValueError("seed score sets differ")
    out = {}
    for sid in sorted(ids):
        values = [np.asarray(scores_by_seed[s][sid], dtype=np.float32) for s in seeds]
        if any(value.shape != values[0].shape for value in values):
            raise ValueError(f"{sid}: seed probability lengths differ")
        mean = np.mean(np.stack(values).astype(np.float64), axis=0).astype(np.float32)
        if not np.isfinite(mean).all():
            raise FloatingPointError(f"{sid}: non-finite seed-averaged probabilities")
        out[sid] = mean
    return out


__all__ = [
    "APPOnlyModel",
    "SEQUENCE_CONTEXT_DIM",
    "DEFAULT_RECIPE",
    "GateOnlyModel",
    "P2EGRModel",
    "SEEDS",
    "TrainingRecipe",
    "id_list_sha256",
    "make_model",
    "mean_seed_probabilities",
    "stitch_window_probabilities",
    "train_predict_seed",
    "window_targets",
]
