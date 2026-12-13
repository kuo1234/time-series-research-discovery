#!/usr/bin/env python3
"""S7-P3 readout models and the registered pairwise ranking loss.

P2 remains the source of truth for sampling, targets, context calculation,
stitching, recipes, and seed handling.  This module adds only the P3-PATH
model and the P3-RANK loss/training adapter.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
from pathlib import Path
import sys
import time
from typing import Callable, Mapping, Sequence

import numpy as np

P2_DIR = Path(__file__).resolve().parent.parent / "S7_P2"
if str(P2_DIR) not in sys.path:
    sys.path.insert(0, str(P2_DIR))

try:
    import torch
    import torch.nn.functional as F
    from torch import nn
    import p2_model as p2
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None
    F = None
    nn = None
    p2 = None


N_COLS = 15 if p2 is None else p2.N_COLS
COL_POINTS = 16 if p2 is None else p2.COL_POINTS
D_TOKEN = 896 if p2 is None else p2.D_TOKEN
RANK_LAMBDA = 0.25
RANK_MARGIN = 1.0
ARMS = ("P3-RANK", "P3-PATH")


if torch is not None:
    class P3PathModel(nn.Module):
        """P2 APP with local/contextual outputs and a four-way gate."""

        def __init__(self, n_fixed_experts: int):
            super().__init__()
            if n_fixed_experts != 2:
                raise ValueError("S7-P3 requires the fixed [P1, B0] expert slots")
            self.n_fixed_experts = int(n_fixed_experts)
            self.app = p2.P5_MODELS.APPPointModel()
            self.context_proj = nn.Linear(128, p2.HIDDEN_CONTEXT_DIM)
            self.gate = nn.Sequential(
                nn.Linear(128 + p2.SEQUENCE_CONTEXT_DIM, 64),
                nn.GELU(),
                nn.Linear(64, self.n_fixed_experts + 2),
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
            if fixed_expert_logits.shape != (len(token), N_COLS, 2):
                raise ValueError("P3-PATH requires fixed expert order [P1, B0]")
            if sequence_stats.shape != (len(token), p2.CONTEXT_STATS_DIM):
                raise ValueError("sequence_stats must have shape [B,6]")
            if sequence_hidden_mean.shape != (len(token), 128):
                raise ValueError("sequence_hidden_mean must have shape [B,128]")
            for name, value in (
                ("token", token),
                ("fixed expert logits", fixed_expert_logits),
                ("sequence stats", sequence_stats),
                ("sequence hidden mean", sequence_hidden_mean),
            ):
                if not bool(torch.isfinite(value).all()):
                    raise FloatingPointError(
                        f"P3-PATH {name} contain non-finite values"
                    )

            hidden = self.encode_features(token)
            local = self.app.head(hidden).squeeze(-1)
            contextual_points = self.app(token)
            contextual = contextual_points.reshape(
                len(token), N_COLS, COL_POINTS
            ).mean(dim=-1)
            context = torch.cat(
                (sequence_stats, self.context_proj(sequence_hidden_mean)), dim=-1
            )
            context = context[:, None, :].expand(-1, N_COLS, -1)
            weights = torch.softmax(
                self.gate(torch.cat((hidden, context), dim=-1)), dim=-1
            )
            experts = torch.cat(
                (
                    fixed_expert_logits,
                    local.unsqueeze(-1),
                    contextual.unsqueeze(-1),
                ),
                dim=-1,
            )
            logits = torch.sum(weights * experts, dim=-1)
            if not bool(torch.isfinite(logits).all()) or not bool(
                torch.isfinite(weights).all()
            ):
                raise FloatingPointError(
                    "P3-PATH produced non-finite logits or weights"
                )
            if return_gate:
                return logits, weights, experts
            return logits
else:
    class P3PathModel:
        """Torch-free placeholder so NumPy-only P3 preflights remain usable."""

        def __init__(self, *_args, **_kwargs):
            raise RuntimeError("PyTorch is required to instantiate P3-PATH")


@dataclass(frozen=True)
class RankPair:
    """One event/hard-normal pair attached to a sampled-window occurrence."""

    sample_position: int
    series_id: str
    group_id: str
    window_index: int
    window_start: int
    event_start: int
    event_column: int
    hard_normal_column: int
    weight: float


def _binary_labels(labels: np.ndarray, series_id: str) -> np.ndarray:
    values = np.asarray(labels).reshape(-1)
    if (
        values.size == 0
        or not np.isfinite(values).all()
        or not np.isin(values, (0, 1)).all()
    ):
        raise ValueError(f"{series_id}: labels must be a nonempty finite binary vector")
    return values.astype(np.uint8, copy=False)


def _events(labels: np.ndarray) -> list[tuple[int, int]]:
    padded = np.pad(np.asarray(labels, dtype=np.int8), (1, 1))
    edges = np.diff(padded)
    starts = np.flatnonzero(edges == 1)
    stops = np.flatnonzero(edges == -1)
    return [(int(start), int(stop)) for start, stop in zip(starts, stops)]


def _pair_key(seed: int, epoch: int, sid: str, event_start: int, window_start: int):
    raw = f"{int(seed)}|{int(epoch)}|{sid}|{int(event_start)}|{int(window_start)}"
    return hashlib.sha256(raw.encode("utf-8")).digest()


def build_epoch_rank_pairs(
    *,
    samples: Sequence[tuple[str, int]],
    train_labels: Mapping[str, np.ndarray],
    inputs_by_id: Mapping[str, object],
    targets_by_id: Mapping[str, np.ndarray],
    group_by_id: Mapping[str, str],
    seed: int,
    epoch: int,
) -> tuple[list[RankPair], dict]:
    """Build at most one equal-weight pair per train event from sampled views."""
    first_sample_position: dict[tuple[str, int], int] = {}
    for position, (sid, window_index) in enumerate(samples):
        first_sample_position.setdefault((str(sid), int(window_index)), position)
    if not first_sample_position:
        raise ValueError("P3-RANK cannot construct pairs from an empty sample")

    candidates_by_event: dict[
        tuple[str, int], list[tuple[bytes, str, int, int, int, int]]
    ] = defaultdict(list)
    for sid in sorted(set(first_sample_position_key[0]
                          for first_sample_position_key in first_sample_position)):
        labels = _binary_labels(train_labels[sid], sid)
        item = inputs_by_id[sid]
        starts = np.asarray(item.starts, dtype=np.int64)
        targets = np.asarray(targets_by_id[sid], dtype=np.float64)
        fixed = np.asarray(item.expert_logits, dtype=np.float64)
        if (
            starts.ndim != 1
            or targets.shape != (len(starts), N_COLS)
            or fixed.shape != (len(starts), N_COLS, 2)
            or not np.isfinite(targets).all()
            or not np.isfinite(fixed).all()
        ):
            raise ValueError(f"{sid}: malformed P3-RANK targets or fixed experts")
        if sid not in group_by_id:
            raise ValueError(f"{sid}: missing source group for P3-RANK")
        events = _events(labels)
        sampled_windows = sorted(
            window_index
            for sampled_sid, window_index in first_sample_position
            if sampled_sid == sid
        )
        for window_index in sampled_windows:
            if window_index < 0 or window_index >= len(starts):
                raise ValueError(f"{sid}: sampled window index is out of range")
            window_start = int(starts[window_index])
            window_stop = window_start + N_COLS * COL_POINTS
            hard_candidates = np.flatnonzero(targets[window_index] == 0.0)
            if hard_candidates.size == 0:
                continue
            fixed_score = np.max(fixed[window_index], axis=-1)
            if not np.isfinite(fixed_score).all():
                raise FloatingPointError(f"{sid}: non-finite P3-RANK hard-normal scores")
            hard_column = int(
                hard_candidates[
                    np.argmax(fixed_score[hard_candidates])
                ]
            )
            for event_start, event_stop in events:
                if event_start >= window_stop or event_stop <= window_start:
                    continue
                overlap = np.zeros(N_COLS, dtype=np.int64)
                for column in range(N_COLS):
                    column_start = window_start + column * COL_POINTS
                    column_stop = column_start + COL_POINTS
                    overlap[column] = max(
                        0,
                        min(column_stop, event_stop, window_stop)
                        - max(column_start, event_start, window_start),
                    )
                positive_columns = np.flatnonzero(
                    (overlap > 0) & (targets[window_index] > 0.0)
                )
                if positive_columns.size == 0:
                    continue
                event_column = int(
                    positive_columns[
                        np.argmax(overlap[positive_columns])
                    ]
                )
                candidates_by_event[(sid, event_start)].append(
                    (
                        _pair_key(
                            seed, epoch, sid, event_start, window_start
                        ),
                        str(group_by_id[sid]),
                        int(window_index),
                        window_start,
                        event_column,
                        hard_column,
                    )
                )

    chosen = []
    for (sid, event_start), candidates in sorted(candidates_by_event.items()):
        eligible = [
            row for row in candidates
            if (sid, row[2]) in first_sample_position
        ]
        if not eligible:
            continue
        _, group_id, window_index, window_start, event_column, hard_column = min(
            eligible, key=lambda row: row[0]
        )
        chosen.append(
            (
                first_sample_position[(sid, window_index)],
                sid,
                group_id,
                window_index,
                window_start,
                event_start,
                event_column,
                hard_column,
            )
        )

    event_counts_by_group: dict[str, int] = defaultdict(int)
    for row in chosen:
        event_counts_by_group[row[2]] += 1
    pair_groups = len(event_counts_by_group)
    if pair_groups == 0:
        return [], {
            "effective_pairs": 0,
            "G_pair": 0,
            "pair_groups": 0,
            "events_by_group": {},
            "pair_weight_sum": 0.0,
        }

    pairs = [
        RankPair(
            sample_position=row[0],
            series_id=row[1],
            group_id=row[2],
            window_index=row[3],
            window_start=row[4],
            event_start=row[5],
            event_column=row[6],
            hard_normal_column=row[7],
            weight=1.0 / (pair_groups * event_counts_by_group[row[2]]),
        )
        for row in chosen
    ]
    return pairs, {
        "effective_pairs": len(pairs),
        "G_pair": pair_groups,
        "pair_groups": pair_groups,
        "events_by_group": dict(sorted(event_counts_by_group.items())),
        "pair_weight_sum": float(sum(pair.weight for pair in pairs)),
    }


def _path_predict_one(
    model: nn.Module,
    inputs,
    transformed_context: np.ndarray,
    device: torch.device,
    *,
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    n_windows = len(inputs.tokens)
    window_probabilities = np.empty(
        (n_windows, N_COLS * COL_POINTS), dtype=np.float32
    )
    gate_sums = np.zeros((N_COLS, 4), dtype=np.float64)
    entropy_sum = 0.0
    with torch.no_grad():
        for start in range(0, n_windows, batch_size):
            stop = min(n_windows, start + batch_size)
            tokens = torch.from_numpy(
                np.asarray(inputs.tokens[start:stop], dtype=np.float32)
            ).to(device)
            fixed = torch.from_numpy(
                np.asarray(inputs.expert_logits[start:stop], dtype=np.float32)
            ).to(device)
            context = torch.from_numpy(
                np.repeat(
                    transformed_context[None, :], stop - start, axis=0
                ).astype(np.float32)
            ).to(device)
            hidden_mean = torch.from_numpy(
                np.repeat(
                    np.asarray(inputs.hidden_mean, dtype=np.float32)[None, :],
                    stop - start,
                    axis=0,
                )
            ).to(device)
            columns, gate, _ = model(
                tokens, fixed, context, hidden_mean, return_gate=True
            )
            if not bool(torch.isfinite(columns).all()):
                raise FloatingPointError("P3-PATH prediction logits are non-finite")
            window_probabilities[start:stop] = torch.sigmoid(
                columns.repeat_interleave(COL_POINTS, dim=1)
            ).float().cpu().numpy()
            gate_sums += gate.double().sum(dim=0).cpu().numpy()
            entropy_sum += float(
                (
                    -torch.sum(
                        gate.double()
                        * torch.log(torch.clamp(gate.double(), min=1e-300)),
                        dim=-1,
                    )
                ).sum().item()
            )
    probabilities = p2.stitch_window_probabilities(
        window_probabilities, np.asarray(inputs.starts), int(inputs.length)
    )
    path_weight_mean = gate_sums.sum(axis=0) / (n_windows * N_COLS)
    mean_entropy = entropy_sum / (n_windows * N_COLS)
    gate_summary = np.concatenate(
        (path_weight_mean, np.asarray([mean_entropy], dtype=np.float64))
    ).astype(np.float32)
    if not np.isfinite(gate_summary).all() or not np.isclose(
        float(path_weight_mean.sum()), 1.0, atol=1e-6
    ):
        raise FloatingPointError("P3-PATH gate summary is malformed")
    return probabilities, gate_summary


def count_trainable_parameters(module: nn.Module) -> int:
    return sum(parameter.numel() for parameter in module.parameters()
               if parameter.requires_grad)


def parameter_count_receipt() -> dict:
    _require_torch()
    p2_count = count_trainable_parameters(p2.P2EGRModel(2))
    rank_count = count_trainable_parameters(p2.P2EGRModel(2))
    path_count = count_trainable_parameters(P3PathModel(2))
    if p2_count <= 0:
        raise ValueError("P2 parameter counter returned an empty model")
    low, high = p2_count * 0.9, p2_count * 1.1
    for arm, count in (("P3-RANK", rank_count), ("P3-PATH", path_count)):
        if not low <= count <= high:
            raise ValueError(f"{arm} parameter count {count} is outside P2 ±10%")
    return {
        "schema": "s7-p3-parameter-count-v1",
        "counter": "sum(parameter.numel() for requires_grad parameters)",
        "P2": p2_count,
        "P3-RANK": rank_count,
        "P3-PATH": path_count,
        "P3-RANK_delta": rank_count - p2_count,
        "P3-PATH_delta": path_count - p2_count,
        "P2_tolerance": [int(np.ceil(low)), int(np.floor(high))],
        "within_ten_percent": True,
    }


def _make_arm_model(arm: str, n_fixed: int) -> nn.Module:
    _require_torch()
    if arm == "P3-RANK":
        return p2.P2EGRModel(n_fixed)
    if arm == "P3-PATH":
        return P3PathModel(n_fixed)
    raise ValueError(f"unknown P3 arm {arm!r}")


def _train_predict_seed_once(
    *,
    arm: str,
    seed: int,
    train_records: Sequence[Mapping],
    test_records: Sequence[Mapping],
    train_labels: Mapping[str, np.ndarray],
    inputs_by_id: Mapping[str, object],
    transformed_context_by_id: Mapping[str, np.ndarray],
    recipe=None,
    device: str | torch.device = "cpu",
    checkpoint_path: Path | None = None,
    runtime_check: Callable[[], None] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict]:
    _require_torch()
    if recipe is None:
        recipe = p2.DEFAULT_RECIPE
    if arm not in ARMS:
        raise ValueError(f"unknown P3 arm {arm!r}")
    device = torch.device(device)
    train_ids = [str(row["id"]) for row in train_records]
    test_ids = [str(row["id"]) for row in test_records]
    if not train_ids or set(train_ids) & set(test_ids):
        raise ValueError("P3 training requires disjoint nonempty train/test partitions")
    if set(train_ids) - set(train_labels):
        raise ValueError("P3 training labels do not cover the training partition")
    if set(test_ids) & set(train_labels):
        raise ValueError("held-out labels were passed to a P3 training function")
    if (set(train_ids) | set(test_ids)) - set(inputs_by_id):
        raise ValueError("P3 inputs do not cover train/test IDs")
    if (set(train_ids) | set(test_ids)) - set(transformed_context_by_id):
        raise ValueError("P3 context does not cover train/test IDs")
    p2._set_seed(seed, device)

    checked_labels = {
        sid: _binary_labels(train_labels[sid], sid) for sid in train_ids
    }
    targets_by_id = {
        sid: p2.window_targets(
            checked_labels[sid], np.asarray(inputs_by_id[sid].starts, dtype=np.int64)
        )
        for sid in train_ids
    }
    group_by_id = {
        str(row["id"]): str(row["group_id"]) for row in train_records
    }
    positive_weight = p2._positive_weight(
        train_ids, group_by_id, targets_by_id, recipe.pos_weight_cap
    )
    refs: dict[str, list[tuple[str, int]]] = {}
    for sid in train_ids:
        refs.setdefault(group_by_id[sid], []).extend(
            (sid, index) for index in range(len(inputs_by_id[sid].tokens))
        )
    if not refs or any(not values for values in refs.values()):
        raise ValueError("P3 has an empty source-group training window pool")
    n_fixed = int(inputs_by_id[train_ids[0]].expert_logits.shape[-1])
    if n_fixed != 2 or any(
        int(inputs_by_id[sid].expert_logits.shape[-1]) != n_fixed
        for sid in (*train_ids, *test_ids)
    ):
        raise ValueError("P3 requires two fixed expert slots [P1, B0] in every ID")
    for sid in (*train_ids, *test_ids):
        if not np.isfinite(np.asarray(transformed_context_by_id[sid])).all():
            raise FloatingPointError(f"{sid}: non-finite transformed P3 context")

    model = _make_arm_model(arm, n_fixed).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=recipe.learning_rate,
        weight_decay=recipe.weight_decay,
    )
    rng = np.random.default_rng(int(seed))
    steps_per_epoch = len(refs)
    epoch_losses: list[float] = []
    epoch_pair_losses: list[float] = []
    epoch_pair_stats: list[dict] = []

    for epoch_index in range(recipe.epochs):
        if runtime_check is not None:
            runtime_check()
        model.eval()
        for sid in train_ids:
            if runtime_check is not None:
                runtime_check()
            inputs_by_id[sid].hidden_mean = p2._model_hidden_mean(
                model, inputs_by_id[sid].tokens, device
            )
        samples, sample_weights = p2._sample_group_epoch(
            refs, rng, recipe.windows_per_group_per_epoch
        )
        if arm == "P3-RANK":
            rank_pairs, pair_stats = build_epoch_rank_pairs(
                samples=samples,
                train_labels=checked_labels,
                inputs_by_id=inputs_by_id,
                targets_by_id=targets_by_id,
                group_by_id=group_by_id,
                seed=seed,
                epoch=epoch_index + 1,
            )
        else:
            rank_pairs, pair_stats = [], {
                "effective_pairs": 0,
                "G_pair": 0,
                "pair_groups": 0,
                "events_by_group": {},
                "pair_weight_sum": 0.0,
            }
        epoch_pair_stats.append(pair_stats)
        pairs_by_sample: dict[int, list[RankPair]] = defaultdict(list)
        for pair in rank_pairs:
            pairs_by_sample[pair.sample_position].append(pair)

        weighted_loss = 0.0
        weighted_pair_loss = 0.0
        model.train()
        for batch_start in range(0, len(samples), recipe.batch_size):
            if runtime_check is not None:
                runtime_check()
            batch_stop = min(len(samples), batch_start + recipe.batch_size)
            batch_refs = samples[batch_start:batch_stop]
            batch_weights = sample_weights[batch_start:batch_stop]
            token_np, expert_np, target_np, context_np = p2._batch_arrays(
                batch_refs,
                inputs_by_id,
                targets_by_id,
                transformed_context_by_id,
            )
            token = torch.from_numpy(token_np).to(device)
            experts = torch.from_numpy(expert_np).to(device)
            target = torch.from_numpy(target_np).to(device)
            context = torch.from_numpy(context_np).to(device)
            sequence_means = torch.from_numpy(
                np.stack([
                    np.asarray(inputs_by_id[sid].hidden_mean, dtype=np.float32)
                    for sid, _ in batch_refs
                ])
            ).to(device)
            columns = model(token, experts, context, sequence_means)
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
            if arm == "P3-RANK":
                pair_terms = []
                pair_weights = []
                for sample_position in range(batch_start, batch_stop):
                    row_index = sample_position - batch_start
                    for pair in pairs_by_sample.get(sample_position, ()):
                        pair_terms.append(
                            F.softplus(
                                RANK_MARGIN
                                - (
                                    columns[row_index, pair.event_column]
                                    - columns[row_index, pair.hard_normal_column]
                                )
                            )
                        )
                        pair_weights.append(pair.weight)
                if pair_terms:
                    pair_loss_unscaled = torch.sum(
                        torch.stack(pair_terms)
                        * torch.as_tensor(
                            pair_weights, dtype=torch.float32, device=device
                        )
                    )
                    pair_loss = pair_loss_unscaled * float(steps_per_epoch)
                    loss = loss + RANK_LAMBDA * pair_loss
                    weighted_pair_loss += float(pair_loss_unscaled.detach().item())
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(
                    f"nonfinite P3 loss: arm={arm}, seed={seed}, "
                    f"epoch={epoch_index + 1}"
                )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), recipe.gradient_clip_norm
            )
            if not bool(torch.isfinite(torch.as_tensor(grad_norm))):
                raise FloatingPointError(
                    f"nonfinite P3 gradient norm: arm={arm}, seed={seed}, "
                    f"epoch={epoch_index + 1}"
                )
            optimizer.step()
            weighted_loss += float(
                torch.sum(row_loss.detach() * weights).item()
            )
        if not np.isfinite(weighted_loss):
            raise FloatingPointError(
                f"nonfinite P3 epoch loss: arm={arm}, seed={seed}, "
                f"epoch={epoch_index + 1}"
            )
        epoch_losses.append(weighted_loss)
        epoch_pair_losses.append(weighted_pair_loss)

    model.eval()
    for sid in test_ids:
        if runtime_check is not None:
            runtime_check()
        inputs_by_id[sid].hidden_mean = p2._model_hidden_mean(
            model, inputs_by_id[sid].tokens, device
        )
    probabilities: dict[str, np.ndarray] = {}
    gates: dict[str, np.ndarray] = {}
    for sid in test_ids:
        if runtime_check is not None:
            runtime_check()
        if arm == "P3-PATH":
            score, gate = _path_predict_one(
                model,
                inputs_by_id[sid],
                np.asarray(transformed_context_by_id[sid], dtype=np.float32),
                device,
            )
        else:
            score, gate = p2._predict_one(
                model,
                "P2",
                inputs_by_id[sid],
                np.asarray(transformed_context_by_id[sid], dtype=np.float32),
                device,
            )
        if score.shape != (int(inputs_by_id[sid].length),) or not np.isfinite(
            score
        ).all():
            raise FloatingPointError(f"{sid}: malformed P3 point probabilities")
        probabilities[sid] = score
        if gate is not None:
            gates[sid] = gate

    training = {
        "status": "PASS_TRAINED",
        "arm": arm,
        "seed": int(seed),
        "train_ids": train_ids,
        "test_ids": test_ids,
        "train_groups": len(refs),
        "epochs": int(recipe.epochs),
        "steps_per_epoch": int(steps_per_epoch),
        "steps": int(steps_per_epoch * recipe.epochs),
        "positive_weight": float(positive_weight),
        "epoch_weighted_losses": epoch_losses,
        "epoch_pair_losses": epoch_pair_losses,
        "epoch_total_objectives": [
            loss + RANK_LAMBDA * pair_loss
            for loss, pair_loss in zip(epoch_losses, epoch_pair_losses)
        ],
        "epoch_pair_statistics": epoch_pair_stats,
        "device": str(device),
        "recipe": recipe.receipt(),
        "last_epoch_used": True,
        "train_ids_sha256": p2.id_list_sha256(train_ids),
        "test_ids_sha256": p2.id_list_sha256(test_ids),
        "heldout_labels_passed_to_trainer": False,
        "rank_lambda": RANK_LAMBDA if arm == "P3-RANK" else None,
        "rank_margin": RANK_MARGIN if arm == "P3-RANK" else None,
    }
    if checkpoint_path is not None:
        checkpoint_path = Path(checkpoint_path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        staged = checkpoint_path.with_name(checkpoint_path.name + ".tmp")
        torch.save(
            {
                "state_dict": model.cpu().state_dict(),
                "training": training,
                "arm": arm,
                "seed": int(seed),
                "fixed_expert_count": n_fixed,
            },
            staged,
        )
        staged.replace(checkpoint_path)
        training["checkpoint"] = str(checkpoint_path)
    return probabilities, gates, training


def train_predict_seed(
    *,
    arm: str,
    seed: int,
    train_records: Sequence[Mapping],
    test_records: Sequence[Mapping],
    train_labels: Mapping[str, np.ndarray],
    inputs_by_id: Mapping[str, object],
    transformed_context_by_id: Mapping[str, np.ndarray],
    recipe=None,
    device: str | torch.device = "cpu",
    checkpoint_path: Path | None = None,
    runtime_check: Callable[[], None] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict]:
    """Fit a P3 seed, retrying exactly once after numerical failure."""
    _require_torch()
    if recipe is None:
        recipe = p2.DEFAULT_RECIPE
    last_error = None
    for attempt in range(2):
        try:
            probabilities, gates, receipt = _train_predict_seed_once(
                arm=arm,
                seed=seed,
                train_records=train_records,
                test_records=test_records,
                train_labels=train_labels,
                inputs_by_id=inputs_by_id,
                transformed_context_by_id=transformed_context_by_id,
                recipe=recipe,
                device=device,
                checkpoint_path=checkpoint_path,
                runtime_check=runtime_check,
            )
            receipt["numerical_retry_count"] = attempt
            return probabilities, gates, receipt
        except FloatingPointError as exc:
            last_error = exc
            if attempt == 1:
                break
    raise FloatingPointError(
        f"P3 seed {seed} failed after one deterministic retry"
    ) from last_error


def benchmark_synthetic_batch(
    *,
    batch_size: int = 8,
    warmup_steps: int = 1,
    timed_steps: int = 3,
    device: str = "cpu",
    seed: int = 202712111501,
) -> dict:
    """Compare P2/P3 full synthetic forward-backward steps without labels/data."""
    _require_torch()
    if batch_size < 2 or warmup_steps < 0 or timed_steps < 1:
        raise ValueError("invalid synthetic benchmark batch/step counts")
    target_device = torch.device(device)
    torch.manual_seed(int(seed))
    if target_device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        torch.cuda.manual_seed_all(int(seed))
    rng = np.random.default_rng(int(seed))
    token = torch.from_numpy(
        rng.normal(size=(batch_size, N_COLS, D_TOKEN)).astype(np.float32)
    ).to(target_device)
    fixed = torch.from_numpy(
        rng.normal(size=(batch_size, N_COLS, 2)).astype(np.float32)
    ).to(target_device)
    stats = torch.from_numpy(
        rng.normal(size=(batch_size, p2.CONTEXT_STATS_DIM)).astype(np.float32)
    ).to(target_device)
    hidden = torch.from_numpy(
        rng.normal(size=(batch_size, 128)).astype(np.float32)
    ).to(target_device)
    target = torch.from_numpy(
        rng.integers(0, 2, size=(batch_size, N_COLS)).astype(np.float32)
    ).to(target_device)
    event_columns = torch.arange(batch_size, device=target_device) % N_COLS
    hard_columns = (event_columns + 5) % N_COLS

    def timed_arm(arm: str) -> float:
        model = (
            p2.P2EGRModel(2) if arm in ("P2", "P3-RANK")
            else P3PathModel(2)
        ).to(target_device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)

        def step():
            optimizer.zero_grad(set_to_none=True)
            if arm == "P2":
                logits = model(token, fixed, stats, hidden)
            else:
                logits = model(token, fixed, stats, hidden)
            loss = F.binary_cross_entropy_with_logits(logits, target)
            if arm == "P3-RANK":
                rows = torch.arange(batch_size, device=target_device)
                pair_loss = F.softplus(
                    RANK_MARGIN
                    - (
                        logits[rows, event_columns]
                        - logits[rows, hard_columns]
                    )
                ).mean()
                loss = loss + RANK_LAMBDA * pair_loss
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(f"{arm}: synthetic benchmark loss is non-finite")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        for _ in range(warmup_steps):
            step()
        if target_device.type == "cuda":
            torch.cuda.synchronize(target_device)
        started = time.perf_counter()
        for _ in range(timed_steps):
            step()
        if target_device.type == "cuda":
            torch.cuda.synchronize(target_device)
        return (time.perf_counter() - started) / timed_steps

    seconds = {arm: timed_arm(arm) for arm in ("P2", *ARMS)}
    ratios = {arm: seconds[arm] / seconds["P2"] for arm in ARMS}
    return {
        "schema": "s7-p3-synthetic-batch-benchmark-v1",
        "synthetic_only": True,
        "batch_size": int(batch_size),
        "warmup_steps": int(warmup_steps),
        "timed_steps": int(timed_steps),
        "device": str(target_device),
        "seed": int(seed),
        "seconds_per_step": seconds,
        "ratio_to_P2": ratios,
        "maximum_allowed_ratio": 1.5,
        "within_limit": all(value <= 1.5 for value in ratios.values()),
    }


def _require_torch() -> None:
    if torch is None or p2 is None:
        raise RuntimeError("PyTorch is required for P3 model fitting")


__all__ = [
    "ARMS",
    "P3PathModel",
    "RANK_LAMBDA",
    "RANK_MARGIN",
    "RankPair",
    "benchmark_synthetic_batch",
    "build_epoch_rank_pairs",
    "count_trainable_parameters",
    "parameter_count_receipt",
    "train_predict_seed",
]
