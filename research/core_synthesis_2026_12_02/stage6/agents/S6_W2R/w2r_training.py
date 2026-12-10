"""Frozen W2-R optimizer, fold scaler, and training-only input contracts."""
from __future__ import annotations

from dataclasses import dataclass
import os
import resource
import time
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from w2r_model import (
    ARM_NAMES,
    E_DIM,
    N_COLS,
    W2RModel,
    column_logits,
    create_w2r_model,
)

SEEDS = (20261208, 20261209, 20261210)
EPOCHS = 10
BATCH_SIZE = 256
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-2
POS_WEIGHT_CAP = 50.0
GRADIENT_CLIP_NORM = 1.0
MICROBATCH_SIZE = 32
MAX_PROCESS_RSS_GIB = None


def _proc_io_counters() -> dict[str, int]:
    try:
        lines = Path("/proc/self/io").read_text().splitlines()
    except OSError:
        return {"read_bytes": 0}
    values = {}
    for line in lines:
        fields = line.split()
        if len(fields) == 2 and fields[0] in {"read_bytes", "rchar"}:
            values[fields[0]] = int(fields[1])
    return values


class W2RFoldStandardizer:
    """Group-equal mean/std scaler for the 40 RR + two PCW distance columns."""

    def __init__(self, minimum_std: float = 1e-8):
        self.minimum_std = float(minimum_std)
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.constant_: np.ndarray | None = None

    def fit(
        self,
        features: Iterable[np.ndarray],
        valid_masks: Iterable[np.ndarray],
        group_ids: Iterable[str],
    ) -> "W2RFoldStandardizer":
        feature_list = list(features)
        masks = list(valid_masks)
        groups = [str(group) for group in group_ids]
        if not feature_list or not (len(feature_list) == len(masks) == len(groups)):
            raise ValueError("fold scaler needs matching nonempty feature inputs")
        grouped: dict[str, list[np.ndarray]] = {}
        for value, valid, group in zip(feature_list, masks, groups):
            array = np.asarray(value, dtype=np.float32)
            keep = np.asarray(valid, dtype=bool)
            if array.ndim != 3 or array.shape[1:] != (N_COLS, E_DIM):
                raise ValueError("W2-R e features must have shape [windows,15,42]")
            if keep.shape != (len(array),):
                raise ValueError("valid window mask has wrong shape")
            selected = array[keep]
            if len(selected):
                if not np.isfinite(selected).all():
                    raise ValueError("valid fold features must be finite")
                grouped.setdefault(group, []).append(selected.reshape(-1, E_DIM))
        if not grouped:
            raise ValueError("no valid training-fold features for scaler")

        group_means = []
        group_second_moments = []
        for group in sorted(grouped):
            rows = np.concatenate(grouped[group], axis=0).astype(np.float64)
            group_means.append(rows.mean(axis=0))
            group_second_moments.append(np.square(rows).mean(axis=0))
        means = np.stack(group_means)
        seconds = np.stack(group_second_moments)
        mean = means.mean(axis=0)
        variance = np.maximum(seconds.mean(axis=0) - np.square(mean), 0.0)
        scale = np.sqrt(variance)
        constant = scale < self.minimum_std
        self.mean_ = mean.astype(np.float32)
        self.constant_ = constant
        self.scale_ = np.where(constant, 1.0, scale).astype(np.float32)
        return self

    def transform(
        self, features: np.ndarray, valid: np.ndarray
    ) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None or self.constant_ is None:
            raise RuntimeError("W2-R fold scaler has not been fitted")
        values = np.asarray(features, dtype=np.float32).copy()
        keep = np.asarray(valid, dtype=bool)
        if values.ndim != 3 or values.shape[1:] != (N_COLS, E_DIM):
            raise ValueError("W2-R e features must have shape [windows,15,42]")
        if keep.shape != (len(values),):
            raise ValueError("valid window mask has wrong shape")
        if not np.isfinite(values[keep]).all():
            raise ValueError("valid W2-R features must be finite")
        transformed = (values[keep] - self.mean_) / self.scale_
        transformed[..., self.constant_] = 0.0
        values[keep] = transformed
        return values

    def state_dict(self) -> dict:
        if self.mean_ is None:
            raise RuntimeError("W2-R fold scaler has not been fitted")
        return {
            "mean": self.mean_.tolist(),
            "scale": self.scale_.tolist(),
            "constant": self.constant_.tolist(),
            "minimum_std": self.minimum_std,
            "weighting": "equal total mass per training source group",
        }


def sample_group_epoch(
    group_to_windows: Mapping[str, Sequence],
    rng: np.random.Generator,
    *,
    windows_per_group: int = BATCH_SIZE,
) -> tuple[list, np.ndarray]:
    """P5-compatible equal-group draws: 256 usable windows per source group."""
    groups = sorted(str(group) for group in group_to_windows)
    if not groups or windows_per_group != BATCH_SIZE:
        raise ValueError("W2-R fixes nonempty groups and 256 draws per group")
    samples, weights = [], []
    group_lookup = {str(key): list(value) for key, value in group_to_windows.items()}
    if any(not group_lookup[group] for group in groups):
        raise ValueError("every training group needs at least one valid window")
    for group in groups:
        pool = group_lookup[group]
        picks = rng.choice(len(pool), size=windows_per_group, replace=len(pool) < windows_per_group)
        samples.extend(pool[int(index)] for index in picks)
        weights.extend([1.0 / (len(groups) * windows_per_group)] * windows_per_group)
    order = rng.permutation(len(samples))
    return [samples[int(index)] for index in order], np.asarray(weights, dtype=np.float32)[order]


class _GroupEpochBatches:
    """Sized lazy batch view; expensive pair tensors are built only on demand."""

    def __init__(
        self,
        samples: Sequence,
        weights: np.ndarray,
        batch_builder: Callable[[Sequence, np.ndarray], Mapping],
        batch_size: int,
    ):
        if batch_size != BATCH_SIZE:
            raise ValueError("W2-R fixes optimizer batches at 256")
        if len(samples) != len(weights) or not len(samples):
            raise ValueError("sample/weight epoch inputs must be nonempty and aligned")
        self.samples = samples
        self.weights = weights
        self.batch_builder = batch_builder
        self.batch_size = batch_size

    def __len__(self) -> int:
        return (len(self.samples) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        for begin in range(0, len(self.samples), self.batch_size):
            end = min(len(self.samples), begin + self.batch_size)
            yield self.batch_builder(
                self.samples[begin:end], self.weights[begin:end]
            )


def group_epoch_batches(
    group_to_windows: Mapping[str, Sequence],
    rng: np.random.Generator,
    batch_builder: Callable[[Sequence, np.ndarray], Mapping],
) -> _GroupEpochBatches:
    """Sample 256 windows/group then lazily assemble fixed-size optimizer batches."""
    samples, weights = sample_group_epoch(group_to_windows, rng)
    return _GroupEpochBatches(samples, weights, batch_builder, BATCH_SIZE)


def column_targets(point_labels: np.ndarray) -> np.ndarray:
    """Reduce a 240-point soft/binary label window to 15 means of 16 points."""
    values = np.asarray(point_labels, dtype=np.float32)
    if values.ndim == 1:
        if values.shape != (240,):
            raise ValueError("point label window must contain 240 points")
        values = values[None, :]
    if values.ndim != 2 or values.shape[1] != 240:
        raise ValueError("point label windows must have shape [B,240]")
    if not np.isfinite(values).all() or np.any(values < 0) or np.any(values > 1):
        raise ValueError("point labels must be finite values in [0,1]")
    return values.reshape(-1, N_COLS, 16).mean(axis=-1, dtype=np.float32)


def group_equal_positive_weight(
    labels_by_sequence: Mapping[str, Sequence[int]],
    group_by_sequence: Mapping[str, str],
) -> float:
    """P5 A1-2 positive weight: mean sequence prevalence, then mean by group."""
    if not labels_by_sequence or set(labels_by_sequence) != set(group_by_sequence):
        raise ValueError("positive-weight labels and group map must match")
    prevalence_by_group: dict[str, list[float]] = {}
    for sequence in sorted(labels_by_sequence):
        labels = np.asarray(labels_by_sequence[sequence])
        if (
            labels.ndim != 1
            or not len(labels)
            or not np.isin(labels, (0, 1)).all()
        ):
            raise ValueError(f"{sequence}: positive-weight labels must be binary")
        prevalence_by_group.setdefault(
            str(group_by_sequence[sequence]), []
        ).append(float(labels.mean(dtype=np.float64)))
    if not prevalence_by_group:
        raise ValueError("positive weight requires at least one training group")
    prevalence = float(
        np.mean(
            [
                np.mean(sequence_prevalences)
                for sequence_prevalences in prevalence_by_group.values()
            ]
        )
    )
    if not np.isfinite(prevalence) or prevalence >= 1:
        raise ValueError("training labels must have finite prevalence below one")
    return (
        min(POS_WEIGHT_CAP, (1.0 - prevalence) / prevalence)
        if prevalence
        else POS_WEIGHT_CAP
    )


@dataclass(frozen=True)
class TrainingReceipt:
    arm: str
    seed: int
    status: str
    epochs: int
    batch_size: int
    pos_weight: float
    optimizer: str
    learning_rate: float
    weight_decay: float
    gradient_clip_retry: bool
    epoch_losses: tuple[float, ...]
    parameter_count: int
    fit_pass_seconds: float = 0.0
    batch_materialization_seconds: float = 0.0
    optimizer_step_seconds: float = 0.0
    mmap_read_bytes: int = 0
    major_page_faults: int = 0
    process_cpu_seconds: float = 0.0


def _move_batch(
    batch: Mapping,
    device: torch.device,
    *,
    need_pairs: bool,
) -> dict[str, torch.Tensor]:
    required = [
        "query_tokens",
        "e_features",
        "targets",
        "weights",
    ]
    if need_pairs:
        required.extend(
            ("reference_tokens", "distances", "delta_t_points", "mask")
        )
    missing = set(required) - set(batch)
    if missing:
        raise ValueError(f"W2-R training batch missing fields: {sorted(missing)}")
    result = {}
    for key in required:
        value = batch[key]
        result[key] = (
            value.to(device)
            if isinstance(value, torch.Tensor)
            else torch.as_tensor(value, device=device)
        )
    result["query_tokens"] = result["query_tokens"].float()
    result["e_features"] = result["e_features"].float()
    if need_pairs:
        result["reference_tokens"] = result["reference_tokens"].float()
        result["distances"] = result["distances"].float()
        result["delta_t_points"] = result["delta_t_points"].float()
        result["mask"] = result["mask"].bool()
    result["targets"] = result["targets"].float()
    result["weights"] = result["weights"].float()
    b = result["query_tokens"].shape[0]
    if result["targets"].shape != (b, N_COLS) or result["weights"].shape != (b,):
        raise ValueError("targets/weights must have shapes [B,15] and [B]")
    if not torch.isfinite(result["targets"]).all() or not torch.isfinite(
        result["weights"]
    ).all():
        raise FloatingPointError("W2-R targets/weights must be finite")
    if torch.any(result["targets"] < 0) or torch.any(result["targets"] > 1):
        raise ValueError("W2-R soft targets must be in [0,1]")
    if torch.any(result["weights"] < 0):
        raise ValueError("W2-R sample weights must be nonnegative")
    if not all(
        torch.isfinite(value).all()
        for key, value in result.items()
        if key not in ("mask", "targets", "weights")
    ):
        raise FloatingPointError("W2-R training batch contains nonfinite values")
    return result


def _forward_batch(model: W2RModel, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
    if model.arm in ("A", "B"):
        pair_columns = batch["query_tokens"].new_zeros(
            (batch["query_tokens"].shape[0], N_COLS, 128)
        )
    else:
        pair_columns, _ = model.encode_pair(
            batch["query_tokens"],
            batch["reference_tokens"],
            batch["distances"],
            batch["delta_t_points"],
            batch["mask"],
        )
    return model(batch["query_tokens"], batch["e_features"], pair_columns)


def _fit_pass(
    model: W2RModel,
    batches_for_epoch: Callable[[int], Iterable[Mapping]],
    *,
    device: torch.device,
    pos_weight: float,
    epochs: int,
    batch_size: int,
    gradient_clip: bool,
    timing: dict[str, float] | None = None,
) -> tuple[list[float], bool]:
    from w2r_data import assert_rss_limit
    from w2r_resources import pause_if_critical, pause_if_gpu_budget_exceeded

    assert_rss_limit(MAX_PROCESS_RSS_GIB)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    epoch_losses: list[float] = []
    fit_started = time.perf_counter()
    io_before = _proc_io_counters()
    usage_before = resource.getrusage(resource.RUSAGE_SELF)
    batch_materialization_seconds = 0.0
    optimizer_step_seconds = 0.0
    last_memory_gate_check = fit_started
    for epoch in range(epochs):
        batches = batches_for_epoch(epoch)
        try:
            steps_per_epoch = len(batches)
        except TypeError as exc:
            raise ValueError(
                "W2-R epoch batches must be a sized lazy iterable"
            ) from exc
        if steps_per_epoch < 1:
            raise ValueError(f"epoch {epoch} has no training batches")
        weighted_loss = 0.0
        model.train()
        seen_batches = 0
        batch_iterator = iter(batches)
        while True:
            now = time.perf_counter()
            if now - last_memory_gate_check >= 5.0:
                if device.type == "cuda":
                    pause_if_critical()
                    central_ledger = os.environ.get(
                        "S4LAB_LEDGER",
                        str(
                            Path.home()
                            / "core2612/S4_LEDGER/stage4_ledger.jsonl"
                        ),
                    )
                    pause_if_gpu_budget_exceeded(central_ledger)
                last_memory_gate_check = time.perf_counter()
            materialize_started = time.perf_counter()
            try:
                raw = next(batch_iterator)
            except StopIteration:
                break
            batch_materialization_seconds += time.perf_counter() - materialize_started
            seen_batches += 1
            if len(raw["weights"]) > batch_size:
                raise ValueError("training batch exceeds preregistered batch size 256")
            sample_count = len(raw["weights"])
            optimizer.zero_grad(set_to_none=True)
            batch_loss = 0.0
            for begin in range(0, sample_count, MICROBATCH_SIZE):
                end = min(sample_count, begin + MICROBATCH_SIZE)
                micro_raw = {
                    key: value[begin:end] for key, value in raw.items()
                }
                batch = _move_batch(
                    micro_raw,
                    device,
                    need_pairs=model.arm not in ("A", "B"),
                )
                logits = _forward_batch(model, batch)
                cols = column_logits(logits)
                row_loss = F.binary_cross_entropy_with_logits(
                    cols,
                    batch["targets"],
                    pos_weight=torch.tensor(
                        min(float(pos_weight), POS_WEIGHT_CAP),
                        dtype=torch.float32,
                        device=device,
                    ),
                    reduction="none",
                ).mean(dim=1)
                loss = (row_loss * batch["weights"]).sum() * steps_per_epoch
                if not torch.isfinite(loss):
                    raise FloatingPointError("W2-R loss is nonfinite")
                loss.backward()
                assert_rss_limit(MAX_PROCESS_RSS_GIB)
                batch_loss += float(
                    (row_loss.detach() * batch["weights"]).sum().item()
                )
            if not any(
                parameter.grad is not None
                for parameter in model.parameters()
            ):
                raise FloatingPointError("W2-R batch produced no parameter gradients")
            if gradient_clip:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=GRADIENT_CLIP_NORM
                )
            grads = [
                parameter.grad
                for parameter in model.parameters()
                if parameter.grad is not None
            ]
            if not grads or any(not torch.isfinite(grad).all() for grad in grads):
                raise FloatingPointError("W2-R gradients are empty or nonfinite")
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            optimizer_started = time.perf_counter()
            optimizer.step()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            optimizer_step_seconds += time.perf_counter() - optimizer_started
            assert_rss_limit(MAX_PROCESS_RSS_GIB)
            if any(not torch.isfinite(parameter).all() for parameter in model.parameters()):
                raise FloatingPointError("W2-R parameters became nonfinite")
            weighted_loss += batch_loss
        if seen_batches != steps_per_epoch:
            raise ValueError(
                f"epoch {epoch} yielded {seen_batches} batches, expected {steps_per_epoch}"
            )
        epoch_losses.append(weighted_loss)
    if timing is not None:
        io_after = _proc_io_counters()
        usage_after = resource.getrusage(resource.RUSAGE_SELF)
        timing.update(
            {
                "fit_pass_seconds": float(time.perf_counter() - fit_started),
                "batch_materialization_seconds": float(
                    batch_materialization_seconds
                ),
                "optimizer_step_seconds": float(optimizer_step_seconds),
                "mmap_read_bytes": int(
                    max(0, io_after.get("read_bytes", 0) - io_before.get("read_bytes", 0))
                ),
                "major_page_faults": int(
                    max(0, usage_after.ru_majflt - usage_before.ru_majflt)
                ),
                "process_cpu_seconds": float(
                    max(
                        0.0,
                        (usage_after.ru_utime + usage_after.ru_stime)
                        - (usage_before.ru_utime + usage_before.ru_stime),
                    )
                ),
            }
        )
    return epoch_losses, True


def train_one_arm(
    arm: str,
    seed: int,
    batches_for_epoch: Callable[[int], Iterable[Mapping]],
    *,
    pos_weight: float,
    device: str = "cpu",
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
) -> tuple[W2RModel, TrainingReceipt]:
    """Train one arm; on numeric failure restart once with norm-1 clipping."""
    if arm not in ARM_NAMES or int(seed) not in SEEDS:
        raise ValueError("unregistered W2-R arm or seed")
    if not np.isfinite(pos_weight) or pos_weight <= 0:
        raise ValueError("pos_weight must be positive and finite")
    if epochs != EPOCHS or batch_size != BATCH_SIZE:
        raise ValueError("W2-R fixes 10 epochs and batch size 256")
    target = torch.device(device)
    torch.manual_seed(int(seed))
    timing: dict[str, float] = {}
    initial = create_w2r_model(arm).to(target)
    initial_state = {
        key: value.detach().clone() for key, value in initial.state_dict().items()
    }
    try:
        losses, _ = _fit_pass(
            initial,
            batches_for_epoch,
            device=target,
            pos_weight=pos_weight,
            epochs=epochs,
            batch_size=batch_size,
            gradient_clip=False,
            timing=timing,
        )
        clipped = False
        model = initial
    except FloatingPointError:
        torch.manual_seed(int(seed))
        model = create_w2r_model(arm).to(target)
        model.load_state_dict(initial_state)
        try:
            losses, _ = _fit_pass(
                model,
                batches_for_epoch,
                device=target,
                pos_weight=pos_weight,
                epochs=epochs,
                batch_size=batch_size,
                gradient_clip=True,
                timing=timing,
            )
        except FloatingPointError as exc:
            raise FloatingPointError(
                f"{arm}/seed{seed}: failed after registered gradient-clip retry"
            ) from exc
        clipped = True
    count = sum(parameter.numel() for parameter in model.parameters())
    receipt = TrainingReceipt(
        arm=arm,
        seed=int(seed),
        status="PASS_TRAINED",
        epochs=epochs,
        batch_size=batch_size,
        pos_weight=min(float(pos_weight), POS_WEIGHT_CAP),
        optimizer="AdamW",
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        gradient_clip_retry=clipped,
        epoch_losses=tuple(float(value) for value in losses),
        parameter_count=count,
        fit_pass_seconds=timing.get("fit_pass_seconds", 0.0),
        batch_materialization_seconds=timing.get(
            "batch_materialization_seconds", 0.0
        ),
        optimizer_step_seconds=timing.get("optimizer_step_seconds", 0.0),
        mmap_read_bytes=int(timing.get("mmap_read_bytes", 0)),
        major_page_faults=int(timing.get("major_page_faults", 0)),
        process_cpu_seconds=float(timing.get("process_cpu_seconds", 0.0)),
    )
    return model, receipt


__all__ = [
    "BATCH_SIZE",
    "EPOCHS",
    "column_targets",
    "group_equal_positive_weight",
    "group_epoch_batches",
    "sample_group_epoch",
    "SEEDS",
    "TrainingReceipt",
    "W2RFoldStandardizer",
    "train_one_arm",
]
