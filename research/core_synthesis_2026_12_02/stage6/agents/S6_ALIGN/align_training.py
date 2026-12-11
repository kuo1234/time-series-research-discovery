"""W2-R-equivalent optimizer entry point for the added alignment arms."""
from __future__ import annotations

import sys
import os
import time
from pathlib import Path
from typing import Callable, Iterable, Mapping

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
W2R_DIR = HERE.parent / "S6_W2R"
if str(W2R_DIR) not in sys.path:
    sys.path.insert(0, str(W2R_DIR))

from w2r_training import (  # noqa: E402
    BATCH_SIZE,
    EPOCHS,
    GRADIENT_CLIP_NORM,
    LEARNING_RATE,
    MICROBATCH_SIZE,
    MAX_PROCESS_RSS_GIB,
    POS_WEIGHT_CAP,
    SEEDS,
    WEIGHT_DECAY,
    _PrefetchIterator,
    _move_batch,
    _to_device_tensor,
    column_logits,
)
from w2r_data import assert_rss_limit
from w2r_resources import pause_if_critical, pause_if_gpu_budget_exceeded

try:
    from .align_model import ALIGNMENT_ARMS, create_alignment_model  # noqa: E402
    from .alignment import AlignmentConfig  # noqa: E402
except ImportError:  # direct script/test invocation from this directory
    from align_model import ALIGNMENT_ARMS, create_alignment_model  # noqa: E402
    from alignment import AlignmentConfig  # noqa: E402


ALIGNMENT_CONFIG = AlignmentConfig()


def _move_alignment_microbatch(
    raw: Mapping,
    begin: int,
    end: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """GPU-gather deduplicated band candidates into matched pair tensors."""
    required = (
        "query_tokens",
        "e_features",
        "targets",
        "weights",
        "reference_candidate_tokens",
        "reference_candidate_indices",
        "reference_candidate_mask",
        "distances",
        "delta_t_points",
        "mask",
        "fallback_mask",
    )
    missing = set(required) - set(raw)
    if missing:
        raise ValueError(
            f"ALIGN candidate batch is missing fields: {sorted(missing)}"
        )

    query = _to_device_tensor(raw["query_tokens"][begin:end], device).float()
    result = {
        key: _to_device_tensor(raw[key][begin:end], device).float()
        for key in ("e_features", "targets", "weights", "distances", "delta_t_points")
    }
    mask = _to_device_tensor(raw["mask"][begin:end], device).bool()
    fallback = _to_device_tensor(raw["fallback_mask"][begin:end], device).bool()
    candidate_mask_np = np.asarray(
        raw["reference_candidate_mask"][begin:end], dtype=bool
    )
    candidate_indices_np = np.asarray(
        raw["reference_candidate_indices"][begin:end], dtype=np.int64
    )
    if candidate_indices_np.shape != candidate_mask_np.shape:
        raise ValueError("ALIGN candidate indices and candidate mask disagree")
    if candidate_mask_np.shape[:-1] != tuple(mask.shape):
        raise ValueError("ALIGN candidate dimensions differ from pair mask")
    if np.any(candidate_mask_np & ~np.asarray(raw["mask"][begin:end], dtype=bool)[..., None]):
        raise ValueError("invalid pair slots cannot contain alignment candidates")
    if not np.array_equal(
        candidate_mask_np.any(axis=-1),
        np.asarray(raw["mask"][begin:end], dtype=bool),
    ):
        raise ValueError("each valid pair needs exactly one or more candidates")
    if torch.any(fallback & ~mask):
        raise ValueError("ALIGN fallback mask contains invalid pair slots")

    pool = np.asarray(raw["reference_candidate_tokens"])
    if pool.ndim != 2 or pool.shape[1] != query.shape[-1]:
        raise ValueError("ALIGN candidate token pool has an invalid shape")
    selected_ids = candidate_indices_np[candidate_mask_np]
    if len(selected_ids):
        if np.any(selected_ids < 0) or np.any(selected_ids >= len(pool)):
            raise IndexError("ALIGN candidate index is outside its deduplicated pool")
        unique_ids, inverse = np.unique(selected_ids, return_inverse=True)
        selected_candidates = np.ascontiguousarray(pool[unique_ids])
        remapped = np.zeros(candidate_indices_np.shape, dtype=np.int64)
        remapped[candidate_mask_np] = inverse
    else:
        selected_candidates = np.zeros((1, query.shape[-1]), dtype=pool.dtype)
        remapped = np.zeros(candidate_indices_np.shape, dtype=np.int64)

    candidate_tensor = _to_device_tensor(selected_candidates, device).float()
    candidate_indices = _to_device_tensor(remapped, device).long()
    candidate_mask = _to_device_tensor(candidate_mask_np, device).bool()
    candidate_count = candidate_mask.shape[-1]
    similarities = []
    for candidate_index in range(candidate_count):
        indices = candidate_indices[..., candidate_index].reshape(-1)
        candidate = candidate_tensor.index_select(0, indices).view(
            *candidate_indices.shape[:-1], query.shape[-1]
        )
        similarities.append(
            torch.einsum("bpd,bpkd->bpk", query, candidate)
        )
    similarity = torch.stack(similarities, dim=-1)
    safe_candidate_mask = candidate_mask.clone()
    has_candidate = candidate_mask.any(dim=-1, keepdim=True)
    safe_candidate_mask[..., 0] |= ~has_candidate.squeeze(-1)
    temperature = float(raw.get("_alignment_temperature", ALIGNMENT_CONFIG.temperature))
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("ALIGN matching temperature must be positive and finite")
    logits = similarity / temperature
    weights = torch.softmax(
        logits.masked_fill(~safe_candidate_mask, float("-inf")), dim=-1
    )
    weights = torch.where(candidate_mask, weights, torch.zeros_like(weights))
    weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    reference_tokens = query.new_zeros((*mask.shape, query.shape[-1]))
    for candidate_index in range(candidate_count):
        indices = candidate_indices[..., candidate_index].reshape(-1)
        candidate = candidate_tensor.index_select(0, indices).view(
            *candidate_indices.shape[:-1], query.shape[-1]
        )
        reference_tokens.add_(
            candidate * weights[..., candidate_index, None]
        )
    reference_tokens = reference_tokens.masked_fill(~mask.unsqueeze(-1), 0.0)
    expected_similarity = (similarity * weights).sum(dim=-1)
    band_entries = mask & ~fallback
    distances = torch.where(
        band_entries,
        (0.5 * (1.0 - expected_similarity)).clamp(0.0, 1.0),
        result["distances"],
    )
    result.update(
        {
            "query_tokens": query,
            "reference_tokens": reference_tokens,
            "distances": distances,
            "mask": mask,
        }
    )
    return result


def _fit_alignment_pass(
    model,
    batches_for_epoch: Callable[[int], Iterable[Mapping]],
    *,
    device: torch.device,
    pos_weight: float,
    epochs: int,
    batch_size: int,
    gradient_clip: bool,
    timing: dict[str, float] | None = None,
    progress_callback: Callable[[dict], None] | None = None,
    fit_pass_number: int = 1,
) -> list[float]:
    """W2-R-equivalent pass that slices ALIGN pair tensors before device transfer."""
    assert_rss_limit(MAX_PROCESS_RSS_GIB)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    losses: list[float] = []
    fit_started = time.perf_counter()
    materialization_total = 0.0
    optimizer_total = 0.0
    pair_token_read_total = 0.0
    pair_selected_rows_total = 0
    pair_unique_rows_total = 0
    last_gate_check = fit_started

    for epoch in range(epochs):
        batches = batches_for_epoch(epoch)
        try:
            steps_per_epoch = len(batches)
        except TypeError as exc:
            raise ValueError("ALIGN epoch batches must be sized lazy iterables") from exc
        if steps_per_epoch < 1:
            raise ValueError(f"ALIGN epoch {epoch} has no optimizer batches")

        model.train()
        weighted_loss = 0.0
        seen_batches = 0
        async_prefetch = device.type == "cuda" and model.arm != "B"
        iterator = _PrefetchIterator(batches) if async_prefetch else iter(batches)
        while True:
            step_started = time.perf_counter()
            if device.type == "cuda" and step_started - last_gate_check >= 5.0:
                pause_if_critical()
                ledger = os.environ.get(
                    "S4LAB_LEDGER",
                    str(Path.home() / "core2612/S4_LEDGER/stage4_ledger.jsonl"),
                )
                pause_if_gpu_budget_exceeded(ledger)
                last_gate_check = time.perf_counter()
            try:
                raw = next(iterator)
            except StopIteration:
                break
            materialization_seconds = (
                iterator.last_materialization_seconds
                if async_prefetch
                else time.perf_counter() - step_started
            )
            materialization_total += float(materialization_seconds)
            pair_token_read_total += float(
                raw.pop("_pair_token_read_seconds", 0.0)
            )
            pair_selected_rows_total += int(
                raw.pop("_pair_selected_row_count", 0)
            )
            pair_unique_rows_total += int(
                raw.pop("_pair_unique_file_row_count", 0)
            )
            pair_io_mode = raw.pop("_pair_io_mode", None)
            sample_count = len(raw["weights"])
            if sample_count > batch_size:
                raise ValueError("ALIGN optimizer batch exceeds its registered size")

            optimizer.zero_grad(set_to_none=True)
            batch_loss = 0.0
            for begin in range(0, sample_count, MICROBATCH_SIZE):
                end = min(sample_count, begin + MICROBATCH_SIZE)
                if "reference_candidate_mask" in raw:
                    batch = _move_alignment_microbatch(
                        raw, begin, end, device
                    )
                    for key in (
                        "query_tokens",
                        "e_features",
                        "targets",
                        "weights",
                        "reference_tokens",
                        "distances",
                        "delta_t_points",
                    ):
                        batch[key] = batch[key].float()
                    if not all(
                        torch.isfinite(value).all()
                        for key, value in batch.items()
                        if key != "mask"
                    ):
                        raise FloatingPointError(
                            "ALIGN GPU-gather microbatch contains nonfinite values"
                        )
                elif "reference_tokens" in raw:
                    fields = (
                        "query_tokens",
                        "e_features",
                        "targets",
                        "weights",
                        "reference_tokens",
                        "distances",
                        "delta_t_points",
                        "mask",
                    )
                    batch = {
                        key: _to_device_tensor(raw[key][begin:end], device)
                        for key in fields
                    }
                    for key in (
                        "query_tokens",
                        "e_features",
                        "targets",
                        "weights",
                        "reference_tokens",
                        "distances",
                        "delta_t_points",
                    ):
                        batch[key] = batch[key].float()
                    batch["mask"] = batch["mask"].bool()
                    if not all(
                        torch.isfinite(value).all()
                        for key, value in batch.items()
                        if key != "mask"
                    ):
                        raise FloatingPointError(
                            "ALIGN direct-pair microbatch contains nonfinite values"
                        )
                elif model.arm == "B":
                    batch = {
                        key: _to_device_tensor(raw[key][begin:end], device).float()
                        for key in (
                            "query_tokens",
                            "e_features",
                            "targets",
                            "weights",
                        )
                    }
                else:
                    micro_raw = {
                        key: (
                            value
                            if key == "reference_candidate_tokens"
                            else value[begin:end]
                        )
                        for key, value in raw.items()
                    }
                    batch = _move_batch(micro_raw, device, need_pairs=True)

                if model.arm == "B":
                    pair_columns = batch["query_tokens"].new_zeros(
                        (len(batch["query_tokens"]), 15, 128)
                    )
                else:
                    pair_columns, _ = model.encode_pair(
                        batch["query_tokens"],
                        batch["reference_tokens"],
                        batch["distances"],
                        batch["delta_t_points"],
                        batch["mask"],
                    )
                logits = model(
                    batch["query_tokens"], batch["e_features"], pair_columns
                )
                columns = column_logits(logits)
                row_loss = F.binary_cross_entropy_with_logits(
                    columns,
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
                    raise FloatingPointError("ALIGN loss is nonfinite")
                loss.backward()
                batch_loss += float(
                    (row_loss.detach() * batch["weights"]).sum().item()
                )

            if not any(parameter.grad is not None for parameter in model.parameters()):
                raise FloatingPointError("ALIGN batch produced no parameter gradients")
            if gradient_clip:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=GRADIENT_CLIP_NORM
                )
            gradients = [
                parameter.grad
                for parameter in model.parameters()
                if parameter.grad is not None
            ]
            if not gradients or any(
                not torch.isfinite(gradient).all() for gradient in gradients
            ):
                raise FloatingPointError("ALIGN gradients are empty or nonfinite")
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            optimizer_started = time.perf_counter()
            optimizer.step()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            optimizer_total += time.perf_counter() - optimizer_started
            step_seconds = time.perf_counter() - step_started
            if any(
                not torch.isfinite(parameter).all()
                for parameter in model.parameters()
            ):
                raise FloatingPointError("ALIGN parameters became nonfinite")

            seen_batches += 1
            weighted_loss += batch_loss
            assert_rss_limit(MAX_PROCESS_RSS_GIB)
            if progress_callback is not None:
                progress_callback(
                    {
                        "event": "optimizer_step",
                        "fit_pass": int(fit_pass_number),
                        "epoch": int(epoch + 1),
                        "step": int(seen_batches),
                        "steps_per_epoch": int(steps_per_epoch),
                        "optimizer_step": int(epoch * steps_per_epoch + seen_batches),
                        "optimizer_steps_total": int(epochs * steps_per_epoch),
                        "step_seconds": float(step_seconds),
                        "batch_materialization_seconds": float(
                            materialization_seconds
                        ),
                        "microbatch_size": int(MICROBATCH_SIZE),
                        "effective_batch_size": int(batch_size),
                        "gradient_accumulation_microbatches": int(
                            (sample_count + MICROBATCH_SIZE - 1) // MICROBATCH_SIZE
                        ),
                        "prefetch_enabled": bool(async_prefetch),
                    }
                )

        if async_prefetch:
            iterator.close()
        if seen_batches != steps_per_epoch:
            raise ValueError(
                f"ALIGN epoch {epoch} yielded {seen_batches} batches, "
                f"expected {steps_per_epoch}"
            )
        losses.append(weighted_loss)

    if timing is not None:
        timing.update(
            {
                "fit_pass_seconds": float(time.perf_counter() - fit_started),
                "batch_materialization_seconds": float(materialization_total),
                "optimizer_step_seconds": float(optimizer_total),
                "pair_token_read_seconds": float(pair_token_read_total),
                "pair_selected_candidate_rows": int(pair_selected_rows_total),
                "pair_unique_token_rows": int(pair_unique_rows_total),
                "pair_candidate_row_dedup_ratio": (
                    float(pair_selected_rows_total / pair_unique_rows_total)
                    if pair_unique_rows_total
                    else 0.0
                ),
                "pair_io_mode": (
                    pair_io_mode
                    if pair_io_mode is not None
                    else "alignment-sorted-deduplicated-memmap"
                ),
                "pair_candidate_gpu_gather": True,
            }
        )
    return losses


def train_alignment_arm(
    arm: str,
    seed: int,
    batches_for_epoch: Callable[[int], Iterable[Mapping]],
    *,
    pos_weight: float,
    device: str = "cpu",
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    progress_callback: Callable[[dict], None] | None = None,
) -> tuple[torch.nn.Module, dict]:
    """Train one pilot arm with W2-R optimizer and retry contracts.

    This is an implementation entry point only. It does not load labels,
    select references, run inference, or calculate metrics.
    """
    if arm not in ALIGNMENT_ARMS or int(seed) not in SEEDS:
        raise ValueError("unregistered S6_ALIGN arm or seed")
    if epochs != EPOCHS or batch_size != BATCH_SIZE:
        raise ValueError("S6_ALIGN inherits W2-R's 10 epochs and batch size 256")
    if not torch.isfinite(torch.tensor(float(pos_weight))) or pos_weight <= 0:
        raise ValueError("pos_weight must be positive and finite")
    target = torch.device(device)
    torch.manual_seed(int(seed))
    model = create_alignment_model(arm).to(target)
    initial_state = {
        key: value.detach().clone() for key, value in model.state_dict().items()
    }
    timing: dict[str, float] = {}
    try:
        losses = _fit_alignment_pass(
            model,
            batches_for_epoch,
            device=target,
            pos_weight=min(float(pos_weight), POS_WEIGHT_CAP),
            epochs=epochs,
            batch_size=batch_size,
            gradient_clip=False,
            timing=timing,
            progress_callback=progress_callback,
            fit_pass_number=1,
        )
        clipped_retry = False
    except FloatingPointError:
        torch.manual_seed(int(seed))
        model = create_alignment_model(arm).to(target)
        model.load_state_dict(initial_state)
        losses = _fit_alignment_pass(
            model,
            batches_for_epoch,
            device=target,
            pos_weight=min(float(pos_weight), POS_WEIGHT_CAP),
            epochs=epochs,
            batch_size=batch_size,
            gradient_clip=True,
            timing=timing,
            progress_callback=progress_callback,
            fit_pass_number=2,
        )
        clipped_retry = True
    return model, {
        "status": "PASS_TRAINED",
        "arm": arm,
        "seed": int(seed),
        "epochs": epochs,
        "batch_size": batch_size,
        "optimizer": "AdamW",
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "gradient_clip_retry": clipped_retry,
        "gradient_clip_norm_on_retry": (
            GRADIENT_CLIP_NORM if clipped_retry else None
        ),
        "epoch_losses": [float(value) for value in losses],
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        **timing,
        "fit_wall_seconds": float(timing.get("fit_pass_seconds", 0.0)),
        "receipt_note": "fit time excludes metrics and evaluation",
    }


__all__ = ["train_alignment_arm"]
