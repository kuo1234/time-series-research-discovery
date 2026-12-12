"""Registered four-arm W2-Q training loop and per-step audit record."""
from __future__ import annotations

import hashlib
import json
import math
import mmap
import os
import random
import time
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch

from w2q_data import (
    group_equal_positive_weight,
    point_window_labels,
    p5_reference_valid_mask,
    sample_group_epoch,
    sample_group_pairs,
)
from w2q_losses import (
    LOSS_WEIGHTS,
    benign_context_nonincrease_hinge,
    context_margin_hinge,
    masked_nonincrease_hinge,
    p5_soft_bce,
    preserve_event_hinge,
)
from w2q_model import ARMS, create_w2q_model, count_parameters
from w2q_store import EXPECTED_LINEAGE_SHA256, load_sequence_tokens, sha256_file

HERE = Path(__file__).resolve().parent
SEEDS = (20261208, 20261209, 20261210)
EPOCHS = 10
BATCH_SIZE = 256
PAIRED_PER_TERM = 64
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-2
POS_WEIGHT_CAP = 50.0
GRADIENT_CLIP_NORM = 1.0
MEMMAP_ADVISE_EVERY_STEPS = 10


def seed_training(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _sha256_json(payload: Mapping) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


def _safe_history_write(path: Path, rows: Sequence[Mapping]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite W2-Q step history: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(list(rows), indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    os.replace(temporary, path)


def _token_window(
    token_arrays: Mapping[str, np.ndarray], sample: tuple[str, int]
) -> np.ndarray:
    series, index = sample
    value = np.asarray(token_arrays[series][int(index)], dtype=np.float32)
    if value.shape != (3, 15, 896) or not np.isfinite(value).all():
        raise ValueError(f"{series}/{index}: W2-Q AD token window is malformed")
    return value


def _make_ad_batch(
    samples: Sequence[tuple[str, str, int]],
    *,
    token_arrays: Mapping[str, np.ndarray],
    labels_by_sequence: Mapping[str, np.ndarray],
    starts_by_sequence: Mapping[str, np.ndarray],
    augmented_by_group: Mapping[str, Sequence[tuple[np.ndarray, np.ndarray]]],
) -> tuple[np.ndarray, np.ndarray]:
    token_rows = []
    label_rows = []
    for kind, identity, index in samples:
        if kind == "ad":
            token_rows.append(_token_window(token_arrays, (identity, index)))
            label_rows.append(
                point_window_labels(
                    labels_by_sequence[identity],
                    int(starts_by_sequence[identity][index]),
                )
            )
        elif kind == "aug":
            try:
                token, labels = augmented_by_group[identity][index]
            except (KeyError, IndexError) as error:
                raise ValueError(f"{identity}/{index}: missing supervised intervention view") from error
            token_rows.append(np.asarray(token, dtype=np.float32))
            label_rows.append(np.asarray(labels, dtype=np.uint8))
        else:
            raise ValueError(f"unknown W2-Q AD sample kind: {kind}")
    tokens = np.stack(token_rows)
    labels = np.stack(label_rows)
    if tokens.shape != (len(samples), 3, 15, 896) or labels.shape != (len(samples), 240):
        raise AssertionError("W2-Q AD batch geometry mismatch")
    return tokens, labels


def _asset_array(
    assets_by_group: Mapping[str, Mapping[str, np.ndarray]],
    group: str,
    key: str,
) -> np.ndarray:
    try:
        array = np.asarray(assets_by_group[str(group)][key])
    except KeyError as error:
        raise ValueError(f"{group}: missing W2-Q paired asset {key}") from error
    if not np.isfinite(array).all():
        raise ValueError(f"{group}/{key}: paired token assets are nonfinite")
    return array


def _pair_asset_groups(
    assets_by_group: Mapping[str, Mapping[str, np.ndarray]],
    train_groups: set[str],
    *,
    required_keys: Sequence[str],
) -> dict[str, tuple[str]]:
    eligible = {}
    for group in sorted(train_groups):
        if group not in assets_by_group:
            continue
        if all(key in assets_by_group[group] for key in required_keys):
            eligible[group] = (group,)
    return eligible


def _pair_batch(
    pairs: Sequence[tuple[str, str]],
    *,
    assets_by_group: Mapping[str, Mapping[str, np.ndarray]],
    key: str,
) -> np.ndarray:
    result = np.stack(
        [_asset_array(assets_by_group, group, key) for group, _ in pairs]
    ).astype(np.float32, copy=False)
    return result


def _gradient_norm(model: torch.nn.Module) -> float:
    squared_norm = torch.zeros((), dtype=torch.float64, device="cuda")
    for parameter in model.parameters():
        if parameter.grad is not None:
            squared_norm += parameter.grad.detach().double().pow(2).sum()
    return float(torch.sqrt(squared_norm).item())


def _advise_memmaps_away(*collections: Mapping[str, np.ndarray]) -> None:
    """Discard clean file-backed pages from this process without loading the store."""
    advice = getattr(mmap, "MADV_DONTNEED", None)
    if advice is None:
        raise RuntimeError("W2-Q RSS control requires mmap.MADV_DONTNEED support")
    seen = set()
    for collection in collections:
        for values in collection.values():
            mapping = getattr(values, "_mmap", None)
            if mapping is None or id(mapping) in seen:
                continue
            seen.add(id(mapping))
            madvise = getattr(mapping, "madvise", None)
            if madvise is None:
                raise RuntimeError("W2-Q token memmap does not expose mmap.madvise")
            madvise(advice)


def _to_device(values: np.ndarray) -> torch.Tensor:
    return torch.as_tensor(values, dtype=torch.float32, device="cuda")


def _save_checkpoint(
    path: Path,
    *,
    model: torch.nn.Module,
    training: Mapping,
    input_sha256: Mapping[str, str],
) -> str:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite existing W2-Q checkpoint: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    torch.save(
        {
            "state_dict": model.cpu().state_dict(),
            "arm": training["arm"],
            "seed": training["seed"],
            "fold": training["fold"],
            "training": dict(training),
            "input_sha256": dict(input_sha256),
        },
        temporary,
    )
    os.replace(temporary, path)
    return sha256_file(path)


def train_one_model(
    *,
    arm: str,
    seed: int,
    fold: int,
    index_rows: Sequence[Mapping],
    token_records: Mapping[str, Mapping],
    labels_by_sequence: Mapping[str, np.ndarray],
    starts_by_sequence: Mapping[str, np.ndarray],
    assets_by_group: Mapping[str, Mapping[str, np.ndarray]],
    augmented_by_group: Mapping[str, Sequence[tuple[np.ndarray, np.ndarray]]],
    provenance: Mapping[str, str],
    checkpoint_path: Path,
    history_path: Path,
    teacher_checkpoint: Path | None = None,
    clip_grad_norm: float | None = None,
    epochs: int = EPOCHS,
    device: str = "cuda",
) -> dict:
    if arm not in ARMS:
        raise ValueError(f"unregistered W2-Q arm: {arm}")
    if device != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("registered W2-Q model training requires CUDA")
    if seed not in SEEDS or fold not in range(1, 6):
        raise ValueError("W2-Q seed/fold is outside the frozen run grid")
    if clip_grad_norm not in (None, GRADIENT_CLIP_NORM):
        raise ValueError("only the pre-registered 1.0 retry gradient clip is allowed")
    if not 1 <= int(epochs) <= EPOCHS:
        raise ValueError("training may use 1..10 epochs; the registered run fixes 10")
    if arm in ("Q2", "Q3") and teacher_checkpoint is None:
        raise ValueError(f"{arm} requires its same-fold/same-seed Q1 teacher checkpoint")
    if arm not in ("Q2", "Q3") and teacher_checkpoint is not None:
        raise ValueError("only Q2/Q3 consume the Q1 preserve teacher")

    train_rows = [dict(row) for row in index_rows if int(row["fold"]) != fold]
    if not train_rows:
        raise ValueError("W2-Q training fold is empty")
    train_names = sorted(str(row["series"]) for row in train_rows)
    group_by_sequence = {str(row["series"]): str(row["group"]) for row in train_rows}
    train_groups = set(group_by_sequence.values())

    labels = {name: np.asarray(labels_by_sequence[name]) for name in train_names}
    starts = {name: np.asarray(starts_by_sequence[name], dtype=np.int64) for name in train_names}
    token_arrays = {
        name: load_sequence_tokens(token_records[name])
        for name in train_names
    }
    valid_by_sequence = {
        name: p5_reference_valid_mask(starts[name]) for name in train_names
    }
    refs_by_group: dict[str, list[tuple[str, str, int]]] = {}
    for row in train_rows:
        name = str(row["series"])
        group = str(row["group"])
        for window_index in np.flatnonzero(valid_by_sequence[name]):
            refs_by_group.setdefault(group, []).append(("ad", name, int(window_index)))
    for group in sorted(train_groups):
        for augmented_index in range(len(augmented_by_group.get(group, ()))):
            refs_by_group.setdefault(group, []).append(
                ("aug", group, int(augmented_index))
            )
    if set(refs_by_group) != train_groups or any(not values for values in refs_by_group.values()):
        raise ValueError("a frozen training group has no P5 c=0-valid AD window")

    positive_weight = group_equal_positive_weight(
        labels,
        group_by_sequence,
        cap=POS_WEIGHT_CAP,
    )
    train_draws_per_epoch = BATCH_SIZE * len(refs_by_group)
    steps_per_epoch = math.ceil(train_draws_per_epoch / BATCH_SIZE)

    nuisance_key = "w1a_nuisance" if arm == "Q2" else "w1a_benign"
    nuisance_mask_key = (
        "w1a_valid_label_mask"
        if arm == "Q2"
        else "w1a_benign_valid_label_mask"
    )
    nuisance_groups = _pair_asset_groups(
        assets_by_group,
        train_groups,
        required_keys=("w1a_clean", nuisance_key, nuisance_mask_key),
    )
    if arm in ("Q2", "Q3") and not nuisance_groups:
        raise ValueError(f"{arm}: no fold-local W1a nuisance/control groups")
    context_key = "w1bp_q2_cells" if arm == "Q2" else "w1bp_q3_cells"
    context_required = (
        ("w1bp_q2_cells",)
        if arm == "Q2"
        else ("w1bp_baseline", "w1bp_q3_cells")
    )
    context_groups = _pair_asset_groups(
        assets_by_group,
        train_groups,
        required_keys=context_required,
    )
    if arm in ("Q2", "Q3") and not context_groups:
        raise ValueError(f"{arm}: no fold-local W1b' primary context groups")

    seed_training(seed)
    rng_ad = np.random.default_rng(int(seed))
    rng_nuisance = np.random.default_rng(int(seed) + 10_000 + fold)
    rng_context = np.random.default_rng(int(seed) + 20_000 + fold)
    model = create_w2q_model(arm).to(device)
    teacher = None
    teacher_receipt = None
    if teacher_checkpoint is not None:
        teacher_receipt_path = teacher_checkpoint.with_name("Q1.receipt.json")
        if not teacher_receipt_path.is_file():
            raise FileNotFoundError(f"missing same-fold/same-seed Q1 receipt: {teacher_receipt_path}")
        teacher_meta = json.loads(teacher_receipt_path.read_text())
        teacher_sha = sha256_file(teacher_checkpoint)
        if (
            teacher_meta.get("status")
            != ("PASS_TRAINED" if epochs == EPOCHS else "SMOKE_ONLY_NOT_RESULT")
            or teacher_meta.get("arm") != "Q1"
            or int(teacher_meta.get("seed", -1)) != seed
            or int(teacher_meta.get("fold", -1)) != fold
            or teacher_meta.get("checkpoint_sha256") != teacher_sha
        ):
            raise ValueError("Q1 teacher receipt/checkpoint identity or hash mismatch")
        teacher_file = torch.load(teacher_checkpoint, map_location=device, weights_only=False)
        if (
            teacher_file.get("arm") != "Q1"
            or int(teacher_file.get("seed", -1)) != seed
            or int(teacher_file.get("fold", -1)) != fold
        ):
            raise ValueError("Q1 teacher checkpoint is not same-fold/same-seed")
        teacher = create_w2q_model("Q1").to(device)
        teacher.load_state_dict(teacher_file["state_dict"], strict=True)
        teacher.eval()
        teacher_receipt = {
            "path": str(teacher_checkpoint),
            "sha256": teacher_sha,
            "receipt_path": str(teacher_receipt_path),
            "receipt_sha256": sha256_file(teacher_receipt_path),
        }
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    step_history = []
    epoch_losses = []
    model.train()
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(int(epochs)):
        ad_samples, ad_weights, _ = sample_group_epoch(refs_by_group, rng_ad)
        if len(ad_samples) != train_draws_per_epoch:
            raise AssertionError("P5 group sampler returned the wrong epoch draw count")
        sums = {key: 0.0 for key in ("L_AD", "L_nuisance", "L_context", "L_preserve")}
        for step, begin in enumerate(range(0, len(ad_samples), BATCH_SIZE), start=1):
            batch_samples = ad_samples[begin : begin + BATCH_SIZE]
            batch_weights = ad_weights[begin : begin + BATCH_SIZE]
            ad_tokens_np, ad_labels_np = _make_ad_batch(
                batch_samples,
                token_arrays=token_arrays,
                labels_by_sequence=labels,
                starts_by_sequence=starts,
                augmented_by_group=augmented_by_group,
            )
            ad_tokens = _to_device(ad_tokens_np)
            ad_labels = _to_device(ad_labels_np.astype(np.float32))
            point_logits = model(ad_tokens)
            row_ad = p5_soft_bce(
                point_logits,
                ad_labels,
                pos_weight=positive_weight,
            )
            ad_weight_tensor = _to_device(batch_weights)
            loss_ad = torch.sum(row_ad * ad_weight_tensor) * float(steps_per_epoch)
            loss_nuisance = point_logits.new_zeros(())
            loss_context = point_logits.new_zeros(())
            loss_preserve = point_logits.new_zeros(())

            if arm in ("Q2", "Q3"):
                nuisance_pairs = sample_group_pairs(
                    nuisance_groups, rng_nuisance, count=PAIRED_PER_TERM
                )
                clean_np = _pair_batch(
                    nuisance_pairs,
                    assets_by_group=assets_by_group,
                    key="w1a_clean",
                )
                changed_np = _pair_batch(
                    nuisance_pairs,
                    assets_by_group=assets_by_group,
                    key=nuisance_key,
                )
                mask_np = _pair_batch(
                    nuisance_pairs,
                    assets_by_group=assets_by_group,
                    key=nuisance_mask_key,
                ).astype(bool)
                if clean_np.shape != (PAIRED_PER_TERM, 1, 3, 15, 896):
                    raise ValueError("W1a paired token array shape mismatch")
                clean_logits, changed_logits = model(
                    _to_device(np.concatenate((clean_np[:, 0], changed_np[:, 0]), axis=0))
                ).split(PAIRED_PER_TERM, dim=0)
                loss_nuisance = masked_nonincrease_hinge(
                    clean_logits,
                    changed_logits,
                    torch.as_tensor(mask_np[:, 0], dtype=torch.bool, device=device),
                )

                context_pairs = sample_group_pairs(
                    context_groups, rng_context, count=PAIRED_PER_TERM
                )
                if arm == "Q2":
                    context_np = _pair_batch(
                        context_pairs,
                        assets_by_group=assets_by_group,
                        key=context_key,
                    )
                    if context_np.shape != (PAIRED_PER_TERM, 4, 3, 15, 896):
                        raise ValueError("W1b' Q2 four-cell token array shape mismatch")
                    context_logits = model(
                        _to_device(context_np.reshape(-1, 3, 15, 896))
                    ).reshape(PAIRED_PER_TERM, 4, 240)
                    loss_context = context_margin_hinge(context_logits)
                else:
                    baseline_np = _pair_batch(
                        context_pairs,
                        assets_by_group=assets_by_group,
                        key="w1bp_baseline",
                    )
                    benign_np = _pair_batch(
                        context_pairs,
                        assets_by_group=assets_by_group,
                        key="w1bp_q3_cells",
                    )
                    if (
                        baseline_np.shape != (PAIRED_PER_TERM, 4, 3, 15, 896)
                        or benign_np.shape != baseline_np.shape
                    ):
                        raise ValueError("W1b' Q3 benign-pair token array shape mismatch")
                    context_logits = model(
                        _to_device(
                            np.concatenate(
                                (
                                    baseline_np.reshape(-1, 3, 15, 896),
                                    benign_np.reshape(-1, 3, 15, 896),
                                ),
                                axis=0,
                            )
                        )
                    )
                    base_logits, benign_logits = context_logits.split(
                        PAIRED_PER_TERM * 4, dim=0
                    )
                    loss_context = benign_context_nonincrease_hinge(
                        base_logits,
                        benign_logits,
                    )

                with torch.no_grad():
                    teacher_logits = teacher(ad_tokens) if teacher is not None else None
                if teacher_logits is None:
                    raise AssertionError("Q2/Q3 preserve teacher was not loaded")
                loss_preserve = preserve_event_hinge(
                    point_logits,
                    teacher_logits,
                    ad_labels > 0,
                )

            total_loss = (
                LOSS_WEIGHTS["L_AD"] * loss_ad
                + LOSS_WEIGHTS["L_nuisance"] * loss_nuisance
                + LOSS_WEIGHTS["L_context"] * loss_context
                + LOSS_WEIGHTS["L_preserve"] * loss_preserve
            )
            if not torch.isfinite(total_loss):
                raise FloatingPointError(
                    f"nonfinite W2-Q loss arm={arm} fold={fold} seed={seed} epoch={epoch+1}"
                )
            optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            gradient_norm = _gradient_norm(model)
            if not math.isfinite(gradient_norm):
                raise FloatingPointError(
                    f"nonfinite W2-Q gradient norm arm={arm} fold={fold} seed={seed}"
                )
            if clip_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(clip_grad_norm))
            optimizer.step()
            losses = {
                "L_AD": float(loss_ad.detach().item()),
                "L_nuisance": float(loss_nuisance.detach().item()),
                "L_context": float(loss_context.detach().item()),
                "L_preserve": float(loss_preserve.detach().item()),
            }
            for key, value in losses.items():
                sums[key] += value
            step_history.append(
                {
                    "epoch": epoch + 1,
                    "step": step,
                    **losses,
                    "total_loss": float(total_loss.detach().item()),
                    "gradient_norm": gradient_norm,
                    "gradient_clip_norm": clip_grad_norm,
                }
            )
            if step % MEMMAP_ADVISE_EVERY_STEPS == 0:
                _advise_memmaps_away(token_arrays, labels, starts)
        _advise_memmaps_away(token_arrays, labels, starts)
        epoch_losses.append(
            {
                key: value / steps_per_epoch
                for key, value in sums.items()
            }
        )
        print(
            f"W2-Q arm={arm} fold={fold} seed={seed} "
            f"epoch={epoch+1}/{EPOCHS} losses={epoch_losses[-1]}",
            flush=True,
        )
    if teacher is not None:
        del teacher
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    memory = {
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
    }
    training = {
        "status": "PASS_TRAINED" if epochs == EPOCHS else "SMOKE_ONLY_NOT_RESULT",
        "agent": "S6_W2Q",
        "arm": arm,
        "seed": int(seed),
        "fold": int(fold),
        "train_sequences": len(train_names),
        "train_groups": len(train_groups),
        "epochs": int(epochs),
        "batch_size": BATCH_SIZE,
        "steps_per_epoch": int(steps_per_epoch),
        "steps": len(step_history),
        "optimizer": "AdamW",
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "positive_weight": positive_weight,
        "positive_weight_cap": POS_WEIGHT_CAP,
        "positive_weight_source": (
            "P5 group-equal mean natural point-label prevalence; identical shared "
            "synthetic-view pool does not alter the P5 prevalence estimate"
        ),
        "token_memmap_page_release": {
            "method": "mmap.MADV_DONTNEED",
            "every_steps": MEMMAP_ADVISE_EVERY_STEPS,
            "also_at_epoch_end": True,
        },
        "sampling": (
            "P5 256 c=0-valid natural/intervention windows per source group/epoch; "
            "equal group loss mass"
        ),
        "supervised_intervention_pool": (
            "same W1a clean/+6sigma-as-anomaly/benign views and W1b' baseline/Q2/Q3 "
            "views are appended to their source-group AD sampling pool in every arm"
        ),
        "supervised_intervention_views_by_group": {
            group: len(augmented_by_group.get(group, ()))
            for group in sorted(train_groups)
            if augmented_by_group.get(group)
        },
        "valid_window_rule": "sampled-reference non-overlap count > 0 (P5 c=0)",
        "paired_samples_per_term_per_step": PAIRED_PER_TERM,
        "lambda": dict(LOSS_WEIGHTS),
        "context_zone": [104, 136],
        "context_margin_logit": 1.0,
        "teacher": teacher_receipt,
        "gradient_clip_norm": clip_grad_norm,
        "epoch_mean_losses": epoch_losses,
        "training_seconds": float(elapsed),
        "memory": memory,
        "parameter_count": count_parameters(model),
        "cuda_device": torch.cuda.get_device_name(0),
        "token_record_sha256": {
            name: str(token_records[name]["token_sha256"]) for name in train_names
        },
        "starts_sha256": {
            name: str(token_records[name]["starts_sha256"]) for name in train_names
        },
        "label_sha256": {
            name: hashlib.sha256(
                np.ascontiguousarray(labels[name]).view(np.uint8)
            ).hexdigest()
            for name in train_names
        },
        "code_sha256": {
            name: sha256_file(HERE / filename)
            for name, filename in {
                "training": "w2q_training.py",
                "model": "w2q_model.py",
                "losses": "w2q_losses.py",
                "data": "w2q_data.py",
                "store": "w2q_store.py",
            }.items()
        },
        "provenance": dict(provenance),
        "lineage_sha256": EXPECTED_LINEAGE_SHA256,
        "step_history_sha256": _sha256_json({"steps": len(step_history), "rows": step_history}),
    }
    _safe_history_write(history_path, step_history)
    input_hashes = {
        "token_store_receipt_sha256": _sha256_json(
            {name: token_records[name]["token_sha256"] for name in train_names}
        ),
        "teacher_sha256": "" if teacher_receipt is None else teacher_receipt["sha256"],
        "assets_sha256": _sha256_json(
            {
                group: assets_by_group[group].get("_sha256", "")
                for group in sorted(assets_by_group)
                if group in train_groups
            }
        ),
        **dict(provenance),
    }
    checkpoint_sha = _save_checkpoint(
        checkpoint_path,
        model=model,
        training=training,
        input_sha256=input_hashes,
    )
    result = {
        "status": training["status"],
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": checkpoint_sha,
        "history": str(history_path),
        "history_sha256": sha256_file(history_path),
        "training": training,
        "input_sha256": input_hashes,
    }
    return result


__all__ = [
    "BATCH_SIZE",
    "EPOCHS",
    "GRADIENT_CLIP_NORM",
    "PAIRED_PER_TERM",
    "SEEDS",
    "train_one_model",
]
