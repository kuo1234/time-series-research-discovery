#!/usr/bin/env python3
"""Train one S6_ALIGN outer-fold shard and write its metric-free OOF scores."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
W2R_DIR = HERE.parent / "S6_W2R"
for path in (HERE, W2R_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from align_contract import ALIGNMENT_ARMS, NEW_ALIGNMENT_ARMS, W2R_REUSED_ARM_MAP
from align_binding import sha256_file, verify_w2r_reuse_binding
from align_data import AlignmentBatchSource, load_raw_signal_column
from align_inference import predict_alignment_windows
from align_model import count_parameters, create_alignment_model
from align_training import BATCH_SIZE, EPOCHS, SEEDS, train_alignment_arm
from alignment import AlignmentConfig
from run_align_a2_unattended import POLL_SECONDS, _stage7_pilot_busy
from w2r_data import (
    DiskBackedW2RStore,
    assert_rss_limit,
    current_rss_bytes,
    stitch_window_probabilities,
)
from w2r_inference import INFERENCE_BATCH_SIZE
from w2r_model import create_w2r_model
from w2r_preflight import load_label_array
from w2r_selection import slice_pair_selection
from w2r_training import W2RFoldStandardizer, group_equal_positive_weight
from w2r_resources import (
    MAX_GPU_PROCESSES,
    acquire_shared_gpu_slot,
    free_available_gib,
    pause_if_critical,
    pause_if_gpu_budget_exceeded,
    release_shared_gpu_slot,
    wait_for_launch_memory,
)
from run_w2r_train import _manifest_index, _sequence_key, _verify_store

MAX_RSS_GIB = None
MIN_AVAILABLE_GIB = 6
DEFAULT_MEMORY_FRACTION = 0.05
ALIGNMENT_CONFIG = AlignmentConfig()


class _YieldToStage7(Exception):
    """Unwind the fold and release its reservation before waiting."""


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    os.replace(temporary, path)


def _peak_rss_bytes() -> int:
    value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return value if sys.platform == "darwin" else value * 1024


def _copy_receipt_still_matches(receipt_path: Path, feature_store: Path) -> bool:
    try:
        receipt = json.loads(receipt_path.read_text())
        root = feature_store.resolve()
        if (
            receipt.get("status") != "PASS_S6_ALIGN_SOURCE_COPY_SHA256"
            or receipt.get("source") != "kuo:~/HDD/S6_W2R_RUN_20261210"
            or receipt.get("staged_root") != str(root)
            or receipt.get("source_read_only") is not True
        ):
            return False
        rows = receipt.get("files")
        if not isinstance(rows, list) or len(rows) != int(
            receipt.get("file_count", -1)
        ):
            return False
        seen = set()
        for row in rows:
            relative = str(row.get("relative_path", ""))
            candidate = Path(relative)
            if (
                not relative
                or candidate.is_absolute()
                or ".." in candidate.parts
                or relative in seen
                or row.get("source_sha256") != row.get("staged_sha256")
            ):
                return False
            seen.add(relative)
            path = (root / relative).resolve(strict=True)
            if not path.is_relative_to(root) or not path.is_file():
                return False
            stat = path.stat()
            if (
                int(stat.st_size) != int(row.get("bytes", -1))
                or int(stat.st_mtime_ns) != int(row.get("staged_mtime_ns", -1))
            ):
                return False
        return True
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
        return False


def _gpu_pids() -> list[int]:
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    )
    return sorted(
        {int(value.strip()) for value in result.stdout.splitlines() if value.strip()}
    )


def _fit_path(root: Path, fold: int, arm: str, seed: int) -> Path:
    return root / "models" / f"fold_{fold}" / arm / f"seed_{seed}.pt"


def _prediction_path(
    root: Path, fold: int, arm: str, seed: int, sequence: str
) -> Path:
    return (
        root
        / "oof"
        / f"fold_{fold}"
        / arm
        / f"seed_{seed}"
        / f"{_sequence_key(sequence)}.npz"
    )


def _w2r_prediction_path(
    root: Path, fold: int, arm: str, seed: int, sequence: str
) -> Path:
    return (
        root
        / "oof"
        / f"fold_{fold}"
        / arm
        / f"seed_{seed}"
        / f"{_sequence_key(sequence)}.npz"
    )


def _verify_reused_w2r_fit(
    training_root: Path,
    *,
    source_arm: str,
    seed: int,
    fold: int,
    standardizer_state: dict,
) -> dict:
    checkpoint = _fit_path(training_root, fold, source_arm, seed)
    receipt_path = checkpoint.with_suffix(".receipt.json")
    if not checkpoint.is_file() or not receipt_path.is_file():
        raise FileNotFoundError(f"missing frozen W2-R fit: {checkpoint}")
    try:
        receipt = json.loads(receipt_path.read_text())
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if (
            receipt.get("status") != "PASS_TRAINED"
            or receipt.get("arm") != source_arm
            or int(receipt.get("seed", -1)) != seed
            or int(receipt.get("fold", -1)) != fold
            or payload.get("arm") != source_arm
            or int(payload.get("seed", -1)) != seed
            or int(payload.get("fold", -1)) != fold
            or payload.get("standardizer") != standardizer_state
            or not isinstance(payload.get("state_dict"), dict)
            or not payload["state_dict"]
        ):
            raise ValueError(f"W2-R frozen fit identity/scaler failed: {checkpoint}")
        return {
            "arm": source_arm,
            "seed": seed,
            "fold": fold,
            "status": receipt["status"],
            "checkpoint": str(checkpoint.resolve()),
            "checkpoint_sha256": sha256_file(checkpoint),
            "receipt": str(receipt_path.resolve()),
            "receipt_sha256": sha256_file(receipt_path),
            "standardizer_state_sha256": hashlib.sha256(
                json.dumps(
                    standardizer_state,
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                ).encode("utf-8")
            ).hexdigest(),
        }
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"cannot verify frozen W2-R fit {checkpoint}: {exc}") from exc


def _verify_reused_w2r_prediction(
    path: Path,
    *,
    sequence: str,
    fold: int,
    seed: int,
    starts: np.ndarray,
    valid_windows: np.ndarray,
    sequence_length: int,
) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"missing frozen W2-R OOF prediction: {path}")
    try:
        with np.load(path, allow_pickle=False) as saved:
            scores = np.asarray(saved["point_probabilities"])
            if (
                str(saved["sequence"].item()) != sequence
                or int(saved["fold"].item()) != fold
                or int(saved["seed"].item()) != seed
                or not np.array_equal(
                    saved["starts"], np.asarray(starts, dtype=np.int32)
                )
                or not np.array_equal(
                    saved["valid_windows"],
                    np.asarray(valid_windows, dtype=np.uint8),
                )
                or scores.shape != (sequence_length,)
                or not np.isfinite(scores).all()
                or np.any((scores < 0) | (scores > 1))
            ):
                raise ValueError(f"W2-R OOF identity/geometry failed: {path}")
        return {
            "path": str(path.resolve()),
            "sha256": sha256_file(path),
            "sequence": sequence,
            "fold": fold,
            "seed": seed,
        }
    except (OSError, KeyError, ValueError) as exc:
        raise ValueError(f"cannot verify frozen W2-R OOF {path}: {exc}") from exc


def _receipt_matches(
    checkpoint: Path,
    *,
    arm: str,
    seed: int,
    fold: int,
    standardizer_state: dict,
) -> dict | None:
    receipt_path = checkpoint.with_suffix(".receipt.json")
    if not checkpoint.is_file() or not receipt_path.is_file():
        return None
    try:
        receipt = json.loads(receipt_path.read_text())
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if (
            receipt.get("status") != "PASS_TRAINED"
            or receipt.get("arm") != arm
            or int(receipt.get("seed", -1)) != seed
            or int(receipt.get("fold", -1)) != fold
            or payload.get("arm") != arm
            or int(payload.get("seed", -1)) != seed
            or int(payload.get("fold", -1)) != fold
            or payload.get("standardizer") != standardizer_state
            or not isinstance(payload.get("state_dict"), dict)
        ):
            return None
        return receipt
    except (OSError, RuntimeError, ValueError, KeyError, TypeError):
        return None


def _load_checkpoint(
    checkpoint: Path,
    *,
    arm: str,
    seed: int,
    fold: int,
    standardizer_state: dict,
    device: str,
):
    loaded = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = create_alignment_model(arm)
    model.load_state_dict(loaded["state_dict"], strict=True)
    return model.to(device)


def _write_checkpoint(
    checkpoint: Path,
    *,
    model,
    arm: str,
    seed: int,
    fold: int,
    standardizer_state: dict,
) -> None:
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    temporary = checkpoint.with_suffix(f".pt.tmp.{os.getpid()}")
    torch.save(
        {
            "arm": arm,
            "seed": int(seed),
            "fold": int(fold),
            "state_dict": {
                key: value.detach().cpu()
                for key, value in model.state_dict().items()
            },
            "standardizer": standardizer_state,
        },
        temporary,
    )
    os.replace(temporary, checkpoint)


def _valid_prediction(
    path: Path,
    *,
    sequence: str,
    fold: int,
    arm: str,
    seed: int,
    starts: np.ndarray,
    valid_windows: np.ndarray,
    sequence_length: int,
) -> bool:
    if not path.is_file():
        return False
    try:
        with np.load(path, allow_pickle=False) as saved:
            scores = np.asarray(saved["point_probabilities"])
            return (
                str(saved["sequence"].item()) == sequence
                and int(saved["fold"].item()) == fold
                and str(saved["arm"].item()) == arm
                and int(saved["seed"].item()) == seed
                and np.array_equal(
                    saved["starts"], np.asarray(starts, dtype=np.int32)
                )
                and np.array_equal(
                    saved["valid_windows"], np.asarray(valid_windows, dtype=np.uint8)
                )
                and scores.shape == (sequence_length,)
                and np.isfinite(scores).all()
                and np.all((scores >= 0) & (scores <= 1))
            )
    except (OSError, KeyError, ValueError):
        return False


def _write_prediction(
    path: Path,
    *,
    sequence: str,
    fold: int,
    arm: str,
    seed: int,
    starts: np.ndarray,
    valid_windows: np.ndarray,
    point_probabilities: np.ndarray,
    inference_receipt: dict,
    attention: np.ndarray | None,
) -> None:
    scores = np.asarray(point_probabilities, dtype=np.float32)
    if (
        scores.ndim != 1
        or not len(scores)
        or not np.isfinite(scores).all()
        or np.any((scores < 0) | (scores > 1))
    ):
        raise ValueError(f"{sequence}: OOF score must cover all points finitely")
    payload = {
        "sequence": np.asarray(sequence),
        "fold": np.asarray(fold, dtype=np.int8),
        "arm": np.asarray(arm),
        "seed": np.asarray(seed, dtype=np.int64),
        "starts": np.asarray(starts, dtype=np.int32),
        "valid_windows": np.asarray(valid_windows, dtype=np.uint8),
        "point_probabilities": scores,
        "alignment_fallback_entries": np.asarray(
            inference_receipt["alignment_fallback_entries"], dtype=np.int64
        ),
        "alignment_valid_entries": np.asarray(
            inference_receipt["alignment_valid_entries"], dtype=np.int64
        ),
        "alignment_no_control_candidate_entries": np.asarray(
            inference_receipt["alignment_no_control_candidate_entries"],
            dtype=np.int64,
        ),
        "alignment_fallback_fraction": np.asarray(
            inference_receipt["alignment_fallback_fraction"], dtype=np.float32
        ),
        "alignment_estimated_entries": np.asarray(
            inference_receipt["alignment_estimated_entries"], dtype=np.int64
        ),
        "alignment_valid_lag_entries": np.asarray(
            inference_receipt["alignment_valid_lag_entries"], dtype=np.int64
        ),
        "alignment_clipped_entries": np.asarray(
            inference_receipt["alignment_clipped_entries"], dtype=np.int64
        ),
        "alignment_clipping_fraction": np.asarray(
            inference_receipt["alignment_clipping_fraction"], dtype=np.float32
        ),
        "alignment_band_overlap_comparable_entries": np.asarray(
            inference_receipt["alignment_band_overlap_comparable_entries"],
            dtype=np.int64,
        ),
        "alignment_band_overlap_entries": np.asarray(
            inference_receipt["alignment_band_overlap_entries"], dtype=np.int64
        ),
        "alignment_band_overlap_intersection_candidates": np.asarray(
            inference_receipt[
                "alignment_band_overlap_intersection_candidates"
            ],
            dtype=np.int64,
        ),
        "alignment_band_overlap_union_candidates": np.asarray(
            inference_receipt["alignment_band_overlap_union_candidates"],
            dtype=np.int64,
        ),
        "alignment_band_overlap_no_control_entries": np.asarray(
            inference_receipt["alignment_band_overlap_no_control_entries"],
            dtype=np.int64,
        ),
        "alignment_candidate_band_overlap_fraction": np.asarray(
            inference_receipt["alignment_candidate_band_overlap_fraction"],
            dtype=np.float32,
        ),
        "alignment_candidate_band_mean_jaccard": np.asarray(
            inference_receipt["alignment_candidate_band_mean_jaccard"],
            dtype=np.float32,
        ),
        "alignment_candidate_band_pooled_jaccard": np.asarray(
            inference_receipt["alignment_candidate_band_pooled_jaccard"],
            dtype=np.float32,
        ),
        "alignment_candidate_band_intersection_fraction": np.asarray(
            inference_receipt[
                "alignment_candidate_band_intersection_fraction"
            ],
            dtype=np.float32,
        ),
        "selected_patch_same_as_global_entries": np.asarray(
            inference_receipt["selected_patch_same_as_global_entries"],
            dtype=np.int64,
        ),
        "selected_patch_same_as_global_fraction": np.asarray(
            inference_receipt["selected_patch_same_as_global_fraction"],
            dtype=np.float32,
        ),
        "alignment_shift_column_counts_json": np.asarray(
            json.dumps(
                inference_receipt["alignment_shift_column_counts"],
                sort_keys=True,
            )
        ),
        "alignment_all_lag_column_counts_json": np.asarray(
            json.dumps(
                inference_receipt["alignment_all_lag_column_counts"],
                sort_keys=True,
            )
        ),
        "alignment_valid_lag_column_counts_json": np.asarray(
            json.dumps(
                inference_receipt["alignment_valid_lag_column_counts"],
                sort_keys=True,
            )
        ),
    }
    if attention is not None:
        weights = np.asarray(attention, dtype=np.float32)
        if weights.ndim != 3 or weights.shape[1:] != (225, 8):
            raise ValueError("ALIGN inference returned malformed pair attention")
        entropy = -np.sum(
            np.where(
                weights > 0,
                weights * np.log(np.maximum(weights, 1e-30)),
                0.0,
            ),
            axis=-1,
        )
        payload["attention_rank_mass"] = weights.mean(
            axis=(0, 1), dtype=np.float64
        ).astype(np.float32)
        payload["attention_entropy_mean"] = np.asarray(
            float(entropy.mean()), dtype=np.float32
        )
        payload["attention_nonzero_fraction"] = np.asarray(
            float(np.mean(weights > 0)), dtype=np.float32
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".npz.tmp.{os.getpid()}")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **payload)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _validate_pool(pool: pd.DataFrame) -> None:
    required = {
        "series",
        "group",
        "stratum",
        "fold",
        "sequence_index",
        "n_windows",
        "label_path",
        "T",
    }
    if not required.issubset(pool.columns):
        raise ValueError(f"P5 manifest lacks {sorted(required - set(pool.columns))}")
    if (
        len(pool) != 511
        or pool.series.astype(str).nunique() != 511
        or pool.group.astype(str).nunique() != 381
        or pool.stratum.astype(str).isna().any()
        or set(pool.fold.astype(int)) != {1, 2, 3, 4, 5}
    ):
        raise ValueError("ALIGN requires the frozen 511-sequence/381-group pool")


def _predict_sequence(
    *,
    model,
    arm: str,
    feature,
    sequence_length: int,
    scaler: W2RFoldStandardizer,
    raw_signal: np.ndarray | None,
    device: str,
) -> tuple[np.ndarray, dict, np.ndarray | None]:
    valid_indices = np.flatnonzero(feature.valid_windows)
    if not len(valid_indices):
        raise ValueError(f"{feature.sequence}: no valid OOF windows")
    selection = slice_pair_selection(
        feature.selection, valid_indices, validate_source=False
    )
    scaled_e = scaler.transform(feature.e_features, feature.valid_windows)
    result = predict_alignment_windows(
        model,
        feature.query_tokens[valid_indices],
        scaled_e[valid_indices],
        selection,
        feature.reference_tokens,
        feature.starts[valid_indices],
        raw_signal,
        reference_window_indices=feature.reference_window_indices,
        config=ALIGNMENT_CONFIG,
        device=device,
    )
    windows = np.full((len(feature.starts), 240), np.nan, dtype=np.float32)
    windows[valid_indices] = result["window_probabilities"]
    points = stitch_window_probabilities(
        windows,
        feature.starts,
        sequence_length,
        feature.valid_windows,
    )
    return points, result, result.get("pair_attention")


def _run_fold_reserved(
    *,
    fold: int,
    pool_manifest: Path,
    feature_store: Path,
    data_dir: Path,
    output_root: Path,
    w2r_training_root: Path,
    device: str,
    memory_fraction: float,
    central_ledger: Path,
) -> dict:
    if fold not in (1, 2, 3, 4, 5):
        raise ValueError("fold must be one of the frozen five folds")
    if device != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("formal S6_ALIGN training requires the registered CUDA host")
    if not 0.0 < memory_fraction <= 0.25:
        raise ValueError("S6_ALIGN GPU memory fraction must be in (0,0.25]")
    pause_if_critical()
    if free_available_gib() < MIN_AVAILABLE_GIB:
        raise MemoryError("available host memory is below the launch floor")
    pids_before = _gpu_pids()
    if len(pids_before) > MAX_GPU_PROCESSES:
        raise RuntimeError(f"GPU process cap blocks this fold: {pids_before}")
    torch.cuda.set_per_process_memory_fraction(float(memory_fraction), 0)
    torch.set_num_threads(max(1, int(os.environ.get("S6_ALIGN_TORCH_THREADS", "1"))))

    pool, metadata = _manifest_index(pool_manifest)
    _validate_pool(pool)
    store = DiskBackedW2RStore(feature_store, max_rss_gib=MAX_RSS_GIB)
    _verify_store(store, pool)
    if str(store.index.get("token_dtype")) != "float16":
        raise ValueError(
            "S6_ALIGN requires the verified W2-R fp16 token store; "
            f"found {store.index.get('token_dtype')}"
        )
    fold_index = json.loads(
        (feature_store / "folds" / f"fold_{fold}.json").read_text()
    )
    train_names = [str(value) for value in fold_index["training_sequences"]]
    heldout_names = [str(value) for value in fold_index["heldout_sequences"]]
    if (
        not train_names
        or not heldout_names
        or any(int(metadata[name]["fold"]) == fold for name in train_names)
        or any(int(metadata[name]["fold"]) != fold for name in heldout_names)
    ):
        raise ValueError("W2-R fold index contradicts the frozen P5 manifest")
    train_features = store.load_fold(fold, "training", load_pcw_state=False)
    heldout_features = store.load_fold(fold, "heldout", load_pcw_state=False)
    if set(train_features) != set(train_names) or set(heldout_features) != set(
        heldout_names
    ):
        raise ValueError("fold feature inventory differs from the frozen index")

    train_labels = {
        name: np.asarray(
            load_label_array(str(metadata[name]["label_path"])), dtype=np.uint8
        )
        for name in train_names
    }
    for name, labels in train_labels.items():
        if len(labels) != int(metadata[name]["T"]):
            raise ValueError(f"{name}: training label length differs from P5 manifest")
    train_groups = store.group_map(train_names)
    standardizer = W2RFoldStandardizer().fit(
        [train_features[name].e_features for name in train_names],
        [train_features[name].valid_windows for name in train_names],
        [train_groups[name] for name in train_names],
    )
    standardizer_state = standardizer.state_dict()
    pos_weight = group_equal_positive_weight(train_labels, train_groups)
    sequence_indices = {
        str(row.series): int(row.sequence_index)
        for row in pool.itertuples(index=False)
    }
    if len(set(sequence_indices.values())) != len(sequence_indices):
        raise ValueError("frozen P5 sequence indices must be unique")

    # Raw Data is read only for the two alignment arms. It is never merged with
    # labels; the loader explicitly selects the CSV Data column only.
    raw_names = sorted(set(train_names) | set(heldout_names))
    raw_by_sequence = {
        name: load_raw_signal_column(
            data_dir,
            name,
            expected_length=int(metadata[name]["T"]),
            crop=bool(metadata[name]["crop"]),
        )
        for name in raw_names
    }
    token_offsets = {
        name: int(store.records[name]["window_offset"])
        for name in set(train_names) | set(heldout_names)
    }

    counts = {
        arm: count_parameters(create_alignment_model(arm))
        for arm in ALIGNMENT_ARMS
    }
    expected_count = count_parameters(create_w2r_model("C"))
    if len(set(counts.values())) != 1 or next(iter(counts.values())) != expected_count:
        raise AssertionError(
            f"S6_ALIGN arm parameter counts diverge from W2-R: {counts}"
        )

    reused_fit_receipts = []
    reused_oof_receipts = []
    reused_oof_count = 0
    for _align_arm, source_arm in W2R_REUSED_ARM_MAP.items():
        for seed in SEEDS:
            reused_fit_receipts.append(
                _verify_reused_w2r_fit(
                    w2r_training_root,
                    source_arm=source_arm,
                    seed=seed,
                    fold=fold,
                    standardizer_state=standardizer_state,
                )
            )
            for name in heldout_names:
                feature = heldout_features[name]
                prediction_receipt = _verify_reused_w2r_prediction(
                    _w2r_prediction_path(
                        w2r_training_root, fold, source_arm, seed, name
                    ),
                    sequence=name,
                    fold=fold,
                    seed=seed,
                    starts=feature.starts,
                    valid_windows=feature.valid_windows,
                    sequence_length=int(metadata[name]["T"]),
                )
                reused_oof_receipts.append(
                    {
                        "align_arm": _align_arm,
                        "source_arm": source_arm,
                        **prediction_receipt,
                    }
                )
                reused_oof_count += 1

    started = time.perf_counter()
    fit_receipts = []
    prediction_count = 0
    for arm in NEW_ALIGNMENT_ARMS:
        arm_raw = (
            {name: raw_by_sequence[name] for name in train_names}
            if arm in ("C-align", "C-misalign")
            else {}
        )
        source = AlignmentBatchSource(
            train_features,
            train_labels,
            train_groups,
            arm_raw,
            arm,
            alignment_config=ALIGNMENT_CONFIG,
            standardizer=standardizer,
            max_rss_gib=MAX_RSS_GIB,
            token_bank=store.maps["tokens"],
            token_window_offsets={
                name: token_offsets[name] for name in train_names
            },
        )
        batches_by_seed = {seed: source.batches_for_seed(seed) for seed in SEEDS}
        steps_per_epoch = len(source.samples_by_group)
        if steps_per_epoch < 1:
            raise ValueError(f"fold {fold}/{arm}: training fold has no groups")

        for seed in SEEDS:
            checkpoint = _fit_path(output_root, fold, arm, seed)
            checkpoint_receipt = checkpoint.with_suffix(".receipt.json")
            training_receipt = _receipt_matches(
                checkpoint,
                arm=arm,
                seed=seed,
                fold=fold,
                standardizer_state=standardizer_state,
            )
            if training_receipt is None and (checkpoint.exists() or checkpoint_receipt.exists()):
                raise ValueError(f"refusing to overwrite invalid checkpoint pair {checkpoint}")
            while True:
                snapshot = pause_if_gpu_budget_exceeded(central_ledger)
                if blockers := _stage7_pilot_busy(snapshot["gpu_pids"]):
                    raise _YieldToStage7(blockers)
                if free_available_gib() >= MIN_AVAILABLE_GIB:
                    break
                wait_for_launch_memory(minimum_gib=MIN_AVAILABLE_GIB)
            fit_seconds = 0.0
            if training_receipt is None:
                print(
                    json.dumps(
                        {
                            "event": "fit_start",
                            "fold": fold,
                            "arm": arm,
                            "seed": seed,
                            "epochs": EPOCHS,
                            "steps_per_epoch": steps_per_epoch,
                            "optimizer_steps_total": steps_per_epoch * EPOCHS,
                            "microbatch_size": 16,
                            "effective_batch_size": BATCH_SIZE,
                            "gradient_accumulation_microbatches": BATCH_SIZE // 16,
                            "token_storage_dtype": str(store.index["token_dtype"]),
                            "time_unix": time.time(),
                        },
                        sort_keys=True,
                    ),
                    flush=True,
                )

                def report_step(progress: dict) -> None:
                    if device == "cuda":
                        progress = {
                            **progress,
                            "cuda_allocated_bytes": int(
                                torch.cuda.memory_allocated(device)
                            ),
                            "cuda_peak_reserved_bytes": int(
                                torch.cuda.max_memory_reserved(device)
                            ),
                            "cuda_total_memory_bytes": int(
                                torch.cuda.get_device_properties(device).total_memory
                            ),
                        }
                    print(
                        json.dumps(
                            {
                                **progress,
                                "fold": fold,
                                "arm": arm,
                                "seed": seed,
                                "time_unix": time.time(),
                            },
                            sort_keys=True,
                            allow_nan=False,
                        ),
                        flush=True,
                    )

                if device == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                fit_started = time.perf_counter()
                model, raw_training_receipt = train_alignment_arm(
                    arm,
                    seed,
                    batches_by_seed[seed],
                    pos_weight=pos_weight,
                    device=device,
                    progress_callback=report_step,
                )
                fit_seconds = time.perf_counter() - fit_started
                _write_checkpoint(
                    checkpoint,
                    model=model,
                    arm=arm,
                    seed=seed,
                    fold=fold,
                    standardizer_state=standardizer_state,
                )
                training_receipt = {
                    **raw_training_receipt,
                    "fold": fold,
                    "train_group_count": len(source.samples_by_group),
                    "train_sequence_count": len(train_names),
                    "optimizer_steps": steps_per_epoch * EPOCHS,
                    "microbatch_size": 16,
                    "effective_batch_size": BATCH_SIZE,
                    "gradient_accumulation_microbatches": BATCH_SIZE // 16,
                    "fit_wall_seconds": float(fit_seconds),
                    "parameter_count": counts[arm],
                    "token_storage_dtype": str(store.index["token_dtype"]),
                    "standardizer": standardizer_state,
                    "gpu_memory_fraction": float(memory_fraction),
                    "process_peak_rss_bytes": _peak_rss_bytes(),
                    "process_current_rss_bytes": current_rss_bytes(),
                    "training_alignment_diagnostics": source.alignment_receipt(),
                }
                _atomic_json(checkpoint_receipt, training_receipt)
            else:
                model = _load_checkpoint(
                    checkpoint,
                    arm=arm,
                    seed=seed,
                    fold=fold,
                    standardizer_state=standardizer_state,
                    device=device,
                )
                print(json.dumps({"event": "checkpoint_reused", "checkpoint": str(checkpoint)}), flush=True)

            fit_predictions = 0
            for name in heldout_names:
                feature = heldout_features[name]
                path = _prediction_path(output_root, fold, arm, seed, name)
                if _valid_prediction(
                    path,
                    sequence=name,
                    fold=fold,
                    arm=arm,
                    seed=seed,
                    starts=feature.starts,
                    valid_windows=feature.valid_windows,
                    sequence_length=int(metadata[name]["T"]),
                ):
                    fit_predictions += 1
                    continue
                if path.exists():
                    raise ValueError(f"refusing to overwrite invalid OOF file {path}")
                raw = (
                    raw_by_sequence[name]
                    if arm in ("C-align", "C-misalign")
                    else None
                )
                points, inference_receipt, attention = _predict_sequence(
                    model=model,
                    arm=arm,
                    feature=feature,
                    sequence_length=int(metadata[name]["T"]),
                    scaler=standardizer,
                    raw_signal=raw,
                    device=device,
                )
                _write_prediction(
                    path,
                    sequence=name,
                    fold=fold,
                    arm=arm,
                    seed=seed,
                    starts=feature.starts,
                    valid_windows=feature.valid_windows,
                    point_probabilities=points,
                    inference_receipt=inference_receipt,
                    attention=attention,
                )
                fit_predictions += 1
                prediction_count += 1
            if fit_predictions != len(heldout_names):
                raise AssertionError("OOF prediction count does not cover held-out fold")
            fit_receipts.append(
                {
                    "arm": arm,
                    "seed": seed,
                    "fit_status": training_receipt["status"],
                    "optimizer_steps": int(training_receipt["optimizer_steps"]),
                    "fit_wall_seconds": float(
                        training_receipt.get("fit_wall_seconds", 0.0)
                    ),
                    "heldout_sequence_predictions": fit_predictions,
                    "parameter_count": counts[arm],
                    "training_alignment_diagnostics": training_receipt.get(
                        "training_alignment_diagnostics",
                        source.alignment_receipt(),
                    ),
                }
            )
            _atomic_json(
                output_root / f"fold_{fold}" / "fold_receipt.json",
                {
                    "status": "RUNNING",
                    "fold": fold,
                    "executed_arms": list(NEW_ALIGNMENT_ARMS),
                    "completed_fits": fit_receipts,
                    "new_oof_predictions_written": prediction_count,
                    "updated_unix": time.time(),
                },
            )
            del model
            gc.collect()

    elapsed = time.perf_counter() - started
    receipt = {
        "status": "PASS_FOLD_TRAINING_AND_OOF",
        "fold": fold,
        "train_sequence_count": len(train_names),
        "train_group_count": len(set(train_groups.values())),
        "heldout_sequence_count": len(heldout_names),
        "arm_count": len(NEW_ALIGNMENT_ARMS),
        "seed_count": len(SEEDS),
        "fit_count": len(NEW_ALIGNMENT_ARMS) * len(SEEDS),
        "executed_arms": list(NEW_ALIGNMENT_ARMS),
        "reused_w2r_arms": W2R_REUSED_ARM_MAP,
        "reused_w2r_fit_count": len(reused_fit_receipts),
        "reused_w2r_oof_prediction_count": reused_oof_count,
        "reused_w2r_fits": reused_fit_receipts,
        "reused_w2r_oof_predictions": reused_oof_receipts,
        "seeds": list(SEEDS),
        "optimizer_steps_per_fit": steps_per_epoch * EPOCHS,
        "parameter_count_by_arm": counts,
        "token_storage_dtype": str(store.index["token_dtype"]),
        "new_oof_predictions_written": prediction_count,
        "elapsed_wall_seconds": float(elapsed),
        "device": device,
        "gpu_memory_fraction": float(memory_fraction),
        "active_gpu_pids_at_start": pids_before,
        "active_gpu_pids_at_end": _gpu_pids(),
        "available_free_gib_at_fold_end": float(free_available_gib()),
        "process_peak_rss_bytes": _peak_rss_bytes(),
        "process_current_rss_bytes": current_rss_bytes(),
        "fits": fit_receipts,
        "data_selection": "shared W2-R C selection/cache; no refiltering",
        "raw_signal_reads": "Data column only; no labels passed to matcher",
        "metric_or_label_reads_during_inference": 0,
    }
    _atomic_json(output_root / f"fold_{fold}" / "fold_receipt.json", receipt)
    return receipt


def run_fold(
    *,
    fold: int,
    pool_manifest: Path,
    feature_store: Path,
    data_dir: Path,
    output_root: Path,
    w2r_training_root: Path,
    device: str,
    memory_fraction: float,
    central_ledger: Path,
    preflight_receipt: Path,
) -> dict:
    if device != "cuda":
        raise RuntimeError("natural-data S6_ALIGN runs are CUDA-only")
    resolved_output = output_root.resolve()
    resolved_store = feature_store.resolve()
    resolved_w2r_training = w2r_training_root.resolve()
    approved_w2r_training = (
        Path.home() / "HDD" / "S6_W2R_RUN_20261210" / "training"
    ).resolve()
    if resolved_w2r_training != approved_w2r_training:
        raise ValueError(
            "ALIGN may read W2-R fits only from the approved Kuo training root"
        )
    resolved_w2r_source = resolved_w2r_training.parent
    if (
        "S6_W2R" in resolved_output.parts
        or resolved_output == resolved_store
        or resolved_output.is_relative_to(resolved_store)
        or resolved_store.is_relative_to(resolved_output)
        or resolved_output == resolved_w2r_training
        or resolved_output.is_relative_to(resolved_w2r_training)
        or resolved_w2r_training.is_relative_to(resolved_output)
        or resolved_output.is_relative_to(resolved_w2r_source)
        or resolved_w2r_source.is_relative_to(resolved_output)
    ):
        raise ValueError(
            "ALIGN outputs must be separate from the W2-R store and training root"
        )
    preflight = json.loads(preflight_receipt.read_text())
    preflight_inputs = preflight.get("inputs", {})
    copy_receipt_path = Path(str(preflight_inputs.get("copy_receipt", "")))
    w2r_supervisor_path = resolved_w2r_training.parent / "train_supervisor.json"
    if (
        preflight.get("status") != "PASS_S6_ALIGN_PILOT_PREFLIGHT"
        or preflight.get("training_started") is not False
        or preflight_inputs.get("pool_manifest") != str(pool_manifest.resolve())
        or preflight_inputs.get("pool_manifest_sha256")
        != hashlib.sha256(pool_manifest.read_bytes()).hexdigest()
        or preflight_inputs.get("feature_store") != str(resolved_store)
        or preflight_inputs.get("w2r_training_root")
        != str(resolved_w2r_training)
        or not w2r_supervisor_path.is_file()
        or preflight_inputs.get("w2r_supervisor")
        != str(w2r_supervisor_path)
        or preflight_inputs.get("w2r_supervisor_sha256")
        != hashlib.sha256(w2r_supervisor_path.read_bytes()).hexdigest()
        or preflight.get("token_store", {}).get("index_sha256")
        != hashlib.sha256((resolved_store / "index.json").read_bytes()).hexdigest()
        or preflight_inputs.get("data_dir") != str(data_dir.resolve())
        or not copy_receipt_path.is_file()
        or preflight_inputs.get("copy_receipt_sha256")
        != hashlib.sha256(copy_receipt_path.read_bytes()).hexdigest()
        or not _copy_receipt_still_matches(copy_receipt_path, resolved_store)
    ):
        raise ValueError("S6_ALIGN requires a current, matching pilot preflight receipt")
    reuse_binding = preflight.get("w2r_reuse_binding")
    if (
        not isinstance(reuse_binding, dict)
        or preflight.get("w2r_reuse_binding_sha256")
        != reuse_binding.get("binding_sha256")
        or preflight_inputs.get("metric_lab")
        != reuse_binding.get("evaluator", {}).get("lab_path")
        or preflight_inputs.get("metric_vendor")
        != reuse_binding.get("evaluator", {}).get("vendor_root")
    ):
        raise ValueError("S6_ALIGN preflight lacks its immutable W2-R reuse binding")
    binding_verification = verify_w2r_reuse_binding(reuse_binding)
    if not central_ledger.is_file():
        raise FileNotFoundError(
            f"shared GPU ledger is required for safe scheduling: {central_ledger}"
        )
    run_id = f"s6-align-fold-{fold}-pid-{os.getpid()}-{time.time_ns()}"
    if blockers := _stage7_pilot_busy():
        raise _YieldToStage7(blockers)
    lock_dir, reservation = acquire_shared_gpu_slot(
        central_ledger,
        run_id=run_id,
        requested_fraction=float(memory_fraction),
        wait=True,
    )
    try:
        result = _run_fold_reserved(
            fold=fold,
            pool_manifest=pool_manifest,
            feature_store=feature_store,
            data_dir=data_dir,
            output_root=output_root,
            w2r_training_root=w2r_training_root,
            device=device,
            memory_fraction=float(memory_fraction),
            central_ledger=central_ledger,
        )
        result["w2r_reuse_binding_sha256"] = reuse_binding["binding_sha256"]
        result["w2r_reuse_binding_verification"] = binding_verification
        result["gpu_slot_reservation"] = {
            "slot": reservation["reservation_slot"],
            "fraction": reservation["reservation_fraction"],
            "resource_snapshot_at_acquire": reservation,
            "central_ledger": str(central_ledger.resolve()),
        }
        _atomic_json(output_root / f"fold_{fold}" / "fold_receipt.json", result)
        return result
    finally:
        release_shared_gpu_slot(lock_dir, run_id=run_id)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--pool-manifest", type=Path, required=True)
    parser.add_argument("--feature-store", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--w2r-training-root", type=Path, required=True)
    parser.add_argument("--central-ledger", type=Path, required=True)
    parser.add_argument("--preflight-receipt", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument(
        "--memory-fraction", type=float, default=DEFAULT_MEMORY_FRACTION
    )
    args = parser.parse_args()
    while True:
        try:
            result = run_fold(**vars(args))
            break
        except _YieldToStage7 as exc:
            print(f"Released fold for Stage 7: {exc}", flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        while _stage7_pilot_busy():
            time.sleep(POLL_SECONDS)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
