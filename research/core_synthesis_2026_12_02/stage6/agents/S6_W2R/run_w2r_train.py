#!/usr/bin/env python3
"""Run one frozen outer-fold W2-R shard for a selected W2-A1 fit phase."""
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

from w2r_analysis import DEFERRED_ARMS, NATURAL_GROUP_COUNT
from w2r_data import (
    DiskBackedW2RStore,
    W2RBatchSource,
    assert_rss_limit,
    current_rss_bytes,
)
from w2r_inference import predict_sequence
from w2r_model import ARM_NAMES, PRIMARY_TRAINING_ARMS
from w2r_preflight import load_label_array
from w2r_training import (
    BATCH_SIZE,
    EPOCHS,
    MICROBATCH_SIZE,
    SEEDS,
    W2RFoldStandardizer,
    group_equal_positive_weight,
    train_one_arm,
)
from w2r_resources import (
    MAX_GPU_PROCESSES as RESOURCE_GPU_PROCESS_LIMIT,
    acquire_shared_gpu_slot,
    free_available_gib,
    pause_if_critical,
    pause_if_gpu_budget_exceeded,
    release_shared_gpu_slot,
)

MAX_RSS_GIB = None
MIN_AVAILABLE_GIB = 6
MAX_GPU_PROCESSES = RESOURCE_GPU_PROCESS_LIMIT
SLOT_MEMORY_FRACTION = 0.05


def _available_gib() -> float:
    return float(free_available_gib())


def _peak_rss_bytes() -> int:
    value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return value * 1024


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
    )
    return sorted({int(value.strip()) for value in result.stdout.splitlines() if value.strip()})


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    os.replace(temporary, path)


def _sequence_key(name: str) -> str:
    return hashlib.sha256(str(name).encode("utf-8")).hexdigest()[:24]


def _manifest_index(path: Path) -> tuple[pd.DataFrame, dict[str, dict]]:
    pool = pd.read_csv(path, dtype={"series": str, "group": str})
    required = {
        "series",
        "group",
        "fold",
        "sequence_index",
        "n_windows",
        "label_path",
        "T",
    }
    if not required.issubset(pool.columns):
        raise ValueError(f"P5 pool manifest lacks {sorted(required - set(pool.columns))}")
    if (
        len(pool) != 511
        or pool.series.astype(str).nunique() != 511
        or pool.group.astype(str).nunique() != NATURAL_GROUP_COUNT
    ):
        raise ValueError("training requires the exact frozen 511-sequence/381-group pool")
    rows = {
        str(row.series): row._asdict()
        for row in pool.itertuples(index=False)
    }
    return pool, rows


def _verify_store(store: DiskBackedW2RStore, pool: pd.DataFrame) -> None:
    index = store.index
    token_dtype = str(index.get("token_dtype"))
    expected_status = {
        "float32": "PASS_FLOAT32_MEMMAP_STORE",
        "float16": "PASS_FLOAT16_MEMMAP_STORE",
    }.get(token_dtype)
    if (
        index.get("sequence_count") != 511
        or index.get("total_windows") != int(pool.n_windows.astype(int).sum())
        or expected_status is None
        or index.get("status") != expected_status
    ):
        raise ValueError("W2-R token feature-store receipt does not match frozen pool")
    for row in pool.itertuples(index=False):
        name = str(row.series)
        if name not in store.records:
            raise ValueError(f"{name}: frozen sequence missing from W2-R feature store")
        receipt = store.records[name]
        if (
            str(receipt.get("group")) != str(row.group)
            or int(receipt.get("fold")) != int(row.fold)
            or int(receipt.get("window_count")) != int(row.n_windows)
            or not receipt.get("pcw_state_file")
        ):
            raise ValueError(f"{name}: W2-R feature-store receipt mismatch")


def _score_path(root: Path, fold: int, arm: str, seed: int, sequence: str) -> Path:
    return (
        root
        / "oof"
        / f"fold_{fold}"
        / arm
        / f"seed_{seed}"
        / f"{_sequence_key(sequence)}.npz"
    )


def _write_prediction(path: Path, result: dict, feature, fold: int, seed: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".npz.tmp")
    point_probabilities = np.asarray(
        result["point_probabilities"], dtype=np.float32
    )
    if (
        point_probabilities.ndim != 1
        or not len(point_probabilities)
        or not np.isfinite(point_probabilities).all()
        or np.any((point_probabilities < 0) | (point_probabilities > 1))
    ):
        raise ValueError(
            f"{feature.sequence}: OOF point predictions must cover every point"
        )
    payload = {
        "sequence": np.asarray(feature.sequence),
        "fold": np.asarray(fold, dtype=np.int8),
        "seed": np.asarray(seed, dtype=np.int64),
        "starts": np.asarray(feature.starts, dtype=np.int32),
        "point_probabilities": point_probabilities,
        "valid_windows": np.asarray(feature.valid_windows, dtype=np.uint8),
    }
    attention = result.get("pair_attention")
    if attention is not None:
        weights = np.asarray(attention, dtype=np.float32)
        if (
            weights.ndim != 3
            or weights.shape[1:] != (225, 8)
            or not np.isfinite(weights).all()
        ):
            raise ValueError("W2-R inference returned malformed pair-attention rows")
        entropy = -np.sum(
            np.where(weights > 0, weights * np.log(np.maximum(weights, 1e-30)), 0.0),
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
    with temporary.open("wb") as stream:
        np.savez(stream, **payload)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _valid_prediction(
    path: Path,
    sequence: str,
    fold: int,
    seed: int,
    sequence_length: int,
    expected_starts: np.ndarray,
) -> bool:
    if not path.is_file():
        return False
    try:
        with np.load(path, allow_pickle=False) as saved:
            scores = saved["point_probabilities"]
            return (
                str(saved["sequence"].item()) == sequence
                and int(saved["fold"].item()) == fold
                and int(saved["seed"].item()) == seed
                and scores.shape == (sequence_length,)
                and np.isfinite(scores).all()
                and np.all((scores >= 0) & (scores <= 1))
                and np.array_equal(
                    saved["starts"], np.asarray(expected_starts, dtype=np.int32)
                )
            )
    except (OSError, KeyError, ValueError):
        return False


def _load_checkpoint(path: Path, arm: str, seed: int, fold: int) -> dict | None:
    receipt_path = path.with_suffix(".receipt.json")
    if not path.is_file() or not receipt_path.is_file():
        return None
    try:
        receipt = json.loads(receipt_path.read_text())
        if (
            receipt.get("status") != "PASS_TRAINED"
            or receipt.get("arm") != arm
            or int(receipt.get("seed", -1)) != seed
            or int(receipt.get("fold", -1)) != fold
        ):
            return None
        loaded = torch.load(path, map_location="cpu", weights_only=True)
        if (
            loaded.get("arm") != arm
            or int(loaded.get("seed", -1)) != seed
            or int(loaded.get("fold", -1)) != fold
            or not isinstance(loaded.get("state_dict"), dict)
        ):
            return None
        return receipt
    except (OSError, RuntimeError, ValueError, KeyError, TypeError):
        return None


def _checkpoint_path(root: Path, fold: int, arm: str, seed: int) -> Path:
    return root / "models" / f"fold_{fold}" / arm / f"seed_{seed}.pt"


def _load_model(checkpoint: Path, arm: str, device: torch.device):
    from w2r_model import create_w2r_model

    loaded = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = create_w2r_model(arm)
    model.load_state_dict(loaded["state_dict"], strict=True)
    return model.to(device)


def _run_fold_reserved(
    *,
    fold: int,
    pool_manifest: Path,
    feature_store: Path,
    output_root: Path,
    device_name: str,
    memory_fraction: float,
    batch_size: int = BATCH_SIZE,
    training_arms: tuple[str, ...] = PRIMARY_TRAINING_ARMS,
    phase: str = "primary",
) -> dict:
    if fold not in (1, 2, 3, 4, 5):
        raise ValueError("fold must be one of the frozen five folds")
    if batch_size != BATCH_SIZE:
        raise ValueError("W2-R fixes the optimizer batch size at 256")
    pause_if_critical()
    assert_rss_limit(MAX_RSS_GIB)
    if device_name != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("formal W2-R training is permitted only on Kuo CUDA")
    if not (0 < memory_fraction <= 0.25):
        raise ValueError("W2-R slot fraction must be in (0,0.25]")
    if not training_arms or len(set(training_arms)) != len(training_arms):
        raise ValueError("W2-R training arm inventory must be nonempty and unique")
    if any(arm not in ARM_NAMES for arm in training_arms):
        raise ValueError("W2-R training arm inventory contains an unknown arm")
    expected_arms = {
        "primary": tuple(PRIMARY_TRAINING_ARMS),
        "deferred": tuple(DEFERRED_ARMS),
    }
    if phase not in expected_arms or tuple(training_arms) != expected_arms[phase]:
        raise ValueError(
            f"W2-A1 {phase} phase must train exactly {expected_arms.get(phase)}"
        )
    pids_before = _gpu_pids()
    if len(pids_before) > MAX_GPU_PROCESSES:
        raise RuntimeError(f"GPU process cap blocks this fold: active PIDs={pids_before}")
    if os.environ.get("VLLM_PRESENT", "0") == "1":
        memory_fraction = SLOT_MEMORY_FRACTION
    torch.cuda.set_per_process_memory_fraction(float(memory_fraction), 0)
    torch.set_num_threads(
        max(1, int(os.environ.get("S6_W2R_TORCH_THREADS", "1")))
    )

    pool, metadata = _manifest_index(pool_manifest)
    store = DiskBackedW2RStore(feature_store, max_rss_gib=MAX_RSS_GIB)
    _verify_store(store, pool)
    fold_index = json.loads(
        (Path(feature_store) / "folds" / f"fold_{fold}.json").read_text()
    )
    train_names = list(fold_index["training_sequences"])
    heldout_names = list(fold_index["heldout_sequences"])
    if not train_names or not heldout_names:
        raise ValueError(f"fold {fold} has empty training or held-out partition")
    if any(int(metadata[name]["fold"]) == fold for name in train_names) or any(
        int(metadata[name]["fold"]) != fold for name in heldout_names
    ):
        raise ValueError(f"fold {fold} per-fold index contradicts the frozen manifest")

    train_features = store.load_fold(
        fold, "training", load_pcw_state=False
    )
    heldout_features = store.load_fold(
        fold, "heldout", load_pcw_state=False
    )
    train_labels = {
        name: np.asarray(load_label_array(str(metadata[name]["label_path"])), dtype=np.uint8)
        for name in train_names
    }
    for name, labels in train_labels.items():
        if (
            labels.ndim != 1
            or len(labels) != int(metadata[name]["T"])
            or not np.isin(labels, (0, 1)).all()
        ):
            raise ValueError(f"{name}: frozen training labels are malformed")
    train_groups = store.group_map(train_names)
    if set(train_features) != set(train_names):
        raise ValueError("fold training feature inventory differs from the frozen index")

    scaler = W2RFoldStandardizer().fit(
        [train_features[name].e_features for name in train_names],
        [train_features[name].valid_windows for name in train_names],
        [train_groups[name] for name in train_names],
    )
    pos_weight = group_equal_positive_weight(train_labels, train_groups)
    sequence_indices = {
        str(row.series): int(row.sequence_index)
        for row in pool.itertuples(index=False)
    }
    if len(set(sequence_indices.values())) != len(sequence_indices):
        raise ValueError("P5 frozen sequence indices are not unique")

    output_root.mkdir(parents=True, exist_ok=True)
    fold_root = output_root / f"fold_{fold}"
    fold_root.mkdir(parents=True, exist_ok=True)
    fold_receipt_path = fold_root / "fold_receipt.json"
    started = time.perf_counter()
    fit_receipts = []
    prediction_count = 0
    token_bank = store.maps["tokens"]
    token_window_offsets = {
        name: int(store.records[name]["window_offset"])
        for name in set(train_names) | set(heldout_names)
    }
    for arm in training_arms:
        source = W2RBatchSource(
            train_features,
            train_labels,
            train_groups,
            arm,
            sequence_indices=sequence_indices,
            standardizer=scaler,
            max_rss_gib=MAX_RSS_GIB,
            token_bank=token_bank,
            token_window_offsets={
                name: token_window_offsets[name] for name in train_names
            },
        )
        batches_by_seed = {
            seed: source.batches_for_seed(seed) for seed in SEEDS
        }
        intervention = W2RBatchSource(
            heldout_features,
            {
                name: np.zeros(int(metadata[name]["T"]), dtype=np.uint8)
                for name in heldout_names
            },
            store.group_map(heldout_names),
            arm,
            sequence_indices=sequence_indices,
            standardizer=scaler,
            max_rss_gib=MAX_RSS_GIB,
            token_bank=token_bank,
            token_window_offsets={
                name: token_window_offsets[name] for name in heldout_names
            },
        )
        for seed in SEEDS:
            pause_if_critical()
            pause_if_gpu_budget_exceeded(
                os.environ.get(
                    "S4LAB_LEDGER",
                    str(Path.home() / "core2612/S4_LEDGER/stage4_ledger.jsonl"),
                )
            )
            checkpoint = _checkpoint_path(output_root, fold, arm, seed)
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            receipt_path = checkpoint.with_suffix(".receipt.json")
            training_receipt = _load_checkpoint(checkpoint, arm, seed, fold)
            fit_seconds = 0.0
            if training_receipt is None:
                if device_name == "cuda":
                    torch.cuda.reset_peak_memory_stats(device_name)
                fit_started = time.perf_counter()
                steps_per_epoch = len(source.samples_by_group)
                print(
                    json.dumps(
                        {
                            "event": "fit_start",
                            "fold": int(fold),
                            "arm": str(arm),
                            "seed": int(seed),
                            "epochs": int(EPOCHS),
                            "steps_per_epoch": int(steps_per_epoch),
                            "optimizer_steps_total": int(steps_per_epoch * EPOCHS),
                            "torch_num_threads": int(torch.get_num_threads()),
                            "microbatch_size": int(MICROBATCH_SIZE),
                            "effective_batch_size": int(BATCH_SIZE),
                            "gradient_accumulation_microbatches": int(
                                BATCH_SIZE // MICROBATCH_SIZE
                            ),
                            "pair_io_mode": "global-sorted-deduplicated-memmap",
                            "cuda_memory_fraction": float(memory_fraction),
                            "token_storage_dtype": str(store.index["token_dtype"]),
                            "time_unix": time.time(),
                        },
                        sort_keys=True,
                    ),
                    file=sys.stdout,
                    flush=True,
                )

                def report_step(progress: dict) -> None:
                    if device_name == "cuda":
                        progress = {
                            **progress,
                            "cuda_allocated_bytes": int(
                                torch.cuda.memory_allocated(device_name)
                            ),
                            "cuda_peak_reserved_bytes": int(
                                torch.cuda.max_memory_reserved(device_name)
                            ),
                            "cuda_total_memory_bytes": int(
                                torch.cuda.get_device_properties(device_name).total_memory
                            ),
                        }
                    print(
                        json.dumps(
                            {
                                **progress,
                                "fold": int(fold),
                                "arm": str(arm),
                                "seed": int(seed),
                                "time_unix": time.time(),
                            },
                            sort_keys=True,
                            allow_nan=False,
                        ),
                        file=sys.stdout,
                        flush=True,
                    )

                model, receipt = train_one_arm(
                    arm,
                    seed,
                    batches_by_seed[seed],
                    pos_weight=pos_weight,
                    device=device_name,
                    progress_callback=report_step,
                )
                fit_seconds = time.perf_counter() - fit_started
                checkpoint_tmp = checkpoint.with_suffix(".pt.tmp")
                torch.save(
                    {
                        "arm": arm,
                        "seed": seed,
                        "fold": fold,
                        "state_dict": {
                            key: value.detach().cpu()
                            for key, value in model.state_dict().items()
                        },
                        "standardizer": scaler.state_dict(),
                    },
                    checkpoint_tmp,
                )
                os.replace(checkpoint_tmp, checkpoint)
                optimizer_steps = steps_per_epoch * EPOCHS
                fit_pass_seconds = float(receipt.fit_pass_seconds)
                training_receipt = {
                    **receipt.__dict__,
                    "fold": fold,
                    "train_group_count": len(source.samples_by_group),
                    "train_sequence_count": len(train_names),
                    "optimizer_steps": optimizer_steps,
                    "microbatch_size": int(MICROBATCH_SIZE),
                    "effective_batch_size": int(BATCH_SIZE),
                    "gradient_accumulation_microbatches": int(
                        BATCH_SIZE // MICROBATCH_SIZE
                    ),
                    "fit_wall_seconds": float(fit_seconds),
                    "mean_fit_seconds_per_optimizer_step": float(
                        fit_seconds / optimizer_steps
                    ),
                    "mean_optimizer_step_seconds": float(
                        receipt.optimizer_step_seconds / optimizer_steps
                    ),
                    "mean_batch_materialization_seconds_per_optimizer_step": float(
                        receipt.batch_materialization_seconds / optimizer_steps
                    ),
                    "batch_materialization_fraction_of_fit": float(
                        receipt.batch_materialization_seconds
                        / max(fit_pass_seconds, 1e-12)
                    ),
                    "optimizer_step_fraction_of_fit": float(
                        receipt.optimizer_step_seconds
                        / max(fit_pass_seconds, 1e-12)
                    ),
                    "cuda_memory_fraction": float(memory_fraction),
                    "token_storage_dtype": str(store.index["token_dtype"]),
                    "reference_gather": (
                        "global-batch-deduplicated-file-offset-sorted"
                    ),
                    "process_peak_rss_bytes": _peak_rss_bytes(),
                    "process_current_rss_bytes": current_rss_bytes(),
                }
                _atomic_json(receipt_path, training_receipt)
                del model
                gc.collect()
                torch.cuda.empty_cache()
            else:
                training_receipt["resumed_from_checkpoint"] = True

            model = _load_model(checkpoint, arm, torch.device(device_name))
            for name in heldout_names:
                pause_if_critical()
                pause_if_gpu_budget_exceeded(
                    os.environ.get(
                        "S4LAB_LEDGER",
                        str(
                            Path.home()
                            / "core2612/S4_LEDGER/stage4_ledger.jsonl"
                        ),
                    )
                )
                feature = heldout_features[name]
                prediction_path = _score_path(output_root, fold, arm, seed, name)
                if _valid_prediction(
                    prediction_path,
                    name,
                    fold,
                    seed,
                    int(metadata[name]["T"]),
                    feature.starts,
                ):
                    continue
                selection = intervention.selection_by_sequence.get(name)
                reference_bank = intervention.reference_bank_by_sequence.get(name)
                receipt = intervention.intervention_receipts.get(name, {})
                bank_name = str(receipt.get("donor_sequence", name))
                reference_map = store.records[bank_name].get(
                    "reference_window_indices"
                )
                result = predict_sequence(
                    model,
                    feature,
                    scaler,
                    sequence_length=int(metadata[name]["T"]),
                    selection=selection,
                    reference_tokens=reference_bank,
                    reference_window_indices=reference_map,
                    device=device_name,
                    batch_size=32,
                )
                if not np.isfinite(result["point_probabilities"]).any():
                    raise FloatingPointError(f"{name}: OOF prediction has no finite coverage")
                _write_prediction(
                    prediction_path, result, feature, fold, seed
                )
                prediction_count += 1
                store.release_mmap_residency()
                assert_rss_limit(MAX_RSS_GIB)
            del model
            gc.collect()
            torch.cuda.empty_cache()
            fit_receipts.append(
                {
                    "arm": arm,
                    "seed": seed,
                    "checkpoint": str(checkpoint),
                    "training_receipt": training_receipt,
                }
            )
        del intervention, source, batches_by_seed
    elapsed = time.perf_counter() - started
    fold_receipt = {
        "status": "PASS_FOLD_TRAINING_AND_OOF",
        "fold": fold,
        "train_sequence_count": len(train_names),
        "train_group_count": len(set(train_groups.values())),
        "heldout_sequence_count": len(heldout_names),
        "arm_count": len(training_arms),
        "seed_count": len(SEEDS),
        "fit_count": len(training_arms) * len(SEEDS),
        "run_phase": phase,
        "executed_arms": list(training_arms),
        "deferred_arms": (
            list(DEFERRED_ARMS) if phase == "primary" else []
        ),
        "optimizer_steps_per_fit": int(len(set(train_groups.values())) * EPOCHS),
        "token_storage_dtype": str(store.index["token_dtype"]),
        "reference_gather": "global-batch-deduplicated-file-offset-sorted",
        "new_oof_predictions_written": prediction_count,
        "elapsed_wall_seconds": float(elapsed),
        "device": device_name,
        "cuda_memory_fraction": float(memory_fraction),
        "active_gpu_pids_at_start": pids_before,
        "active_gpu_pids_at_end": _gpu_pids(),
        "minimum_free_gib_to_launch": MIN_AVAILABLE_GIB,
        "pause_running_work_below_free_gib": 4,
        "single_process_rss_limit_gib": None,
        "available_free_gib_at_fold_end": _available_gib(),
        "process_peak_rss_bytes": _peak_rss_bytes(),
        "process_current_rss_bytes": current_rss_bytes(),
        "fits": fit_receipts,
    }
    _atomic_json(fold_receipt_path, fold_receipt)
    return fold_receipt


def run_fold(
    *,
    fold: int,
    pool_manifest: Path,
    feature_store: Path,
    output_root: Path,
    device_name: str,
    memory_fraction: float,
    batch_size: int = BATCH_SIZE,
    training_arms: tuple[str, ...] = PRIMARY_TRAINING_ARMS,
    phase: str = "primary",
) -> dict:
    if device_name != "cuda":
        raise RuntimeError("formal W2-R training is permitted only on Kuo CUDA")
    central_ledger = Path(
        os.environ.get(
            "S4LAB_LEDGER",
            str(Path.home() / "core2612/S4_LEDGER/stage4_ledger.jsonl"),
        )
    )
    run_id = f"w2r-fold-{fold}-pid-{os.getpid()}-{time.time_ns()}"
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
            output_root=output_root,
            device_name=device_name,
            memory_fraction=float(memory_fraction),
            batch_size=batch_size,
            training_arms=training_arms,
            phase=phase,
        )
        result["gpu_slot_reservation"] = {
            "slot": reservation["reservation_slot"],
            "fraction": reservation["reservation_fraction"],
            "resource_snapshot_at_acquire": reservation,
            "central_ledger": str(central_ledger.resolve()),
        }
        fold_receipt_path = (
            output_root / f"fold_{fold}" / "fold_receipt.json"
        )
        _atomic_json(fold_receipt_path, result)
        return result
    finally:
        release_shared_gpu_slot(lock_dir, run_id=run_id)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--pool-manifest", type=Path, required=True)
    parser.add_argument("--feature-store", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--memory-fraction", type=float, default=SLOT_MEMORY_FRACTION)
    parser.add_argument(
        "--phase", choices=("primary", "deferred"), default="primary"
    )
    parser.add_argument(
        "--arms",
        nargs="+",
        choices=ARM_NAMES,
        default=list(PRIMARY_TRAINING_ARMS),
    )
    args = parser.parse_args()
    result = run_fold(
        fold=args.fold,
        pool_manifest=args.pool_manifest,
        feature_store=args.feature_store,
        output_root=args.output_root,
        device_name=args.device,
        memory_fraction=args.memory_fraction,
        training_arms=tuple(args.arms),
        phase=args.phase,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
