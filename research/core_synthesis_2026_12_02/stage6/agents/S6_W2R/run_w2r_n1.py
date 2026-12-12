#!/usr/bin/env python3
"""Run registered N1 event-reference deletion replays on W2-R C OOF models."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from w2r_analysis import BOOTSTRAP_SEED, group_bootstrap
from w2r_data import (
    DiskBackedW2RStore,
    assert_rss_limit,
    current_rss_bytes,
    stitch_window_probabilities,
)
from w2r_inference import average_seed_probabilities, predict_selected_windows
from w2r_model import create_w2r_model
from w2r_n1 import aggregate_n1_by_group, n1_replay_event
from w2r_preflight import count_n1_sequence, load_label_array
from w2r_selection import select_reference_pairs
from w2r_selection import slice_pair_selection
from w2r_training import SEEDS, W2RFoldStandardizer
from w2r_resources import (
    acquire_shared_gpu_slot,
    free_available_gib,
    pause_if_critical,
    pause_if_gpu_budget_exceeded,
    release_shared_gpu_slot,
)

MAX_RSS_GIB = None
MIN_AVAILABLE_GIB = 6
MEMORY_FRACTION = 0.08


def _available_gib() -> float:
    return float(free_available_gib())


def _gpu_pids() -> list[int]:
    output = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=pid",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    return sorted({int(value.strip()) for value in output.splitlines() if value.strip()})


def _sequence_key(name: str) -> str:
    return hashlib.sha256(str(name).encode("utf-8")).hexdigest()[:24]


def _score_path(root: Path, fold: int, arm: str, seed: int, sequence: str) -> Path:
    return (
        root
        / "oof"
        / f"fold_{fold}"
        / arm
        / f"seed_{seed}"
        / f"{_sequence_key(sequence)}.npz"
    )


def _checkpoint_path(root: Path, fold: int, seed: int) -> Path:
    return root / "models" / f"fold_{fold}" / "C" / f"seed_{seed}.pt"


def _load_c_fold(training_root: Path, fold: int):
    models = {}
    scalers = {}
    for seed in SEEDS:
        checkpoint = _checkpoint_path(training_root, fold, seed)
        receipt_path = checkpoint.with_suffix(".receipt.json")
        if not checkpoint.is_file() or not receipt_path.is_file():
            raise FileNotFoundError(f"missing W2-R C fit: {checkpoint}")
        receipt = json.loads(receipt_path.read_text())
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if (
            receipt.get("status") != "PASS_TRAINED"
            or receipt.get("arm") != "C"
            or int(receipt.get("fold", -1)) != fold
            or int(receipt.get("seed", -1)) != seed
            or payload.get("arm") != "C"
            or int(payload.get("fold", -1)) != fold
            or int(payload.get("seed", -1)) != seed
        ):
            raise ValueError(f"W2-R C checkpoint receipt failed: {checkpoint}")
        model = create_w2r_model("C")
        model.load_state_dict(payload["state_dict"], strict=True)
        models[seed] = model.cuda().eval()
        state = payload["standardizer"]
        scaler = W2RFoldStandardizer(float(state["minimum_std"]))
        scaler.mean_ = np.asarray(state["mean"], dtype=np.float32)
        scaler.scale_ = np.asarray(state["scale"], dtype=np.float32)
        scaler.constant_ = np.asarray(state["constant"], dtype=bool)
        if (
            scaler.mean_.shape != (42,)
            or scaler.scale_.shape != (42,)
            or scaler.constant_.shape != (42,)
            or not np.isfinite(scaler.mean_).all()
            or not np.isfinite(scaler.scale_).all()
            or np.any(scaler.scale_ <= 0)
        ):
            raise ValueError(f"malformed W2-R C scaler: {checkpoint}")
        scalers[seed] = scaler
    return models, scalers


def _event_and_random_refs(
    labels: np.ndarray,
    reference_starts: np.ndarray,
    query_starts: np.ndarray,
    event_span: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    events = []
    changes = np.diff(np.r_[False, labels.astype(bool), False].astype(np.int8))
    begins = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)
    events = list(zip(begins.tolist(), ends.tolist()))
    event_index = events.index(tuple(map(int, event_span)))
    begin, end = map(int, event_span)
    covering = np.flatnonzero(
        (query_starts < end) & (query_starts + 240 > begin)
    )
    if not len(covering):
        raise ValueError("N1 event has no covering query windows")
    other_event_overlap = np.asarray(
        [
            any(
                other_index != event_index
                and max(int(start), other_begin) < min(int(start) + 240, other_end)
                for other_index, (other_begin, other_end) in enumerate(events)
            )
            for start in reference_starts
        ],
        dtype=bool,
    )
    any_event_overlap = np.asarray(
        [
            any(
                max(int(start), other_begin) < min(int(start) + 240, other_end)
                for other_begin, other_end in events
            )
            for start in reference_starts
        ],
        dtype=bool,
    )
    legal_union = np.zeros(len(reference_starts), dtype=bool)
    legal_all = np.ones(len(reference_starts), dtype=bool)
    for query_index in covering:
        legal = np.abs(reference_starts - int(query_starts[query_index])) >= 240
        legal_union |= legal
        legal_all &= legal
    event_refs = np.flatnonzero(other_event_overlap & legal_union)
    random_pool = np.flatnonzero((~any_event_overlap) & legal_all)
    return covering, event_refs, random_pool


def _load_seed_scores(
    root: Path,
    *,
    sequence: str,
    fold: int,
    seed: int,
    starts: np.ndarray,
    length: int,
) -> np.ndarray:
    path = _score_path(root, fold, "C", seed, sequence)
    with np.load(path, allow_pickle=False) as archive:
        if (
            str(archive["sequence"].item()) != sequence
            or int(archive["fold"].item()) != fold
            or int(archive["seed"].item()) != seed
            or not np.array_equal(archive["starts"], starts.astype(np.int32))
        ):
            raise ValueError(f"{path}: N1 full-score identity mismatch")
        values = np.asarray(archive["point_probabilities"], dtype=np.float32)
    if values.shape != (length,) or not np.isfinite(values).all():
        raise ValueError(f"{path}: N1 requires complete finite full C scores")
    return values


def run_n1(
    *,
    pool_manifest: Path,
    feature_store: Path,
    training_root: Path,
    preflight_counts: Path,
    output: Path,
) -> dict:
    pause_if_critical()
    active_before = _gpu_pids()
    if not torch.cuda.is_available():
        raise RuntimeError("Kuo CUDA gate blocks N1 replay")
    torch.cuda.set_per_process_memory_fraction(MEMORY_FRACTION, 0)
    torch.set_num_threads(2)

    pool = pd.read_csv(
        pool_manifest,
        dtype={"series": str, "group": str, "stratum": str},
    )
    if len(pool) != 511 or pool.group.astype(str).nunique() != 381:
        raise ValueError("N1 requires the frozen 511-sequence/381-group pool")
    counts = json.loads(preflight_counts.read_text())
    n1_counts = counts.get("n1_applicability", {})
    if (
        n1_counts.get("status") != "PASS_N1_LABEL_ONLY_PREFLIGHT"
        or n1_counts.get("sequence_count") != 511
        or n1_counts.get("group_count") != 381
    ):
        raise ValueError("N1 label-only preflight receipt failed validation")
    expected_by_sequence = {
        str(row["sequence"]): row for row in n1_counts.get("sequences", [])
    }
    if len(expected_by_sequence) != 511:
        raise ValueError("N1 preflight receipt sequence inventory is incomplete")
    store = DiskBackedW2RStore(feature_store, max_rss_gib=MAX_RSS_GIB)
    models_by_fold = {}
    event_rows = []
    sequence_receipts = []
    started = time.perf_counter()

    for row in pool.sort_values("series", kind="stable").itertuples(index=False):
        sequence = str(row.series)
        group = str(row.group)
        fold = int(row.fold)
        sequence_index = int(row.sequence_index)
        labels = load_label_array(str(row.label_path))
        feature = store.load_sequence(sequence, load_pcw_state=False)
        if len(labels) != int(row.T) or len(feature.starts) != int(row.n_windows):
            raise ValueError(f"{sequence}: labels/features differ from frozen P5 metadata")
        counted = count_n1_sequence(
            labels,
            feature.starts,
            sequence=sequence,
            group=group,
            stratum=str(row.stratum),
            fold=fold,
        )
        preflight_row = expected_by_sequence[sequence]
        current_events = [
            {
                "event_index": int(item["event_index"]),
                "event_span": list(item["event_span"]),
                "eligible_event_reference_count": int(
                    item["eligible_event_reference_count"]
                ),
                "matched_normal_reference_pool_count": int(
                    item["matched_normal_reference_pool_count"]
                ),
            }
            for item in counted.applicable_events
        ]
        if current_events != [
            {
                "event_index": int(item["event_index"]),
                "event_span": list(item["event_span"]),
                "eligible_event_reference_count": int(
                    item["eligible_event_reference_count"]
                ),
                "matched_normal_reference_pool_count": int(
                    item["matched_normal_reference_pool_count"]
                ),
            }
            for item in preflight_row["applicable_events"]
        ]:
            raise ValueError(f"{sequence}: N1 applicability differs from frozen preflight")
        if not counted.applicable_events:
            continue
        if fold not in models_by_fold:
            models_by_fold[fold] = _load_c_fold(training_root, fold)
        models, scalers = models_by_fold[fold]
        full_seed_scores = {
            seed: _load_seed_scores(
                training_root,
                sequence=sequence,
                fold=fold,
                seed=seed,
                starts=np.asarray(feature.starts, dtype=np.int64),
                length=len(labels),
            )
            for seed in SEEDS
        }
        full_scores = average_seed_probabilities(
            [
                {"point_probabilities": full_seed_scores[seed]}
                for seed in SEEDS
            ]
        )["point_probabilities"]

        sequence_event_count = 0
        for event in counted.applicable_events:
            pause_if_critical()
            pause_if_gpu_budget_exceeded(
                os.environ.get(
                    "S4LAB_LEDGER",
                    str(Path.home() / "core2612/S4_LEDGER/stage4_ledger.jsonl"),
                )
            )
            span = tuple(int(value) for value in event["event_span"])
            event_index = int(event["event_index"])
            covering, event_refs, random_pool = _event_and_random_refs(
                labels,
                np.asarray(feature.reference_starts, dtype=np.int64),
                np.asarray(feature.starts, dtype=np.int64),
                span,
            )
            covering_starts = np.asarray(feature.starts, dtype=np.int64)[covering]
            covering_selection = slice_pair_selection(feature.selection, covering)
            query_tokens = feature.query_tokens[covering].astype(
                np.float32, copy=False
            )
            raw_e = feature.e_features[covering].astype(np.float32, copy=False)

            def score_after_removal(removed_indices: np.ndarray) -> np.ndarray:
                keep = np.ones(len(feature.reference_starts), dtype=bool)
                keep[np.asarray(removed_indices, dtype=np.int64)] = False
                if not keep.any():
                    raise ValueError("N1 deletion removed the entire reference pool")
                reference_starts = np.asarray(
                    feature.reference_starts, dtype=np.int64
                )[keep]
                reference_map = np.asarray(
                    feature.reference_window_indices, dtype=np.int64
                )[keep]
                reference_tokens = feature.query_tokens[reference_map].astype(
                    np.float32, copy=False
                )
                selection = select_reference_pairs(
                    query_tokens,
                    reference_tokens,
                    reference_starts,
                    covering_starts,
                    device="cuda",
                )
                seed_windows = []
                for seed in SEEDS:
                    scaled_e = scalers[seed].transform(
                        raw_e, np.ones(len(raw_e), dtype=bool)
                    )
                    output = predict_selected_windows(
                        models[seed],
                        query_tokens,
                        scaled_e,
                        selection,
                        reference_tokens,
                        device="cuda",
                    )["window_probabilities"]
                    seed_windows.append(output)
                ensemble_windows = np.mean(
                    np.stack(seed_windows), axis=0, dtype=np.float64
                ).astype(np.float32)
                result = stitch_window_probabilities(
                    ensemble_windows,
                    covering_starts,
                    len(labels),
                    np.ones(len(covering_starts), dtype=bool),
                )
                store.release_mmap_residency()
                return result

            receipt = n1_replay_event(
                labels=labels,
                event_span=span,
                reference_starts=feature.reference_starts,
                query_starts=feature.starts,
                event_reference_indices=event_refs,
                random_reference_pool_indices=random_pool,
                sequence_index=sequence_index,
                event_index=event_index,
                score_with_removed_references=score_after_removal,
                full_scores=full_scores,
                covering_selection=covering_selection,
            )
            random_top_k_fractions = receipt[
                "removed_random_reference_fraction_in_union_of_top_K"
            ]
            event_rows.append(
                {
                "sequence": sequence,
                "group": group,
                "stratum": str(row.stratum),
                "fold": fold,
                "sequence_length": int(len(labels)),
                "event_start_fraction": float(span[0] / len(labels)),
                "event_midpoint_fraction": float(
                    ((span[0] + span[1]) / 2.0) / len(labels)
                ),
                "time_position_tercile": (
                    "early"
                    if ((span[0] + span[1]) / 2.0) / len(labels) < (1.0 / 3.0)
                    else (
                        "middle"
                        if ((span[0] + span[1]) / 2.0) / len(labels)
                        < (2.0 / 3.0)
                        else "late"
                    )
                ),
                "random_removal_minus_full_mean": float(
                    np.mean(receipt["random_removal_minus_full"])
                ),
                "removed_random_reference_fraction_in_union_of_top_K_mean": float(
                    np.mean(random_top_k_fractions)
                ),
                **receipt,
            }
        )
            sequence_event_count += 1
            store.release_mmap_residency()
            assert_rss_limit(MAX_RSS_GIB)
        sequence_receipts.append(
            {
                "sequence": sequence,
                "group": group,
                "fold": fold,
                "applicable_events_replayed": sequence_event_count,
            }
        )

    aggregation = aggregate_n1_by_group(event_rows)
    if aggregation["status"] == "READY_FOR_GROUP_BOOTSTRAP":
        bootstrap = group_bootstrap(
            aggregation["group_means"], seed=BOOTSTRAP_SEED
        )
    else:
        bootstrap = None
    for models, _scalers in models_by_fold.values():
        for model in models.values():
            model.cpu()
    torch.cuda.empty_cache()
    peak_rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
    result = {
        "status": "PASS_W2R_N1_REPLAY",
        "preflight_counts": {
            "events": int(n1_counts["applicable_event_count"]),
            "groups": int(n1_counts["applicable_group_count"]),
        },
        "replay_counts": {
            "events": len(event_rows),
            "groups": int(aggregation["applicable_groups"]),
        },
        "aggregation": aggregation,
        "group_bootstrap": bootstrap,
        "event_rows": event_rows,
        "sequence_receipts": sequence_receipts,
        "pcw_state_reestimated": False,
        "encoder_invocations": 0,
        "metric_inputs": "held-out real labels define events; C scores are OOF",
        "memory_fraction": MEMORY_FRACTION,
        "active_gpu_pids_before": active_before,
        "active_gpu_pids_after": _gpu_pids(),
        "minimum_free_gib_to_launch": MIN_AVAILABLE_GIB,
        "pause_running_work_below_free_gib": 4,
        "single_process_rss_limit_gib": None,
        "available_free_gib_at_end": _available_gib(),
        "process_peak_rss_bytes": peak_rss,
        "process_current_rss_bytes": current_rss_bytes(),
        "elapsed_wall_seconds": float(time.perf_counter() - started),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    os.replace(temporary, output)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool-manifest", type=Path, required=True)
    parser.add_argument("--feature-store", type=Path, required=True)
    parser.add_argument("--training-root", type=Path, required=True)
    parser.add_argument("--preflight-counts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--central-ledger",
        type=Path,
        default=Path(
            os.environ.get(
                "S4LAB_LEDGER",
                str(Path.home() / "core2612/S4_LEDGER/stage4_ledger.jsonl"),
            )
        ),
    )
    args = parser.parse_args()
    central_ledger = args.central_ledger.resolve()
    os.environ["S4LAB_LEDGER"] = str(central_ledger)
    run_id = f"w2r-n1-pid-{os.getpid()}-{time.time_ns()}"
    lock_dir, reservation = acquire_shared_gpu_slot(
        central_ledger,
        run_id=run_id,
        requested_fraction=MEMORY_FRACTION,
        wait=True,
    )
    try:
        result = run_n1(
            pool_manifest=args.pool_manifest,
            feature_store=args.feature_store,
            training_root=args.training_root,
            preflight_counts=args.preflight_counts,
            output=args.output,
        )
        result["gpu_slot_reservation"] = {
            "slot": reservation["reservation_slot"],
            "fraction": reservation["reservation_fraction"],
            "resource_snapshot_at_acquire": reservation,
        }
    finally:
        release_shared_gpu_slot(lock_dir, run_id=run_id)
    print(
        json.dumps(
            {
                "status": result["status"],
                "preflight_counts": result["preflight_counts"],
                "replay_counts": result["replay_counts"],
                "group_bootstrap": result["group_bootstrap"],
                "elapsed_wall_seconds": result["elapsed_wall_seconds"],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
