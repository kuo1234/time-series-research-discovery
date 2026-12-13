#!/usr/bin/env python3
"""Synthetic-only one-epoch integration smoke for the four S6_ALIGN arms."""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
W2R_DIR = HERE.parent / "S6_W2R"
for path in (HERE, W2R_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from align_contract import ALIGNMENT_ARMS, NEW_ALIGNMENT_ARMS
from align_data import AlignmentBatchSource, load_raw_signal_column
from align_inference import predict_alignment_windows
from align_model import count_parameters, create_alignment_model
from align_training import _fit_alignment_pass, _move_alignment_microbatch
from alignment import AlignmentConfig, build_pair_view
from w2r_data import W2RSequenceFeatures, stitch_window_probabilities
from w2r_selection import PairSelection, l2_normalize, slice_pair_selection
from w2r_training import W2RFoldStandardizer


def _synthetic_feature(seed: int) -> tuple[W2RSequenceFeatures, np.ndarray]:
    rng = np.random.default_rng(seed)
    starts = np.arange(8, dtype=np.int32) * 60
    query_tokens = l2_normalize(
        rng.normal(size=(8, 225, 896)).astype(np.float32)
    )
    ref_starts = starts.copy()
    shape = (len(starts), 225, 8)
    reference_indices = np.full(shape, -1, dtype=np.int32)
    selected_starts = np.full(shape, -1, dtype=np.int64)
    patch_indices = np.full(shape, -1, dtype=np.int16)
    distances = np.zeros(shape, dtype=np.float32)
    delta_t = np.zeros(shape, dtype=np.float32)
    mask = np.zeros(shape, dtype=bool)
    for qi, query_start in enumerate(starts):
        legal = np.flatnonzero(np.abs(ref_starts - int(query_start)) >= 240)
        for patch in range(225):
            chosen = legal[:8]
            count = len(chosen)
            reference_indices[qi, patch, :count] = chosen
            selected_starts[qi, patch, :count] = ref_starts[chosen]
            patch_indices[qi, patch, :count] = rng.integers(
                0, 225, size=count, dtype=np.int16
            )
            distances[qi, patch, :count] = rng.uniform(
                0.02, 0.4, size=count
            ).astype(np.float32)
            delta_t[qi, patch, :count] = (
                ref_starts[chosen].astype(np.float32)
                - np.float32(query_start)
            )
            mask[qi, patch, :count] = True
    selection = PairSelection(
        reference_indices, selected_starts, patch_indices, distances, delta_t, mask
    )
    selection.validate(allow_empty_patch=True)
    feature = W2RSequenceFeatures(
        sequence="synthetic_train",
        starts=starts,
        query_tokens=query_tokens,
        reference_tokens=query_tokens.copy(),
        reference_starts=ref_starts,
        selection=selection,
        e_features=rng.normal(size=(8, 15, 42)).astype(np.float32),
        valid_windows=np.ones(8, dtype=bool),
        pcw_state=(),
    )
    feature.validate()
    raw_signal = rng.normal(size=660).astype(np.float32)
    return feature, raw_signal


def _protected_gpu_pids(pids: list[int]) -> dict[str, list[int]]:
    markers = {
        "stage7": ("vlm4ts_phase_r", "S7_P1_STREAM", "s7_retry10d"),
        "w2r": ("run_w2r_train.py", "S6_W2R"),
    }
    found = {name: [] for name in markers}
    for pid in pids:
        cmdline = Path(f"/proc/{int(pid)}/cmdline")
        try:
            command = cmdline.read_bytes().replace(b"\0", b" ").decode(
                errors="replace"
            )
        except OSError:
            continue
        for name, terms in markers.items():
            if any(marker in command for marker in terms):
                found[name].append(int(pid))
    return found


def run_smoke(output: Path | None = None) -> dict:
    torch.set_num_threads(1)
    started = time.perf_counter()
    smoke_config = AlignmentConfig(confidence_threshold=0.0)
    feature, raw = _synthetic_feature(2601)
    labels = np.zeros(660, dtype=np.uint8)
    labels[180:240] = 1
    groups = {feature.sequence: "synthetic_group"}
    labels_by_sequence = {feature.sequence: labels}
    features = {feature.sequence: feature}
    raw_by_sequence = {feature.sequence: raw}
    standardizer = W2RFoldStandardizer().fit(
        [feature.e_features], [feature.valid_windows], ["synthetic_group"]
    )
    weight = np.full(16, 1.0 / 16, dtype=np.float32)
    repeated_samples = [
        (feature.sequence, index % len(feature.starts)) for index in range(16)
    ]
    arm_receipts = []
    parameter_counts = {}

    for arm_index, arm in enumerate(ALIGNMENT_ARMS):
        torch.manual_seed(20261208 + arm_index)
        source = AlignmentBatchSource(
            features,
            labels_by_sequence,
            groups,
            raw_by_sequence,
            arm,
            alignment_config=smoke_config,
            standardizer=standardizer,
            max_rss_gib=None,
            token_bank=feature.reference_tokens,
            token_window_offsets={feature.sequence: 0},
        )
        batch = source._build_batch(repeated_samples, weight.copy())
        if arm in NEW_ALIGNMENT_ARMS:
            gathered = _move_alignment_microbatch(
                batch, 0, len(repeated_samples), torch.device("cpu")
            )
            expected_tokens = []
            expected_distances = []
            for sequence, window_index in repeated_samples:
                current_feature = source.features[sequence]
                expected, _estimates, _diagnostics = build_pair_view(
                    current_feature.query_tokens[window_index : window_index + 1],
                    source.reference_bank_by_sequence[sequence],
                    slice_pair_selection(
                        source.selection_by_sequence[sequence], [window_index]
                    ),
                    [int(current_feature.starts[window_index])],
                    source.raw_signal_by_sequence[sequence],
                    mode=source.match_mode,
                    reference_window_indices=(
                        source.reference_window_indices_by_sequence[sequence]
                    ),
                    config=smoke_config,
                    alignment_cache=source.alignment_caches[sequence],
                )
                expected_tokens.append(expected.reference_tokens[0])
                expected_distances.append(expected.distances[0])
            if not np.allclose(
                gathered["reference_tokens"].cpu().numpy(),
                np.stack(expected_tokens),
                rtol=1e-5,
                atol=1e-6,
            ) or not np.allclose(
                gathered["distances"].cpu().numpy(),
                np.stack(expected_distances),
                rtol=1e-5,
                atol=1e-6,
            ):
                raise AssertionError(
                    f"{arm}: deduplicated GPU gather differs from frozen pair view"
                )
        model = create_alignment_model(arm)
        parameter_counts[arm] = count_parameters(model)
        progress = []
        fit_started = time.perf_counter()
        losses = _fit_alignment_pass(
            model,
            lambda _epoch, current=batch: [current],
            device=torch.device("cpu"),
            pos_weight=1.0,
            epochs=1,
            batch_size=16,
            gradient_clip=False,
            progress_callback=progress.append,
        )
        fit_seconds = time.perf_counter() - fit_started
        if len(losses) != 1 or not np.isfinite(losses).all() or len(progress) != 1:
            raise AssertionError(f"{arm}: one-step synthetic training failed")

        valid = np.flatnonzero(feature.valid_windows)
        scaled_e = standardizer.transform(feature.e_features, feature.valid_windows)
        inference = predict_alignment_windows(
            model,
            feature.query_tokens[valid],
            scaled_e[valid],
            feature.selection,
            feature.reference_tokens,
            feature.starts[valid],
            raw if arm in ("C-align", "C-misalign") else None,
            device="cpu",
            config=smoke_config,
        )
        point_scores = stitch_window_probabilities(
            inference["window_probabilities"],
            feature.starts[valid],
            len(labels),
            np.ones(len(valid), dtype=bool),
        )
        if point_scores.shape != labels.shape or not np.isfinite(point_scores).all():
            raise AssertionError(f"{arm}: synthetic OOF stitching failed")
        arm_receipts.append(
            {
                "arm": arm,
                "status": "PASS_SYNTHETIC_ONE_EPOCH",
                "optimizer_steps": len(progress),
                "epoch_loss": float(losses[0]),
                "fit_wall_seconds": float(fit_seconds),
                "inference_windows": int(len(valid)),
                "stitched_points": int(len(point_scores)),
                "fallback_entries": int(inference["alignment_fallback_entries"]),
                "valid_alignment_entries": int(
                    inference["alignment_valid_entries"]
                ),
                "metric_or_label_reads_by_inference": int(
                    inference["metric_or_label_reads"]
                ),
            }
        )

    if len(set(parameter_counts.values())) != 1:
        raise AssertionError(f"four arm parameter counts differ: {parameter_counts}")
    receipt = {
        "status": "PASS_S6_ALIGN_SYNTHETIC_SMOKE",
        "training_started_on_natural_data": False,
        "natural_metrics_computed": False,
        "synthetic_only": True,
        "arms": arm_receipts,
        "parameter_count_by_arm": parameter_counts,
        "total_wall_seconds": float(time.perf_counter() - started),
    }
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    return receipt


def run_natural_data_smoke(
    *,
    pool_manifest: Path,
    feature_store: Path,
    data_dir: Path,
    copy_receipt: Path,
    output: Path,
    central_ledger: Path,
    fold: int = 1,
    sequence_count: int = 1,
    sample_count: int = 8,
    memory_fraction: float = 0.05,
) -> dict:
    """One-fold, one-epoch CUDA smoke on a small training-only real-data slice."""
    import hashlib

    from run_align_fold import (
        _copy_receipt_still_matches,
        _gpu_pids,
        _validate_pool,
    )
    from run_w2r_train import _manifest_index, _verify_store
    from w2r_data import DiskBackedW2RStore
    from w2r_preflight import load_label_array
    from w2r_resources import (
        acquire_shared_gpu_slot,
        free_available_gib,
        pause_if_critical,
        pause_if_gpu_budget_exceeded,
        release_shared_gpu_slot,
    )

    if output.exists():
        raise FileExistsError(f"refusing to overwrite natural-data smoke receipt {output}")
    if fold not in (1, 2, 3, 4, 5) or sequence_count < 1 or sample_count < 1:
        raise ValueError("smoke fold/sequence/sample counts are invalid")
    if memory_fraction != 0.05:
        raise ValueError("registered real-data smoke requires GPU fraction 0.05")
    if not torch.cuda.is_available():
        raise RuntimeError("natural-data S6_ALIGN smoke requires CUDA")
    if not central_ledger.is_file():
        raise FileNotFoundError(f"shared GPU ledger is missing: {central_ledger}")
    if not _copy_receipt_still_matches(copy_receipt, feature_store):
        raise ValueError("natural-data smoke requires a current approved W2-R copy receipt")

    resolved_store = feature_store.resolve()
    resolved_output = output.parent.resolve()
    approved_source_root = (
        Path.home() / "HDD" / "S6_W2R_RUN_20261210"
    ).resolve()
    if (
        "S6_W2R" in resolved_output.parts
        or resolved_output == resolved_store
        or resolved_output.is_relative_to(resolved_store)
        or resolved_store.is_relative_to(resolved_output)
        or resolved_output.is_relative_to(approved_source_root)
        or approved_source_root.is_relative_to(resolved_output)
    ):
        raise ValueError("natural-data smoke output must be separate from W2-R")
    if free_available_gib() < 6:
        raise MemoryError("available host memory is below the W2-R launch floor")

    pool, metadata = _manifest_index(pool_manifest)
    _validate_pool(pool)
    store = DiskBackedW2RStore(feature_store, max_rss_gib=None)
    _verify_store(store, pool)
    if str(store.index.get("token_dtype")) != "float16":
        raise ValueError("natural-data smoke requires the verified fp16 W2-R store")
    fold_index = json.loads(
        (feature_store / "folds" / f"fold_{fold}.json").read_text()
    )
    train_names = [str(value) for value in fold_index["training_sequences"]]
    train_names = [
        name
        for name in train_names
        if int(metadata[name]["fold"]) != fold
        and int(metadata[name]["n_windows"]) > 0
    ]
    selected_names = train_names[:sequence_count]
    if len(selected_names) != sequence_count:
        raise ValueError("fold has fewer eligible sequences than requested")

    features = {
        name: store.load_sequence(name, load_pcw_state=False)
        for name in selected_names
    }
    labels = {
        name: np.asarray(load_label_array(str(metadata[name]["label_path"])), dtype=np.uint8)
        for name in selected_names
    }
    for name in selected_names:
        if (
            labels[name].shape != (int(metadata[name]["T"]),)
            or not np.isin(labels[name], (0, 1)).all()
        ):
            raise ValueError(f"{name}: smoke training labels are malformed")
    groups = store.group_map(selected_names)
    standardizer = W2RFoldStandardizer().fit(
        [features[name].e_features for name in selected_names],
        [features[name].valid_windows for name in selected_names],
        [groups[name] for name in selected_names],
    )
    raw_by_sequence = {
        name: load_raw_signal_column(
            data_dir,
            name,
            expected_length=int(metadata[name]["T"]),
            crop=bool(metadata[name]["crop"]),
        )
        for name in selected_names
    }
    for name in selected_names:
        if len(raw_by_sequence[name]) != int(metadata[name]["T"]):
            raise ValueError(f"{name}: smoke raw Data length differs from manifest")

    samples = []
    for name in selected_names:
        valid = np.flatnonzero(features[name].valid_windows)
        if not len(valid):
            raise ValueError(f"{name}: smoke sequence has no valid windows")
        count = min(len(valid), max(1, sample_count // sequence_count))
        chosen = np.unique(np.linspace(0, len(valid) - 1, count).astype(np.int64))
        samples.extend((name, int(valid[index])) for index in chosen)
    if len(samples) > sample_count:
        samples = samples[:sample_count]
    if not samples:
        raise ValueError("natural-data smoke selected no training windows")
    weights = np.full(len(samples), 1.0 / len(samples), dtype=np.float32)

    run_id = f"s6-align-natural-smoke-{os.getpid()}-{time.time_ns()}"
    lock_dir, reservation = acquire_shared_gpu_slot(
        central_ledger,
        run_id=run_id,
        requested_fraction=memory_fraction,
        preferred_slots=(6, 7, 8, 9),
        wait=False,
    )
    try:
        pause_if_critical()
        pause_if_gpu_budget_exceeded(central_ledger)
        pids_before = _gpu_pids()
        protected_pids = _protected_gpu_pids(pids_before)
        if any(protected_pids.values()):
            raise RuntimeError(
                "real-data smoke is blocked while W2-R or Stage 7 owns GPU "
                f"processes: {protected_pids}"
            )
        torch.cuda.set_per_process_memory_fraction(memory_fraction, 0)
        torch.set_num_threads(1)
        token_offsets = {
            name: int(store.records[name]["window_offset"])
            for name in selected_names
        }
        arm_receipts = []
        for arm_index, arm in enumerate(NEW_ALIGNMENT_ARMS):
            source = AlignmentBatchSource(
                features,
                labels,
                groups,
                raw_by_sequence,
                arm,
                alignment_config=AlignmentConfig(),
                standardizer=standardizer,
                max_rss_gib=None,
                token_bank=store.maps["tokens"],
                token_window_offsets=token_offsets,
            )
            batch = source._build_batch(samples, weights.copy())
            pair_token_read_seconds = float(
                batch.get("_pair_token_read_seconds", 0.0)
            )
            pair_selected_candidate_rows = int(
                batch.get("_pair_selected_row_count", 0)
            )
            pair_unique_token_rows = int(
                batch.get("_pair_unique_file_row_count", 0)
            )
            torch.manual_seed(20261208 + arm_index)
            model = create_alignment_model(arm).cuda().train()
            progress = []
            fit_started = time.perf_counter()
            losses = _fit_alignment_pass(
                model,
                lambda _epoch, current=batch: [current],
                device=torch.device("cuda"),
                pos_weight=1.0,
                epochs=1,
                batch_size=len(samples),
                gradient_clip=False,
                progress_callback=progress.append,
            )
            torch.cuda.synchronize()
            arm_receipts.append(
                {
                    "arm": arm,
                    "status": "PASS_ONE_EPOCH_REAL_DATA_SMOKE",
                    "optimizer_steps": len(progress),
                    "sampled_windows": len(samples),
                    "epoch_loss": float(losses[0]),
                    "fit_wall_seconds": float(time.perf_counter() - fit_started),
                    "alignment_diagnostics": source.alignment_receipt(),
                    "pair_token_read_seconds": pair_token_read_seconds,
                    "pair_selected_candidate_rows": pair_selected_candidate_rows,
                    "pair_unique_token_rows": pair_unique_token_rows,
                    "candidate_gpu_gather": True,
                }
            )
            if len(progress) != 1 or not np.isfinite(losses).all():
                raise AssertionError(f"{arm}: one-epoch real-data smoke failed")
            del model, source, batch
            gc.collect()
            torch.cuda.empty_cache()
    finally:
        release_shared_gpu_slot(lock_dir, run_id=run_id)

    receipt = {
        "status": "PASS_S6_ALIGN_REAL_DATA_SMOKE",
        "natural_metrics_computed": False,
        "heldout_sequences_loaded": False,
        "fold": fold,
        "newly_trained_arms": list(NEW_ALIGNMENT_ARMS),
        "epochs": 1,
        "sampled_sequences": selected_names,
        "sampled_window_count": len(samples),
        "gpu_memory_fraction": memory_fraction,
        "gpu_slot": int(reservation["reservation_slot"]),
        "gpu_resource_snapshot_at_acquire": reservation,
        "active_gpu_pids_at_start": pids_before,
        "protected_gpu_pids_at_start": protected_pids,
        "active_gpu_pids_at_end": _gpu_pids(),
        "pool_manifest_sha256": hashlib.sha256(pool_manifest.read_bytes()).hexdigest(),
        "feature_store_index_sha256": hashlib.sha256(
            (feature_store / "index.json").read_bytes()
        ).hexdigest(),
        "copy_receipt_sha256": hashlib.sha256(copy_receipt.read_bytes()).hexdigest(),
        "arms": arm_receipts,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    parser.add_argument("--pool-manifest", type=Path)
    parser.add_argument("--feature-store", type=Path)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--copy-receipt", type=Path)
    parser.add_argument("--central-ledger", type=Path)
    parser.add_argument("--fold", type=int, default=1)
    parser.add_argument("--sequence-count", type=int, default=1)
    parser.add_argument("--sample-count", type=int, default=8)
    parser.add_argument("--memory-fraction", type=float, default=0.05)
    args = parser.parse_args()
    natural_args = (
        args.pool_manifest,
        args.feature_store,
        args.data_dir,
        args.copy_receipt,
        args.central_ledger,
    )
    if any(value is not None for value in natural_args):
        if any(value is None for value in natural_args) or args.output is None:
            parser.error(
                "real-data smoke requires --output, --pool-manifest, "
                "--feature-store, --data-dir, --copy-receipt, and --central-ledger"
            )
        result = run_natural_data_smoke(
            pool_manifest=args.pool_manifest,
            feature_store=args.feature_store,
            data_dir=args.data_dir,
            copy_receipt=args.copy_receipt,
            output=args.output,
            central_ledger=args.central_ledger,
            fold=args.fold,
            sequence_count=args.sequence_count,
            sample_count=args.sample_count,
            memory_fraction=args.memory_fraction,
        )
    else:
        result = run_smoke(args.output)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
