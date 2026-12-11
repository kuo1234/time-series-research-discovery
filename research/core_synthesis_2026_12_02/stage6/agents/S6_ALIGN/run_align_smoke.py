#!/usr/bin/env python3
"""Synthetic-only one-epoch integration smoke for the four S6_ALIGN arms."""
from __future__ import annotations

import argparse
import json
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

from align_contract import ALIGNMENT_ARMS
from align_data import AlignmentBatchSource
from align_inference import predict_alignment_windows
from align_model import count_parameters, create_alignment_model
from align_training import _fit_alignment_pass
from alignment import AlignmentConfig
from w2r_data import W2RSequenceFeatures, stitch_window_probabilities
from w2r_selection import PairSelection, l2_normalize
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


def run_smoke(output: Path | None = None) -> dict:
    torch.set_num_threads(1)
    started = time.perf_counter()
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
            alignment_config=AlignmentConfig(),
            standardizer=standardizer,
            max_rss_gib=None,
        )
        batch = source._build_batch(repeated_samples, weight.copy())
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
            config=AlignmentConfig(),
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run_smoke(args.output)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
