#!/usr/bin/env python3
"""Compare trained W2-R C scores from original f32 vs stored f16 tokens.

This is a small, label-free storage-precision diagnostic. Model weights,
selections, distances, time offsets, masks, E features, and query windows are
identical between the two passes; only the token bank's storage rounding
differs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from w2r_data import DiskBackedW2RStore
from w2r_inference import predict_selected_windows
from w2r_model import create_w2r_model
from w2r_selection import select_reference_pairs, slice_pair_selection
from w2r_training import W2RFoldStandardizer, SEEDS


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    os.replace(temporary, path)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _selection_delta(source, rounded) -> dict:
    if source.mask.shape != rounded.mask.shape:
        raise ValueError("float32/float16 reselected pair shapes differ")
    slot_difference = source.mask != rounded.mask
    shared = source.mask & rounded.mask
    ref_difference = (source.reference_indices != rounded.reference_indices) & shared
    patch_difference = (source.patch_indices != rounded.patch_indices) & shared
    return {
        "query_patch_count": int(source.mask.shape[0] * source.mask.shape[1]),
        "selection_slot_count": int(source.mask.size),
        "mask_disagreement_fraction": float(np.mean(slot_difference)),
        "valid_slot_count_source": int(source.mask.sum()),
        "valid_slot_count_float16": int(rounded.mask.sum()),
        "reference_index_disagreement_fraction_on_shared_valid_slots": (
            float(ref_difference.sum() / shared.sum()) if shared.any() else None
        ),
        "argmax_patch_disagreement_fraction_on_shared_valid_slots": (
            float(patch_difference.sum() / shared.sum()) if shared.any() else None
        ),
        "any_pair_change_fraction_by_query_patch": float(
            np.mean(
                np.any(
                    slot_difference
                    | ref_difference
                    | patch_difference,
                    axis=-1,
                )
            )
        ),
        "mean_abs_distance_delta_on_shared_valid_slots": (
            float(
                np.mean(
                    np.abs(
                        source.distances[shared].astype(np.float64)
                        - rounded.distances[shared].astype(np.float64)
                    )
                )
            )
            if shared.any()
            else None
        ),
        "mean_abs_delta_t_change_on_shared_valid_slots": (
            float(
                np.mean(
                    np.abs(
                        source.delta_t[shared].astype(np.float64)
                        - rounded.delta_t[shared].astype(np.float64)
                    )
                )
            )
            if shared.any()
            else None
        ),
    }


def diagnose(
    *,
    feature_store: Path,
    training_root: Path,
    fold: int,
    arm: str,
    seed: int,
    sequence_count: int = 4,
    queries_per_sequence: int = 8,
    output: Path,
) -> dict:
    if arm != "C":
        raise ValueError("precision diagnostic is defined for the frozen C pairing")
    if seed not in SEEDS or fold not in (1, 2, 3, 4, 5):
        raise ValueError("diagnostic fold/seed is not in the frozen run")
    if sequence_count < 1 or queries_per_sequence < 1:
        raise ValueError("diagnostic subset sizes must be positive")
    store = DiskBackedW2RStore(feature_store)
    if store.index.get("token_dtype") != "float16":
        raise ValueError("active feature store is not the authorized float16 variant")
    original_path = feature_store / str(store.index["source_float32_token_file"])
    if not original_path.is_file():
        raise FileNotFoundError(f"original float32 token source missing: {original_path}")
    conversion_receipt_path = feature_store.parent / "feature_store_fp16_conversion.json"
    if not conversion_receipt_path.is_file():
        raise FileNotFoundError(
            f"float16 conversion receipt missing: {conversion_receipt_path}"
        )
    conversion_receipt = json.loads(conversion_receipt_path.read_text())
    active_token_path = feature_store / str(store.index["token_file"])
    if (
        conversion_receipt.get("status") != "PASS_FLOAT16_TOKEN_STORE_CONVERSION"
        or Path(conversion_receipt.get("source_token_file", "")).resolve()
        != original_path.resolve()
        or Path(conversion_receipt.get("converted_token_file", "")).resolve()
        != active_token_path.resolve()
        or int(conversion_receipt.get("source_token_file_bytes", -1))
        != original_path.stat().st_size
        or int(conversion_receipt.get("converted_token_file_bytes", -1))
        != active_token_path.stat().st_size
        or conversion_receipt.get("converted_token_file_sha256") is None
        or conversion_receipt.get("source_float32_token_sha256") is None
    ):
        raise ValueError("float16 conversion receipt does not bind both token files")

    checkpoint = training_root / "models" / f"fold_{fold}" / arm / f"seed_{seed}.pt"
    checkpoint_receipt = checkpoint.with_suffix(".receipt.json")
    if not checkpoint.is_file() or not checkpoint_receipt.is_file():
        raise FileNotFoundError(f"trained diagnostic checkpoint is incomplete: {checkpoint}")
    receipt = json.loads(checkpoint_receipt.read_text())
    if (
        receipt.get("status") != "PASS_TRAINED"
        or receipt.get("token_storage_dtype") != "float16"
    ):
        raise ValueError("diagnostic checkpoint was not trained against float16 storage")
    loaded = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = create_w2r_model(arm)
    model.load_state_dict(loaded["state_dict"], strict=True)
    model.eval()
    scaler_state = loaded["standardizer"]
    scaler = W2RFoldStandardizer()
    scaler.mean_ = np.asarray(scaler_state["mean"], dtype=np.float32)
    scaler.scale_ = np.asarray(scaler_state["scale"], dtype=np.float32)
    scaler.constant_ = np.asarray(scaler_state["constant"], dtype=bool)

    original = np.memmap(
        original_path,
        dtype=np.float32,
        mode="r",
        shape=(int(store.index["total_windows"]), 225, 896),
    )
    fold_index = json.loads(
        (feature_store / "folds" / f"fold_{fold}.json").read_text()
    )
    rows = []
    all_f32 = []
    all_f16 = []
    all_reselected_f32 = []
    all_reselected_f16 = []
    selected_sequences = []
    started = time.perf_counter()
    try:
        for name in fold_index["heldout_sequences"]:
            feature = store.load_sequence(name, load_pcw_state=False)
            starts = np.asarray(feature.starts, dtype=np.int64)
            valid = np.flatnonzero(feature.valid_windows)
            if len(valid) < 1:
                continue
            count = min(queries_per_sequence, len(valid))
            positions = np.linspace(0, len(valid) - 1, count).round().astype(np.int64)
            indexes = valid[positions]
            row = store.records[name]
            begin = int(row["window_offset"])
            end = begin + int(row["window_count"])
            selection = slice_pair_selection(feature.selection, indexes)
            scaled_e = scaler.transform(
                feature.e_features, feature.valid_windows
            )[indexes]
            source_query = np.asarray(original[begin + indexes], dtype=np.float32)
            source_bank = original[begin:end]
            rounded_query = np.asarray(feature.query_tokens[indexes])
            rounded_bank = feature.reference_tokens
            reference_map = feature.reference_window_indices
            source_reselected = select_reference_pairs(
                source_query,
                np.asarray(source_bank[reference_map], dtype=np.float32),
                feature.reference_starts,
                starts[indexes],
                device="cpu",
            )
            rounded_reselected = select_reference_pairs(
                rounded_query,
                np.asarray(rounded_bank[reference_map], dtype=np.float32),
                feature.reference_starts,
                starts[indexes],
                device="cpu",
            )
            source_scores = predict_selected_windows(
                model,
                source_query,
                scaled_e,
                selection,
                source_bank,
                reference_window_indices=reference_map,
                device="cpu",
            )["window_probabilities"]
            rounded_scores = predict_selected_windows(
                model,
                rounded_query,
                scaled_e,
                selection,
                rounded_bank,
                reference_window_indices=reference_map,
                device="cpu",
            )["window_probabilities"]
            source_reselected_scores = predict_selected_windows(
                model,
                source_query,
                scaled_e,
                source_reselected,
                source_bank,
                reference_window_indices=reference_map,
                device="cpu",
            )["window_probabilities"]
            rounded_reselected_scores = predict_selected_windows(
                model,
                rounded_query,
                scaled_e,
                rounded_reselected,
                rounded_bank,
                reference_window_indices=reference_map,
                device="cpu",
            )["window_probabilities"]
            differences = rounded_scores.astype(np.float64) - source_scores.astype(
                np.float64
            )
            reselected_differences = (
                rounded_reselected_scores.astype(np.float64)
                - source_reselected_scores.astype(np.float64)
            )
            all_f32.extend(source_scores.reshape(-1).tolist())
            all_f16.extend(rounded_scores.reshape(-1).tolist())
            all_reselected_f32.extend(
                source_reselected_scores.reshape(-1).tolist()
            )
            all_reselected_f16.extend(
                rounded_reselected_scores.reshape(-1).tolist()
            )
            rows.append(
                {
                    "sequence": str(name),
                    "query_count": int(count),
                    "mean_abs_probability_delta": float(np.mean(np.abs(differences))),
                    "max_abs_probability_delta": float(np.max(np.abs(differences))),
                    "rmse_probability_delta": float(
                        np.sqrt(np.mean(np.square(differences)))
                    ),
                    "reselected_pair_selection": _selection_delta(
                        source_reselected, rounded_reselected
                    ),
                    "reselected_score_mean_abs_probability_delta": float(
                        np.mean(np.abs(reselected_differences))
                    ),
                    "reselected_score_max_abs_probability_delta": float(
                        np.max(np.abs(reselected_differences))
                    ),
                    "reselected_score_rmse_probability_delta": float(
                        np.sqrt(np.mean(np.square(reselected_differences)))
                    ),
                }
            )
            selected_sequences.append(str(name))
            if len(selected_sequences) >= sequence_count:
                break
    finally:
        del original
    if not rows:
        raise ValueError("precision diagnostic found no valid held-out query windows")
    source_scores = np.asarray(all_f32, dtype=np.float64)
    rounded_scores = np.asarray(all_f16, dtype=np.float64)
    delta = rounded_scores - source_scores
    source_reselected_scores = np.asarray(all_reselected_f32, dtype=np.float64)
    rounded_reselected_scores = np.asarray(all_reselected_f16, dtype=np.float64)
    reselected_delta = rounded_reselected_scores - source_reselected_scores
    selection_rows = [row["reselected_pair_selection"] for row in rows]
    payload = {
        "status": "PASS_FP16_VS_FLOAT32_SCORE_DIAGNOSTIC",
        "scope": "label-free small held-out subset; same trained model and frozen pair selection",
        "fold": fold,
        "arm": arm,
        "seed": seed,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": _sha256_file(checkpoint),
        "checkpoint_token_storage_dtype": receipt["token_storage_dtype"],
        "float32_token_file": str(original_path),
        "float32_token_file_bytes": int(original_path.stat().st_size),
        "float32_token_file_sha256_from_conversion_receipt": conversion_receipt[
            "source_float32_token_sha256"
        ],
        "float16_token_file": str(active_token_path),
        "float16_token_file_sha256_from_conversion_receipt": conversion_receipt[
            "converted_token_file_sha256"
        ],
        "conversion_receipt": str(conversion_receipt_path),
        "conversion_receipt_sha256": _sha256_file(conversion_receipt_path),
        "sequence_count": len(rows),
        "query_count": int(sum(row["query_count"] for row in rows)),
        "window_column_score_count": int(len(source_scores)),
        "mean_probability_f32": float(source_scores.mean()),
        "mean_probability_f16_storage": float(rounded_scores.mean()),
        "mean_abs_probability_delta": float(np.mean(np.abs(delta))),
        "median_abs_probability_delta": float(np.median(np.abs(delta))),
        "p95_abs_probability_delta": float(np.quantile(np.abs(delta), 0.95)),
        "max_abs_probability_delta": float(np.max(np.abs(delta))),
        "rmse_probability_delta": float(np.sqrt(np.mean(np.square(delta)))),
        "same_frozen_selection_score_delta": {
            "mean_abs_probability_delta": float(np.mean(np.abs(delta))),
            "median_abs_probability_delta": float(np.median(np.abs(delta))),
            "p95_abs_probability_delta": float(np.quantile(np.abs(delta), 0.95)),
            "max_abs_probability_delta": float(np.max(np.abs(delta))),
            "rmse_probability_delta": float(
                np.sqrt(np.mean(np.square(delta)))
            ),
        },
        "reselected_pair_score_delta": {
            "mean_abs_probability_delta": float(
                np.mean(np.abs(reselected_delta))
            ),
            "median_abs_probability_delta": float(
                np.median(np.abs(reselected_delta))
            ),
            "p95_abs_probability_delta": float(
                np.quantile(np.abs(reselected_delta), 0.95)
            ),
            "max_abs_probability_delta": float(
                np.max(np.abs(reselected_delta))
            ),
            "rmse_probability_delta": float(
                np.sqrt(np.mean(np.square(reselected_delta)))
            ),
        },
        "selection_difference": {
            "scope": (
                "same held-out queries; independently rerun deterministic KNN "
                "selection on float32 and rounded float16 token banks"
            ),
            "mean_mask_disagreement_fraction": float(
                np.mean(
                    [row["mask_disagreement_fraction"] for row in selection_rows]
                )
            ),
            "mean_reference_index_disagreement_fraction_on_shared_valid_slots": float(
                np.mean(
                    [
                        row[
                            "reference_index_disagreement_fraction_on_shared_valid_slots"
                        ]
                        for row in selection_rows
                    ]
                )
            ),
            "mean_argmax_patch_disagreement_fraction_on_shared_valid_slots": float(
                np.mean(
                    [
                        row[
                            "argmax_patch_disagreement_fraction_on_shared_valid_slots"
                        ]
                        for row in selection_rows
                    ]
                )
            ),
            "mean_any_pair_change_fraction_by_query_patch": float(
                np.mean(
                    [
                        row["any_pair_change_fraction_by_query_patch"]
                        for row in selection_rows
                    ]
                )
            ),
            "mean_abs_distance_delta_on_shared_valid_slots": float(
                np.mean(
                    [
                        row["mean_abs_distance_delta_on_shared_valid_slots"]
                        for row in selection_rows
                    ]
                )
            ),
            "mean_abs_delta_t_change_on_shared_valid_slots": float(
                np.mean(
                    [
                        row["mean_abs_delta_t_change_on_shared_valid_slots"]
                        for row in selection_rows
                    ]
                )
            ),
        },
        "per_sequence": rows,
        "elapsed_wall_seconds": float(time.perf_counter() - started),
        "training_recipe_changed": False,
    }
    _atomic_json(output, payload)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature-store", type=Path, required=True)
    parser.add_argument("--training-root", type=Path, required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--arm", default="C")
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--sequence-count", type=int, default=4)
    parser.add_argument("--queries-per-sequence", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            diagnose(
                feature_store=args.feature_store,
                training_root=args.training_root,
                fold=args.fold,
                arm=args.arm,
                seed=args.seed,
                sequence_count=args.sequence_count,
                queries_per_sequence=args.queries_per_sequence,
                output=args.output,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
