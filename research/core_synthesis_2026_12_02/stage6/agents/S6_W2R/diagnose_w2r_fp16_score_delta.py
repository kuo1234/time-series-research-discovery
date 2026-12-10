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
from w2r_selection import slice_pair_selection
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
    selected_sequences = []
    started = time.perf_counter()
    try:
        for name in fold_index["heldout_sequences"]:
            feature = store.load_sequence(name, load_pcw_state=False)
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
            differences = rounded_scores.astype(np.float64) - source_scores.astype(
                np.float64
            )
            all_f32.extend(source_scores.reshape(-1).tolist())
            all_f16.extend(rounded_scores.reshape(-1).tolist())
            rows.append(
                {
                    "sequence": str(name),
                    "query_count": int(count),
                    "mean_abs_probability_delta": float(np.mean(np.abs(differences))),
                    "max_abs_probability_delta": float(np.max(np.abs(differences))),
                    "rmse_probability_delta": float(
                        np.sqrt(np.mean(np.square(differences)))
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
        "float16_token_file": str(feature_store / store.index["token_file"]),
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
