#!/usr/bin/env python3
"""Run synthetic-only RR, P-REF, non-learning, and model-arm checks."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from p5_models import create_old_transform_store, synthetic_forward_checks
from p5_nonlearning import synthetic_nonlearning_checks
from p5_pref import synthetic_pref_checks
from rr_features import (
    PATCH_SIDE,
    compute_rr_features,
    feature_names,
)

NO_ENCODE_SENTINEL = "/nonexistent/p5_synthetic_encode_forbidden.pt"


def old_transform_store_synthetic_check() -> dict:
    with tempfile.TemporaryDirectory(prefix="s5p5_old_store_") as temporary:
        root = Path(temporary)
        windows = 2
        arrays = {
            "mean_path": np.zeros((windows, 15, 896), dtype=np.float32),
            "novelty_path": np.zeros((windows, 15, 8), dtype=np.float32),
            "target_path": np.zeros((windows, 15), dtype=np.float32),
            "context_path": np.zeros(12, dtype=np.float32),
            "old_expert_path": np.zeros((windows, 15, 4), dtype=np.float16),
        }
        paths = {}
        for key, value in arrays.items():
            path = root / f"{key}.npy"
            np.save(path, value, allow_pickle=False)
            paths[key] = str(path)
        index = pd.DataFrame([{"series": "synthetic", **paths}])
        store = create_old_transform_store(index)
        batch = store.batch([("synthetic", 0)])
        expected_shapes = ((1, 15, 896), (1, 15, 8), (1, 240, 4), (1, 15), (1, 12))
        actual_shapes = tuple(tuple(value.shape) for value in batch)
        if actual_shapes != expected_shapes:
            raise AssertionError(
                f"OldTransformStore shape mismatch: {actual_shapes}"
            )
        return {
            "status": "PASS_P4_OLD_TRANSFORM_STORE_SYNTHETIC_BATCH",
            "store_class": type(store).__name__,
            "batch_shapes": [list(shape) for shape in actual_shapes],
        }


def synthetic_rr_feature_check() -> dict:
    rng = np.random.default_rng(20261210)
    tokens = rng.normal(size=(4, 225, 896)).astype(np.float32)
    result = compute_rr_features(
        {"RAW": tokens, "PCW": tokens * np.float32(0.97)},
        starts=np.arange(4, dtype=np.int64) * 240,
        sequence_length=960,
        device="cpu",
    )
    if result.features.shape != (4, PATCH_SIDE, 40):
        raise AssertionError(f"RR feature shape mismatch: {result.features.shape}")
    if not np.isfinite(result.features[result.valid]).all():
        raise AssertionError("Synthetic RR feature output is nonfinite")
    if len(feature_names()) != 40 or result.sequence_context.shape != (4,):
        raise AssertionError("RR feature/context schema mismatch")
    return {
        "status": "PASS_SYNTHETIC_RR_FEATURE_SHAPES",
        "features_shape": list(result.features.shape),
        "valid_windows": int(result.valid.sum()),
        "sequence_context_shape": list(result.sequence_context.shape),
        "feature_count": len(result.feature_names),
    }


def main() -> None:
    if os.environ.get("S4LAB_DEVICE") != "cpu":
        raise RuntimeError("Synthetic checks require S4LAB_DEVICE=cpu")
    if os.environ.get("S4LAB_WEIGHTS") != NO_ENCODE_SENTINEL:
        raise RuntimeError("Synthetic checks require a no-encode weights sentinel")
    if torch.cuda.is_available():
        raise RuntimeError("Synthetic checks require CUDA hidden")
    results = {
        "rr_features": synthetic_rr_feature_check(),
        "model_arms": synthetic_forward_checks(device="cpu"),
        "old_transform_store": old_transform_store_synthetic_check(),
        "nonlearning_arms": synthetic_nonlearning_checks(),
        "p_ref": synthetic_pref_checks(),
    }
    if not all(result["status"].startswith("PASS") for result in results.values()):
        raise RuntimeError("One or more synthetic S5-P5 checks failed")
    print(
        json.dumps(
            {
                "status": "PASS_ALL_SYNTHETIC_CHECKS",
                "checks": results,
                "labels_read": False,
                "metrics_computed": False,
                "training_performed": False,
                "external_data_accessed": False,
                "real_sequences_encoded": False,
            },
            indent=2,
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
