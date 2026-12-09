#!/usr/bin/env python3
"""Measure peak RSS of chunked W3 preprocessing on a synthetic 650k sequence."""
from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import numpy as np
import psutil

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from prepare_w1c_materials import fixed_view_starts
from s6_scoring import apply_pcw_state, fit_pcw_state
from s6_w3_scoring import (
    W3_REFERENCE_LIMIT,
    _validate_starts,
    reference_pool_indices,
)
from s6_runtime import kuo_gpu_slot_guard

PATCHES = 225
CLIP_DIM = 896
GIB = 1024**3


def _peak_rss_gib() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform.startswith("linux"):
        peak *= 1024
    return float(peak / GIB)


def measure_peak_memory(*, length: int, output: Path, chunk_windows: int = 8) -> dict:
    if length < 650_000:
        raise ValueError("the W3 lab memory profile must cover at least 650,000 points")
    if chunk_windows < 1:
        raise ValueError("chunk_windows must be positive")
    starts = fixed_view_starts(length)
    shape = (len(starts), PATCHES, CLIP_DIM)
    bank_bytes = int(np.prod(shape, dtype=np.int64) * np.dtype(np.float16).itemsize)
    process = psutil.Process()
    memory_before = psutil.virtual_memory()
    estimated_working_set = bank_bytes / GIB + 3.0
    required_headroom = estimated_working_set * 1.25
    if memory_before.available / GIB < required_headroom:
        raise RuntimeError(
            "memory profile deferred to avoid exhausting host RAM: "
            f"available={memory_before.available / GIB:.2f} GiB, "
            f"estimated working set plus headroom={required_headroom:.2f} GiB"
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    max_sampled_rss = process.memory_info().rss
    rng = np.random.default_rng(20261218)
    with tempfile.TemporaryDirectory(
        prefix="s6-w3-memory-profile-", dir=output.parent
    ) as temporary:
        feature_path = Path(temporary) / "synthetic_clip.npy"
        bank = np.lib.format.open_memmap(
            feature_path, mode="w+", dtype=np.float16, shape=shape
        )
        for begin in range(0, len(starts), chunk_windows):
            end = min(len(starts), begin + chunk_windows)
            chunk = rng.standard_normal(
                (end - begin, PATCHES, CLIP_DIM), dtype=np.float32
            ).astype(np.float16)
            bank[begin:end] = chunk
            max_sampled_rss = max(
                max_sampled_rss, process.memory_info().rss
            )
        bank.flush()

        _validate_starts(bank, starts, length=length)
        max_sampled_rss = max(max_sampled_rss, process.memory_info().rss)

        pool = reference_pool_indices(len(starts), W3_REFERENCE_LIMIT)
        clean_references = np.asarray(bank[pool], dtype=np.float32)
        state = fit_pcw_state(clean_references)
        transformed_references = apply_pcw_state(clean_references, state)
        max_sampled_rss = max(max_sampled_rss, process.memory_info().rss)
        del transformed_references, clean_references, state

        mapped_file = bank._mmap
        del bank
        mapped_file.close()

    memory_after = psutil.virtual_memory()
    measured_peak = max(_peak_rss_gib(), max_sampled_rss / GIB)
    report = {
        "status": "PASS_SYNTHETIC_RESOURCE_PROFILE",
        "purpose": "synthetic memory measurement only; no study data or evaluation metrics",
        "profiled_components": [
            "chunked float16 visual feature bank write and validation",
            "PCW fit and transform over the fixed 400-window reference pool",
        ],
        "sequence_length": int(length),
        "window": 240,
        "stride": 60,
        "window_count": int(len(starts)),
        "feature_shape": list(shape),
        "feature_dtype": "float16",
        "feature_bank_bytes": bank_bytes,
        "feature_bank_gib": bank_bytes / GIB,
        "chunk_windows": int(chunk_windows),
        "reference_pool_size": int(len(reference_pool_indices(len(starts)))),
        "host_total_memory_gib": float(memory_before.total / GIB),
        "host_available_before_gib": float(memory_before.available / GIB),
        "host_available_after_gib": float(memory_after.available / GIB),
        "process_peak_rss_gib": measured_peak,
        "sampled_peak_rss_gib": float(max_sampled_rss / GIB),
        "headroom_rule": (
            "profile only runs when live available memory covers estimated bank "
            "+ PCW working set + 25% safety headroom; Kuo slot guard also "
            "requires >=20 GiB available; no fixed RSS cap"
        ),
        "estimated_working_set_gib": float(estimated_working_set),
        "required_live_headroom_gib": float(required_headroom),
    }
    output.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--length", type=int, default=650_000)
    parser.add_argument("--chunk-windows", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with kuo_gpu_slot_guard(
        agent="S6_W3_MEMORY_PROFILE",
        purpose="synthetic 650k-point W3 peak-RSS preflight",
    ):
        print(
            json.dumps(
                measure_peak_memory(
                    length=args.length,
                    output=args.output,
                    chunk_windows=args.chunk_windows,
                ),
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
        )


if __name__ == "__main__":
    main()
