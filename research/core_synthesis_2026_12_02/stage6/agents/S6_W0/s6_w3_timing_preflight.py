#!/usr/bin/env python3
"""Synthetic longest-sequence timing preflight for the S6 W3 metrics."""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import resource
import time
from pathlib import Path

import numba
import numpy as np
import pandas as pd
import stumpy

import lab
from hydra_adapter import run_official_hydra
from s6_w3_scoring import score_native_raw_reference


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _persist(path: Path, result: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--materials", type=Path, required=True)
    parser.add_argument("--hydra-repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, required=True)
    args = parser.parse_args()

    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite timing result: {args.output}")
    if numba.get_num_threads() != 8:
        raise RuntimeError(
            f"expected NUMBA_NUM_THREADS=8; found {numba.get_num_threads()}"
        )

    manifest = pd.read_csv(args.materials, dtype=str, keep_default_na=False)
    w3 = manifest.loc[manifest.material_class.eq("W3_EXTRA")]
    if len(w3) != 30:
        raise RuntimeError(f"expected 30 W3_EXTRA rows; found {len(w3)}")
    sequence_length = max(int(value) for value in w3.interval_length)
    if sequence_length < 650_000:
        raise RuntimeError(
            f"frozen longest W3 sequence is unexpectedly short: {sequence_length}"
        )

    seed = 20261210
    rng = np.random.default_rng(seed)
    series = rng.standard_normal(sequence_length, dtype=np.float64)
    series += 0.15 * np.sin(
        np.arange(sequence_length, dtype=np.float64) / 997.0
    )
    labels = np.zeros(sequence_length, dtype=np.uint8)
    for start in range(5_000, sequence_length - 500, 20_000):
        labels[start : start + 120] = 1
    synthetic_scores = rng.standard_normal(sequence_length, dtype=np.float64)
    synthetic_scores[labels == 1] += 2.0

    series_sha = hashlib.sha256(
        np.ascontiguousarray(series, dtype="<f8").view(np.uint8)
    ).hexdigest()
    labels_sha = hashlib.sha256(
        np.ascontiguousarray(labels, dtype="u1").view(np.uint8)
    ).hexdigest()
    code_path = Path(__file__).resolve()
    code_sha = _sha256(code_path)

    result = {
        "status": "IN_PROGRESS",
        "purpose": "synthetic timing only; no study series, labels, or effect metrics",
        "sequence_length": int(sequence_length),
        "synthetic_seed": seed,
        "synthetic_series_sha256_le_f64": series_sha,
        "synthetic_label_sha256_u8": labels_sha,
        "numba_threads": int(numba.get_num_threads()),
        "stumpy_import": "PASS",
        "stumpy_version": str(getattr(stumpy, "__version__", "unknown")),
        "official_hydra_repository": str(args.hydra_repo.resolve()),
        "official_hydra_revision": "5f76abee37833eed0365c2da69f1afc2d22ef0ab",
        "hydra_ann_backend_auto_resolution": "sklearn (hnswlib unavailable)",
        "vus_pr_sw": 100,
        "timings": {},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    _persist(args.output, result)

    def record(name: str, seconds: float, details: dict) -> None:
        row = {
            "agent": "S6_W3_TIMING_PREFLIGHT",
            "host": "kuo",
            "utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "purpose": f"synthetic {sequence_length}-point timing: {name}",
            "sequence_length": int(sequence_length),
            "cpu_seconds": round(float(seconds), 6),
            "numba_threads": int(numba.get_num_threads()),
            "synthetic_series_sha256": series_sha,
            "timing_script_sha256": code_sha,
            "timing_script_path": str(code_path),
            "device": "cpu",
            "status": "ok",
            **details,
        }
        args.ledger.parent.mkdir(parents=True, exist_ok=True)
        with args.ledger.open("a") as stream:
            stream.write(json.dumps(row, sort_keys=True) + "\n")

    print(
        json.dumps(
            {
                "stage": "matrix_profile_start",
                "sequence_length": sequence_length,
                "numba_threads": numba.get_num_threads(),
            }
        ),
        flush=True,
    )
    started = time.perf_counter()
    mp = score_native_raw_reference(series)
    elapsed = time.perf_counter() - started
    if (
        mp["point_scores"].shape != (sequence_length,)
        or not np.isfinite(mp["point_scores"]).all()
    ):
        raise RuntimeError(
            "synthetic longest-length Matrix Profile produced invalid point scores"
        )
    result["timings"]["matrix_profile"] = {
        "seconds": elapsed,
        "finite_point_scores": True,
        "window_size": 64,
    }
    record("STUMPY Matrix Profile m=64", elapsed, {"metric": "elapsed seconds"})
    _persist(args.output, result)
    del mp
    print(
        json.dumps({"stage": "matrix_profile_complete", "seconds": elapsed}),
        flush=True,
    )

    print(
        json.dumps(
            {
                "stage": "hydra_start",
                "ann_backend": result["hydra_ann_backend_auto_resolution"],
            }
        ),
        flush=True,
    )
    started = time.perf_counter()
    hydra_scores = run_official_hydra(
        series, repo_root=args.hydra_repo, window_size=30
    )
    elapsed = time.perf_counter() - started
    if (
        hydra_scores.shape != (sequence_length,)
        or not np.isfinite(hydra_scores).all()
    ):
        raise RuntimeError(
            "official HYDRA produced invalid longest-length scores"
        )
    result["timings"]["hydra"] = {
        "seconds": elapsed,
        "finite_point_scores": True,
        "window_size": 30,
        "constructor": "official defaults except required win_size",
    }
    record(
        "official HYDRA",
        elapsed,
        {
            "metric": "elapsed seconds",
            "hydra_revision": result["official_hydra_revision"],
        },
    )
    _persist(args.output, result)
    del hydra_scores
    print(json.dumps({"stage": "hydra_complete", "seconds": elapsed}), flush=True)

    event_count = int(
        np.count_nonzero(np.diff(np.r_[0, labels, 0].astype(np.int8)) == 1)
    )
    print(
        json.dumps(
            {
                "stage": "vus_pr_start",
                "positive_count": int(labels.sum()),
                "event_count": event_count,
            }
        ),
        flush=True,
    )
    started = time.perf_counter()
    vus = float(lab.vus_pr(synthetic_scores, labels, sw=100))
    elapsed = time.perf_counter() - started
    if not np.isfinite(vus):
        raise RuntimeError("synthetic longest-length VUS-PR result is nonfinite")
    result["timings"]["vus_pr"] = {
        "seconds": elapsed,
        "finite_synthetic_metric": True,
        "sw": 100,
    }
    record(
        "Stage 4 VUS-PR sw=100",
        elapsed,
        {"metric": "elapsed seconds", "synthetic_vus_value_omitted": True},
    )
    result["status"] = "PASS_S6_W3_TIMING_PREFLIGHT"
    result["host_peak_rss_gib"] = float(
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2)
    )
    _persist(args.output, result)
    print(
        json.dumps(
            {
                "stage": "all_complete",
                "status": result["status"],
                "timings": result["timings"],
                "host_peak_rss_gib": result["host_peak_rss_gib"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
