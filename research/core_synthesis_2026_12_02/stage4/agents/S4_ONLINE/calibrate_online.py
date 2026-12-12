#!/usr/bin/env python3
"""Supplementary legal operating-point check using only normal train prefixes.

This reuses frozen layer-12 tokens. It prequentially scores the wholly
train-prefix windows, selects each online arm's threshold at the train-score
99th percentile, then evaluates only post-train points. No labels enter
threshold selection.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.home() / "core2612/S4_ONLINE"
sys.path.insert(0, str(ROOT))
import online_runner as runner  # noqa: E402


def event_intervals(label: np.ndarray) -> list[tuple[int, int]]:
    y = np.asarray(label, dtype=np.uint8)
    starts = np.flatnonzero(np.diff(np.r_[0, y, 0].astype(np.int8)) == 1)
    ends = np.flatnonzero(np.diff(np.r_[0, y, 0].astype(np.int8)) == -1)
    return [(int(a), int(b)) for a, b in zip(starts, ends)]


def n_episodes(mask: np.ndarray) -> int:
    x = np.asarray(mask, dtype=bool)
    return int(np.sum(np.diff(np.r_[False, x, False].astype(np.int8)) == 1))


def main() -> None:
    import torch

    runtime = runner.start_gpu_runtime(torch)
    started = time.perf_counter()
    started_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    gpu_seconds = 0.0
    run_rows = json.loads((ROOT / "series_run_manifest.json").read_text())
    all_input_hashes = []
    rows = []
    exclusions = []
    online_methods = (
        "ON_K0", "ON_K1", "ON_M1", "ON_M23", "ON_FULL",
        "ON_K1_raw", "ON_FULL_raw",
    )

    for meta in run_rows:
        cohort = str(meta["cohort"])
        if cohort not in {"multi_event", "single_event_ucr"}:
            continue
        series_id = str(meta["id"])
        key = runner.record_key(series_id)
        token_path = ROOT / "tokens" / f"{key}.npy"
        score_path = ROOT / "scores" / f"{key}.npz"
        tokens = np.load(token_path, mmap_mode="r")
        with np.load(score_path, allow_pickle=False) as stored:
            starts = np.asarray(stored["starts"], dtype=np.int64)
            label = np.asarray(stored["label"], dtype=np.uint8)
            test_scores = {
                method: np.asarray(stored[f"score_{method}"], dtype=np.float32)
                for method in online_methods
            }
        train_end = int(meta["train_end"])
        if np.any(label[:train_end]):
            exclusions.append({
                "id": series_id,
                "cohort": cohort,
                "group": meta["group"],
                "reason": "train prefix contains positive labels; not legal for calibration",
                "n_train_anomaly_points": int(np.sum(label[:train_end])),
            })
            continue
        n_train = int(meta["n_train_windows"])
        if n_train < 5:
            exclusions.append({
                "id": series_id,
                "cohort": cohort,
                "group": meta["group"],
                "reason": "fewer than five train-contained windows",
                "n_train_anomaly_points": 0,
            })
            continue
        if np.any(starts[:n_train] + runner.W > train_end):
            raise RuntimeError(f"train-window boundary mismatch: {series_id}")

        # With train_end=0, online_score uses the first four train views only
        # as warmup and then scores each subsequent view against prior views.
        gpu_start = torch.cuda.Event(enable_timing=True)
        gpu_end = torch.cuda.Event(enable_timing=True)
        gpu_start.record()
        calibration, _, _ = runner.online_score(
            tokens[:n_train], starts[:n_train], 0, train_end, torch
        )
        gpu_end.record()
        torch.cuda.synchronize()
        gpu_seconds += gpu_start.elapsed_time(gpu_end) / 1000.0
        train_intervals = event_intervals(label)
        test_mask = np.arange(len(label)) >= train_end
        normal_test = test_mask & (label == 0)
        for method in online_methods:
            calibration_score = np.asarray(calibration[method]["score"], dtype=float)
            covered = (
                np.asarray(calibration[method]["stitch_count"]) > 0
            ) & (np.arange(train_end) < train_end)
            values = calibration_score[covered & np.isfinite(calibration_score)]
            if len(values) < 100:
                exclusions.append({
                    "id": series_id,
                    "cohort": cohort,
                    "group": meta["group"],
                    "method": method,
                    "reason": f"insufficient finite train calibration points ({len(values)})",
                    "n_train_anomaly_points": 0,
                })
                continue
            threshold = float(np.quantile(values, 0.99))
            pred = test_mask & (test_scores[method] > threshold)
            event_hits = sum(
                bool(np.any(pred[max(a, train_end):b]))
                for a, b in train_intervals if b > train_end
            )
            test_events = sum(b > train_end for _, b in train_intervals)
            false_positive_points = int(np.sum(pred & (label == 0)))
            rows.append({
                "id": series_id, "cohort": cohort, "family": meta["family"],
                "group": meta["group"], "method": method,
                "train_end": train_end, "n_train_windows": n_train,
                "n_calibration_windows": int(
                    calibration[method]["diagnostics"]["scored_windows"]
                ),
                "n_calibration_points": int(len(values)),
                "threshold_q99_train": threshold,
                "n_test_points": int(test_mask.sum()),
                "n_normal_test_points": int(normal_test.sum()),
                "false_positive_points": false_positive_points,
                "point_far": (
                    false_positive_points / int(normal_test.sum())
                    if normal_test.any() else np.nan
                ),
                "n_test_events": int(test_events),
                "event_hits": int(event_hits),
                "event_recall": (
                    event_hits / test_events if test_events else np.nan
                ),
                "false_positive_episodes": n_episodes(pred & (label == 0)),
                "event_definition": "contiguous positive-label intervals; exact overlap",
                "threshold_rule": "99th percentile of causal train-prefix point scores",
            })
        all_input_hashes.append(str(meta["token_file_sha256"]))
        del tokens, calibration

    detail = pd.DataFrame(rows)
    detail.to_csv(ROOT / "legal_threshold_per_series.csv", index=False)
    pd.DataFrame(exclusions).to_csv(ROOT / "legal_threshold_exclusions.csv", index=False)
    group = (
        detail.groupby(["cohort", "group", "method"], dropna=False)
        .agg(
            event_recall=("event_recall", "mean"),
            point_far=("point_far", "mean"),
            false_positive_episodes=("false_positive_episodes", "mean"),
            n_series=("id", "nunique"),
            n_events=("n_test_events", "sum"),
            event_hits=("event_hits", "sum"),
            n_calibration_points=("n_calibration_points", "sum"),
        )
        .reset_index()
    )
    group.to_csv(ROOT / "legal_threshold_per_group.csv", index=False)
    input_hash = hashlib.sha256("".join(sorted(all_input_hashes)).encode()).hexdigest()
    elapsed = time.perf_counter() - started
    code_sha = runner.file_sha256(Path(__file__).resolve())
    ledger_entry = {
        "agent": "S4_ONLINE",
        "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "purpose": "cached-token causal train-prefix q99 threshold calibration and legal-point evaluation",
        "n_forward": 0,
        "gpu_seconds": round(gpu_seconds, 3),
        "device": runtime["device_name"],
        "code_sha256": code_sha,
        "inputs_sha256": input_hash,
        "status": "ok",
    }
    runner.jsonl_append(runner.REMOTE_LEDGER, ledger_entry)
    runner.jsonl_append(runner.AGENT_LEDGER, ledger_entry)
    meta = {
        "runtime": runtime,
        "started_utc": started_utc,
        "code_sha256": code_sha,
        "input_token_hashes_sha256": input_hash,
        "n_series": int(detail.id.nunique()),
        "n_metric_rows": len(detail),
        "n_excluded_series": len({row["id"] for row in exclusions}),
        "n_exclusion_rows": len(exclusions),
        "excluded_series": sorted({row["id"] for row in exclusions}),
        "methods": list(online_methods),
        "calibration": "causal prequential scoring of train-contained windows; first four views warmup",
        "threshold": "per-series, per-method 99th percentile of covered finite train-prefix point scores",
        "evaluation": "post-train points only; exact-overlap event recall; point FAR and contiguous false-positive episodes",
        "gpu_seconds": round(gpu_seconds, 3),
        "wall_seconds": round(elapsed, 3),
        "encode_forwards": 0,
    }
    (ROOT / "legal_threshold_run.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(meta, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
