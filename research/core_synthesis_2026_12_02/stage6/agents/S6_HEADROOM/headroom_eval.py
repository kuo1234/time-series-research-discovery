#!/usr/bin/env python3
"""Official per-series metric evaluation for S6_HEADROOM."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STAGE6 = HERE.parents[1]
RESEARCH = STAGE6.parent
GEO_DIR = STAGE6 / "agents/S6_GEO"
for path in (RESEARCH / "stage4/harness", RESEARCH / "stage5/agents/S5_P5", GEO_DIR, HERE):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import geo_eval
import geo_run

GEO_ROOT = Path(os.environ.get("GEO_ROOT", Path.home() / "geo_pilot/core2612"))
GEO_OUT = Path(os.environ.get("GEO_OUT", Path.home() / "geo_pilot/out_full"))
ARMS = ("H0", "H-R", "H-Q", "H-RQ", "H-R-sham", "H-Q-sham")
STATS = ("x30", "k3")
KEYS = [f"{arm}_{stat}" for stat in STATS for arm in ARMS]
META: pd.DataFrame | None = None
EVAL_KEYS = KEYS


def evaluate_task(task: tuple) -> dict:
    task_started = time.perf_counter()
    name, crop, expected_t, score_path, metric_path, label_path, data_path = task
    import s4_metrics

    score_path = Path(score_path)
    metric_path = Path(metric_path)
    with np.load(score_path, allow_pickle=False) as saved:
        fingerprint = str(saved["code_fingerprint"].item())
        scores = {key: np.asarray(saved[key], dtype=np.float64) for key in EVAL_KEYS}
    if metric_path.is_file():
        try:
            existing = json.loads(metric_path.read_text())
            if (
                existing.get("score_fingerprint") == fingerprint
                and set(EVAL_KEYS).issubset(existing.get("metrics", {}))
            ):
                return {"series": name, "status": "SKIPPED_EXISTING"}
        except (OSError, json.JSONDecodeError):
            pass

    label = np.asarray(np.load(label_path), dtype=np.uint8)
    raw = pd.read_csv(data_path, usecols=["Data"])["Data"].to_numpy(dtype=np.float64)
    if crop:
        raw = raw[:40_000]
        label = label[:40_000]
    if len(label) != expected_t or len(raw) != expected_t:
        raise RuntimeError(f"{name}: label/raw length mismatch")
    if set(np.unique(label)) - {0, 1}:
        raise RuntimeError(f"{name}: non-binary label vector")
    for key, score in scores.items():
        if score.shape != (expected_t,) or not np.isfinite(score).all():
            raise RuntimeError(f"{name}: invalid {key} point score")
    events = geo_eval.events_of(label)
    row = geo_eval.row_meta(META, name, expected_t)
    rows = s4_metrics.evaluate_one(row, label, raw, scores)
    metrics: dict[str, dict] = {key: {} for key in EVAL_KEYS}
    errors: dict[str, str] = {}
    for item in rows:
        if item["scope"] != "whole_series":
            continue
        method, metric, value = item["method"], item["metric"], item["value"]
        if metric in ("VUS-PR", "AUC-PR"):
            metrics[method][metric] = (
                float(value) if isinstance(value, (int, float, np.floating)) else str(value)
            )
        elif metric == "official_error":
            errors[method] = str(value)
    for key in EVAL_KEYS:
        metrics[key].update(geo_eval.budget_metrics(scores[key], label))
        if key in errors:
            metrics[key]["official_error"] = errors[key]

    record = {
        "series": name,
        "T": int(expected_t),
        "n_events": int(len(events)),
        "event_lengths": [int(end - start) for start, end in events],
        "score_fingerprint": fingerprint,
        "metrics": metrics,
        "eval_seconds": time.perf_counter() - task_started,
    }
    metric_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = metric_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, allow_nan=True, sort_keys=True))
    os.replace(tmp, metric_path)
    return {"series": name, "status": "DONE", "n_events": len(events)}


def main() -> int:
    global EVAL_KEYS, META

    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path(os.environ.get("HEADROOM_OUT", Path.home() / "geo_pilot/headroom_a1_full")))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--only", type=str, default="")
    parser.add_argument("--h0-only", action="store_true")
    args = parser.parse_args()
    if args.h0_only:
        EVAL_KEYS = ("H0_x30", "H0_k3")
    if args.workers < 1:
        raise ValueError("--workers must be positive")

    pool = geo_run.load_pool()
    if args.only:
        requested = [item for item in args.only.split(",") if item]
        pool = pool[pool.series.isin(requested)]
        if len(pool) != len(requested):
            raise RuntimeError("some --only series are not in the P5 pool")
    META = pd.read_csv(
        GEO_ROOT / "S4_BENCH/data/dev_series_v1.csv",
        usecols=["id", "dataset", "family", "train_end"],
    ).set_index("id")

    sp = Path(os.environ["S4LAB_SP"])
    tasks = []
    for row in pool.itertuples(index=False):
        name = str(row.series)
        score_path = args.out / "scores" / f"{name}.npz"
        if not score_path.is_file():
            raise RuntimeError(f"missing score file for {name}")
        tasks.append(
            (
                name,
                bool(row.crop),
                int(row.T),
                str(score_path),
                str(args.out / "metrics" / f"{name}.json"),
                str(GEO_ROOT / f"S5_P4/store/labels/{name}.npy"),
                str(sp / f"data/tsbadu/TSB-AD-U/{name}.csv"),
            )
        )

    start = time.perf_counter()
    completed = 0
    with Pool(args.workers) as workers:
        for result in workers.imap_unordered(evaluate_task, tasks):
            completed += 1
            if completed % 10 == 0 or completed == len(tasks):
                print(
                    json.dumps(
                        {
                            "evaluated": completed,
                            "of": len(tasks),
                            "last": result,
                            "elapsed_s": round(time.perf_counter() - start, 1),
                        }
                    ),
                    flush=True,
                )
    print(json.dumps({"summary": {"evaluated": completed, "wall_s": time.perf_counter() - start}}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
