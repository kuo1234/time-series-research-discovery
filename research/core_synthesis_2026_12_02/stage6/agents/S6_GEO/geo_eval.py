#!/usr/bin/env python3
"""S6_GEO evaluation: official harness VUS-PR (stage4/harness/s4_metrics.py::evaluate_one, whole-series)
for every saved score vector, plus descriptive secondary metrics.  One JSON per series (resumable).

Cropped series (P5 rule: first 40,000 points) are evaluated on the cropped label / cropped raw x, the same
geometry as the scores (the P5 pool contract); the TSB-AD window length is taken from the cropped x.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[2]
for rel in ("stage4/harness", "stage5/agents/S5_P5"):
    if str(RESEARCH / rel) not in sys.path:
        sys.path.insert(0, str(RESEARCH / rel))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

GEO_ROOT = Path(os.environ.get("GEO_ROOT", Path.home() / "geo_pilot/core2612"))
BUDGET_P = 0.01
LONG_EVENT = 100
KEYS = [f"{arm}_{stat}" for stat in ("x30", "k3") for arm in ("G0", "G1", "G2", "G3", "G4")]


def events_of(label: np.ndarray) -> list[tuple[int, int]]:
    edges = np.diff(np.r_[False, np.asarray(label, bool), False].astype(np.int8))
    return list(zip(np.flatnonzero(edges == 1).tolist(), np.flatnonzero(edges == -1).tolist()))


def budget_metrics(score: np.ndarray, label: np.ndarray, p: float = BUDGET_P) -> dict:
    """Fixed candidate budget: the top ceil(p*T) points by score (stable ties).

    event_recall  - share of events containing >= 1 selected point.
    coverage_long - share of the points of long events (length >= 100) that are selected (NaN if none).
    coverage_all  - the same over all events.
    """
    s = np.asarray(score, dtype=np.float64)
    y = np.asarray(label).astype(bool)
    k = int(math.ceil(p * len(s)))
    selected = np.zeros(len(s), dtype=bool)
    selected[np.argsort(-s, kind="stable")[:k]] = True
    events = events_of(y)
    if not events:
        return {"event_recall": float("nan"), "coverage_long": float("nan"), "coverage_all": float("nan")}
    hit = [bool(selected[a:b].any()) for a, b in events]
    long_ev = [(a, b) for a, b in events if b - a >= LONG_EVENT]
    cov_long = (sum(int(selected[a:b].sum()) for a, b in long_ev) / sum(b - a for a, b in long_ev)
                if long_ev else float("nan"))
    cov_all = sum(int(selected[a:b].sum()) for a, b in events) / sum(b - a for a, b in events)
    return {"event_recall": float(np.mean(hit)), "coverage_long": float(cov_long), "coverage_all": float(cov_all)}


def row_meta(meta_table: pd.DataFrame, name: str, T: int) -> SimpleNamespace:
    sid = f"TSBADU::{name}"
    if sid in meta_table.index:
        r = meta_table.loc[sid]
        return SimpleNamespace(id=sid, dataset=str(r["dataset"]), family=str(r["family"]), train_end=int(r["train_end"]))
    # fallback (never used for whole-series VUS-PR): derive from the file name
    import re
    m = re.search(r"_tr_(\d+)_", name)
    return SimpleNamespace(id=sid, dataset="TSB-AD-U", family=name.split("_")[1], train_end=int(m.group(1)) if m else 0)


def evaluate_series(task: tuple) -> dict:
    name, crop, T, score_path, out_path, label_path, data_path = task
    import s4_metrics  # official harness (read-only)

    out_path = Path(out_path)
    if out_path.is_file():
        return {"series": name, "status": "SKIPPED_EXISTING"}
    t0 = time.perf_counter()
    label = np.asarray(np.load(label_path), dtype=np.uint8)
    raw = pd.read_csv(data_path, usecols=["Data"])["Data"].to_numpy(dtype=np.float64)
    if crop:
        raw = raw[:40_000]
    if len(label) != T or len(raw) != T:
        raise RuntimeError(f"{name}: label/raw length mismatch")
    meta = pd.read_csv(GEO_ROOT / "S4_BENCH/data/dev_series_v1.csv", usecols=["id", "dataset", "family", "train_end"]).set_index("id")
    row = row_meta(meta, name, T)
    with np.load(score_path, allow_pickle=False) as saved:
        scores = {key: np.asarray(saved[key], dtype=np.float64) for key in KEYS}
    rows = s4_metrics.evaluate_one(row, label, raw, scores)
    metrics: dict[str, dict] = {key: {} for key in KEYS}
    for item in rows:
        if item["scope"] == "whole_series" and item["metric"] in ("VUS-PR", "AUC-PR", "official_error", "official_vus_pr_status"):
            value = item["value"]
            metrics[item["method"]][item["metric"]] = (float(value) if isinstance(value, (int, float, np.floating)) else str(value))
    for key in KEYS:
        metrics[key].update(budget_metrics(scores[key], label))
    corr = {}
    for stat in ("x30", "k3"):
        a, b = scores[f"G0_{stat}"], scores[f"G1_{stat}"]
        corr[f"spearman_G0_G1_{stat}"] = float(spearmanr(a, b).statistic) if a.std() > 0 and b.std() > 0 else float("nan")
    record = {"series": name, "T": int(T), "n_events": len(events_of(label)), "metrics": metrics, **corr,
              "eval_seconds": time.perf_counter() - t0}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record))
    os.replace(tmp, out_path)
    return {"series": name, "status": "DONE", "eval_seconds": record["eval_seconds"]}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--only", type=str, default="")
    args = parser.parse_args()
    from geo_run import load_pool  # same pool loader as the runner

    pool = load_pool()
    if args.only:
        pool = pool[pool.series.isin([s for s in args.only.split(",") if s])]
    sp = Path(os.environ["S4LAB_SP"])
    tasks = []
    for r in pool.itertuples(index=False):
        score_path = args.out / "scores" / f"{r.series}.npz"
        if not score_path.is_file():
            raise RuntimeError(f"missing scores for {r.series}")
        tasks.append((str(r.series), bool(r.crop), int(r.T), str(score_path), str(args.out / "metrics" / f"{r.series}.json"),
                      str(GEO_ROOT / f"S5_P4/store/labels/{r.series}.npy"), str(sp / f"data/tsbadu/TSB-AD-U/{r.series}.csv")))
    t0 = time.perf_counter()
    with Pool(args.workers) as workers:
        for i, res in enumerate(workers.imap_unordered(evaluate_series, tasks), 1):
            if i % 10 == 0 or i == len(tasks):
                print(json.dumps({"evaluated": i, "of": len(tasks), "elapsed_s": round(time.perf_counter() - t0, 1)}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
