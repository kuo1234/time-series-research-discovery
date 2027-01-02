"""Read-only on kuo: consume S12-PERIOD CSV on stdin, emit test events and alerts."""
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

CORE = Path.home() / "core2612"
STORE = CORE / "S7/out/S7_A3_G1_PILOT025_20261210/scores"


def pool(scores):
    windows = np.lib.stride_tricks.sliding_window_view(scores, 240)[::60]
    yield "mean", windows.mean(axis=1)
    ordered = np.sort(windows, axis=1)
    yield "max", ordered[:, -1]
    for k in (8, 16, 48):
        yield f"top{k}", ordered[:, -k:].mean(axis=1)
    for q in (90, 99):
        yield f"q{q}", np.quantile(windows, q / 100, axis=1)


def alerts(values):
    # S7_P1.fixed_candidate_budget_recall: greedy NMS on the test-relative grid.
    starts = np.arange(len(values)) * 60
    budget = max(1, math.ceil(.01 * len(starts)))
    chosen = []
    for i in np.lexsort((starts, -values)):
        start = int(starts[i])
        if any(abs(start - old) < 120 for old in chosen):
            continue
        chosen.append(start)
        if len(chosen) == budget:
            return chosen
    raise ValueError("budget not filled")


for row in csv.DictReader(sys.stdin):
    sid, cut = row["id"], int(row["train_end"])
    key = hashlib.sha256(sid.encode()).hexdigest()[:24]
    with np.load(CORE / f"S4_BENCH/data/series/{key}.npz") as data:
        assert data["id"].item() == sid
        y = data["label"].reshape(-1)[cut:].astype(bool)
    scores = np.load(STORE / key / "B0.npy", mmap_mode="r")[cut:].astype(float)
    assert scores.shape == y.shape == (int(row["test_points"]),) and np.isfinite(scores).all()
    events = np.flatnonzero(np.diff(np.r_[False, y, False])).reshape(-1, 2)
    print(json.dumps([sid, events.tolist(), {m: alerts(v) for m, v in pool(scores)}]))
