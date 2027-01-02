"""Rebuild z on the scoring host (BLAS detrending is platform-dependent)."""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np


def sha(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def upstream(src):
    path = src/"preprocessing/preprocess.py"
    if hashlib.sha256(path.read_bytes()).hexdigest() != "ea28f2da6a2722de4b4f5841ad959c719177f1b6dba5f9dc5aa80cc66085c6b3":
        raise ValueError("unexpected preprocessing source")
    cwd = Path.cwd()
    sys.path.insert(0, str(src))
    try:
        from preprocessing.preprocess import preprocess_time_series
    finally:
        os.chdir(cwd)
        sys.path.pop(0)
    return preprocess_time_series


if __name__ == "__main__":
    bench = Path.home()/"core2612/S4_BENCH"
    preprocess = upstream(bench/"code/upstream/src")
    out = {}
    for row in csv.DictReader(sys.stdin):
        sid = row["id"]
        key = hashlib.sha256(sid.encode()).hexdigest()[:24]
        with np.load(bench/f"data/series/{key}.npz") as raw:
            if str(raw["id"].item()) != sid:
                raise ValueError(sid)
            x = raw["x"].reshape(-1).astype(float)
        z = np.asarray(preprocess(x), dtype=np.float64)
        out[sid] = dict(x=sha(x), z=sha(z), T=len(x), cut=int(row["train_end"]))
    print(json.dumps(out, sort_keys=True, indent=2))
