"""Evaluate per-base score NPZs (keys '<ARM>|<cond>') with the vendored i94 evaluator.

Thresholds: for base b and arm a, tau@far from the N0/N1 scores of arm a on all OTHER bases (pooled_other_bases_normal,
#95 phase-2 contract).  Output: one row per (base, arm, condition) in a gzip CSV."""
from __future__ import annotations

import json
import multiprocessing as mp
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd

import i96_core  # noqa: F401  (puts vendor_i94 on sys.path)
import i94_eval as ev

FARS = (0.01, 0.02)


def _load(d, name):
    z = np.load(d / "scores" / f"{name}.npz")
    return {k: z[k] for k in z.files}, json.loads((d / "meta" / f"{name}.json").read_text())


def _job(args):
    d, name, thr, arms = args
    S, M = _load(d, name)
    rows = []
    for key, s in S.items():
        arm, cond = key.split("|", 1)
        if arms and arm not in arms:
            continue
        lab, meta = M[cond]["labels"], M[cond]["meta"]
        extra = ()
        parts = cond.split("|")
        r = ev.evaluate(s, lab, thresholds=thr.get(arm), mask_spans=extra, far=FARS)
        r.update({"base": name, "gen": meta["gen"], "ph": meta["ph"], "arm": arm, "cond": cond, "kind_c": parts[0],
                  "weak": meta.get("weak"), "strong": meta.get("strong"), "pos": meta.get("pos")})
        rows.append(r)
    return rows


def main():
    ap = ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("dirs", nargs="+", type=Path)
    ap.add_argument("--arms", nargs="*")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    jobs_by_dir = []
    for d in a.dirs:
        names = sorted(p.stem for p in (d / "scores").glob("*.npz") if not p.stem.endswith(".pending"))
        normals = {}
        for n in names:
            z = np.load(d / "scores" / f"{n}.npz")
            for k in z.files:
                arm, cond = k.split("|", 1)
                if cond in ("N0", "N1"):
                    normals.setdefault(arm, {}).setdefault(n, []).append(z[k])
        for n in names:
            thr = {}
            for arm, per in normals.items():
                cal = [v for b, vs in per.items() if b != n for v in vs]
                if cal:
                    thr[arm] = {f: ev.calibrate_threshold(cal, f)["tau"] for f in FARS}
            jobs_by_dir.append((d, n, thr, set(a.arms or [])))
    with mp.get_context("spawn").Pool(a.workers) as pool:
        rows = [r for rs in pool.imap_unordered(_job, jobs_by_dir) for r in rs]
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False, compression="gzip")
    print(a.out, df.shape)


if __name__ == "__main__":
    main()
