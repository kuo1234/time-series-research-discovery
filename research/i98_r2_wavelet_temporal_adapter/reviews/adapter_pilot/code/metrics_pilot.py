"""Evaluate the scored arms with the #94/#97 evaluator (PILOT_PROTOCOL §6).  Run on kuo (CPU, spawn pool).
usage: python metrics_pilot.py <scores_dir> <out_csv_gz> [--baselines-only]
Per (set, base, cond, arm, readout, seed) one row of i94_eval.evaluate numerics.  Thresholds: nominal 1% from the N0/N1 series of the OTHER bases
of the same set (leave-one-base-out), per arm/readout/seed separately; realised FAR and false episodes are in the rows."""
import argparse
import json
import multiprocessing as mp
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

import numeric_controls as nc

FAR = 0.01
NORMAL = ("N0", "N1")


def sources(sd: Path, baselines_only: bool):
    """-> dict arm_key -> {series_key: score}; arm_key = 'arm|readout|seed' """
    B = np.load(sd / "baselines.npz")
    keys = sorted({k.rsplit("::", 1)[0] for k in B.files})
    src = defaultdict(dict)
    for k in B.files:
        sk, nm = k.rsplit("::", 1)
        src[f"{nm}|-|-"][sk] = B[k]
    for sk in keys:
        lmp = src["BASE_LMP|-|-"][sk]
        for g in ("MORLET", "STFT", "RAWD"):
            go = src[f"GO_{g}|-|-"][sk]
            src[f"RK(LMP+GO_{g})|-|-"][sk] = nc.fuse("RK", lmp, go)
            src[f"ZC5(LMP+GO_{g})|-|-"][sk] = nc.fuse("ZC5", lmp, go)
        if sk.startswith("E1") and f"NUM_knn1_m4|-|-" in src and sk in src["NUM_knn1_m4|-|-"]:
            src["RK(LMP+NUM)|-|-"][sk] = nc.fuse("RK", lmp, src["NUM_knn1_m4|-|-"][sk])
            src["ZC5(LMP+NUM)|-|-"][sk] = nc.fuse("ZC5", lmp, src["NUM_knn1_m4|-|-"][sk])
    if baselines_only:
        return src
    for f in sorted(sd.glob("*_s?*.npz")):
        name = f.stem                        # e.g. MOR_s0, MOR_s0_g0, NONE_s1
        parts = name.split("_")
        arm, seed = parts[0], parts[1][1:]
        var = "_".join(parts[2:])
        label = "AD-" + arm + (f"[{var}]" if var else "")
        D = np.load(f)
        for k in D.files:
            sk, ro = k.rsplit("::", 1)
            src[f"{label}|{ro}|{seed}"][sk] = D[k]
        if arm in ("MOR", "NONE") and not var:                      # anchor fusion: BASE_LMP kept, AD_LMP added (rank fusion)
            for sk in {k.rsplit("::", 1)[0] for k in D.files}:
                src[f"RK(LMP+AD-{arm})|LMP|{seed}"][sk] = nc.fuse("RK", src["BASE_LMP|-|-"][sk], D[sk + "::LMP"])
    return src


def labels_of(sk, cases):
    return cases[sk]


def task(args):
    vendor, set_, base, arms, labels, thr_pool = args
    sys.path.insert(0, vendor)
    import i94_eval as ev
    rows = []
    for arm, per in arms.items():
        a, ro, seed = arm.split("|")
        pool = [per[sk] for sk in thr_pool[arm]]
        tau = ev.calibrate_threshold(pool, FAR)["tau"]
        for sk, s in per.items():
            _, b, cond = sk.split("|", 2)
            if b != base:
                continue
            r = ev.evaluate(s, labels[sk], thresholds={FAR: tau}, far=(FAR,))
            r = {k: v for k, v in r.items() if isinstance(v, (int, float))}
            rows.append(dict(set=set_, base=base, cond=cond, arm=a, readout=ro, seed=seed, **r))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scores", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--baselines-only", action="store_true")
    ap.add_argument("--vendor", default=str(Path.home() / "i96_r1" / "code_v5" / "vendor_i94"))
    a = ap.parse_args()
    labels = {k: v for k, v in json.loads((a.scores / "labels.json").read_text()).items()}
    src = sources(a.scores, a.baselines_only)
    by_set_base = defaultdict(list)
    for sk in labels:
        s, b, c = sk.split("|", 2)
        by_set_base[(s, b)].append(sk)
    jobs = []
    for (s, b), sks in sorted(by_set_base.items()):
        arms = {}
        thr_pool = {}
        for arm, per in src.items():
            sub = {sk: per[sk] for sk in per if sk.startswith(f"{s}|{b}|") and sk in per}
            if not sub:
                continue
            arms[arm] = {sk: per[sk] for sk in per if sk.startswith(f"{s}|{b}|")}
            thr_pool[arm] = [sk for sk in per if sk.startswith(f"{s}|") and not sk.startswith(f"{s}|{b}|") and sk.split("|", 2)[2] in NORMAL]
        jobs.append((a.vendor, s, b, arms, {sk: labels[sk] for sk in sks}, thr_pool))
    # thresholds need the pooled normals from other bases: pass them via arms of those bases -> simplest: pass full per-arm dict subset for normals
    full = {}
    for j, (v, s, b, arms, lab, thr_pool) in enumerate(jobs):
        for arm in arms:
            pool = {sk: src[arm][sk] for sk in thr_pool[arm]}
            arms[arm].update(pool)
        jobs[j] = (v, s, b, arms, lab, thr_pool)
    # labels are only needed for the held-out base's own series
    with mp.get_context("spawn").Pool(18) as pool:
        rows = [r for rs in pool.imap_unordered(task, jobs) for r in rs]
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False, compression="gzip")
    print(df.shape, df.arm.nunique())


if __name__ == "__main__":
    main()
