"""Evaluate P3 score dirs with the #94/#97 evaluator (same LOBO nominal-1% contract as P1/P2: thresholds from N0/N1 of the OTHER bases of
the same set, per arm/readout/seed).  Run on kuo (CPU).
usage: python p3_metrics.py <dir_with_scores_and_labels> <out_csv_gz> [--fuse ARM,...]
Sources: scores/baselines.npz (BASE_LMP, NUM_knn1_m4, GO_STFT, SPEC_CENT; RK fusions with BASE_LMP added here) and every
scores/<arm>_s<seed>.npz (all readouts).  --fuse adds RK(BASE_LMP + <arm> LMP) anchor fusions."""
import argparse
import json
import multiprocessing as mp
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

import metrics_pilot as mpil
import numeric_controls as nc

NORMAL = ("N0", "N1")


def sources(sd: Path, fuse_arms):
    B = np.load(sd / "baselines.npz")
    src = defaultdict(dict)
    for k in B.files:
        sk, nm = k.rsplit("::", 1)
        src[f"{nm}|-|-"][sk] = B[k]
    for sk in list(src["BASE_LMP|-|-"]):
        lmp = src["BASE_LMP|-|-"][sk]
        for c in ("NUM_knn1_m4", "GO_STFT", "SPEC_CENT"):
            if sk in src[f"{c}|-|-"]:
                src[f"RK(LMP+{c})|-|-"][sk] = nc.fuse("RK", lmp, src[f"{c}|-|-"][sk])
    for f in sorted(sd.glob("*_s?.npz")):
        arm, seed = f.stem.rsplit("_s", 1)
        D = np.load(f)
        for k in D.files:
            sk, ro = k.rsplit("::", 1)
            src[f"{arm}|{ro}|{seed}"][sk] = D[k]
        if arm in fuse_arms:
            for sk in {k.rsplit("::", 1)[0] for k in D.files}:
                src[f"RK(LMP+{arm})|LMP|{seed}"][sk] = nc.fuse("RK", src["BASE_LMP|-|-"][sk], D[sk + "::LMP"])
    return src


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("d", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--fuse", default="")
    ap.add_argument("--vendor", default=str(Path.home() / "i96_r1" / "code_v5" / "vendor_i94"))
    a = ap.parse_args()
    labels = json.loads((a.d / "labels.json").read_text())
    src = sources(a.d / "scores", [x for x in a.fuse.split(",") if x])
    by = defaultdict(list)
    for sk in labels:
        s, b, _ = sk.split("|", 2)
        by[(s, b)].append(sk)
    normals = defaultdict(list)
    for sk in labels:
        s, b, c = sk.split("|", 2)
        if c in NORMAL:
            normals[s].append(sk)
    jobs = []
    for (s, b), sks in sorted(by.items()):
        arms, thr = {}, {}
        for arm, per in src.items():
            own = {sk: per[sk] for sk in sks if sk in per}
            if not own:
                continue
            thr[arm] = [sk for sk in normals[s] if not sk.startswith(f"{s}|{b}|") and sk in per]
            arms[arm] = {**own, **{sk: per[sk] for sk in thr[arm]}}
        jobs.append((a.vendor, s, b, arms, {sk: labels[sk] for sk in sks}, thr))
    with mp.get_context("spawn").Pool(18) as pool:
        rows = [r for rs in pool.imap_unordered(mpil.task, jobs) for r in rs]
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False, compression="gzip")
    print(df.shape, df.arm.nunique())


if __name__ == "__main__":
    main()
