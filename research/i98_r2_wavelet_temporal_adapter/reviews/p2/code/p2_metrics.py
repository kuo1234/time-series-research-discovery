"""Evaluate P2 scores with the #94/#97 evaluator (P2_PROTOCOL §6; same LOBO nominal-1% contract as P1 metrics_pilot.py).  Run on kuo (CPU).
usage: python p2_metrics.py <scores_dir> <out_csv_gz>
Differences from metrics_pilot.sources: NUM_knn1_m4 and RK(LMP+NUM) on every set; anchor fusion RK(LMP+A4) / RK(LMP+A5); no ZC5/RAWD."""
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


def sources(sd: Path):
    B = np.load(sd / "baselines.npz")
    src = defaultdict(dict)
    for k in B.files:
        sk, nm = k.rsplit("::", 1)
        src[f"{nm}|-|-"][sk] = B[k]
    for sk in list(src["BASE_LMP|-|-"]):
        lmp = src["BASE_LMP|-|-"][sk]
        src["RK(LMP+NUM)|-|-"][sk] = nc.fuse("RK", lmp, src["NUM_knn1_m4|-|-"][sk])
        for g in ("MORLET", "STFT"):
            src[f"RK(LMP+GO_{g})|-|-"][sk] = nc.fuse("RK", lmp, src[f"GO_{g}|-|-"][sk])
    for f in sorted(sd.glob("*_s?.npz")):
        arm, seed = f.stem.split("_s")
        D = np.load(f)
        for k in D.files:
            sk, ro = k.rsplit("::", 1)
            src[f"{arm}|{ro}|{seed}"][sk] = D[k]
        if arm in ("A4", "A5"):
            for sk in {k.rsplit("::", 1)[0] for k in D.files}:
                src[f"RK(LMP+{arm})|LMP|{seed}"][sk] = nc.fuse("RK", src["BASE_LMP|-|-"][sk], D[sk + "::LMP"])
    return src


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scores", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--vendor", default=str(Path.home() / "i96_r1" / "code_v5" / "vendor_i94"))
    a = ap.parse_args()
    labels = json.loads((a.scores / "labels.json").read_text())
    src = sources(a.scores)
    by = defaultdict(list)
    for sk in labels:
        s, b, _ = sk.split("|", 2)
        by[(s, b)].append(sk)
    jobs = []
    for (s, b), sks in sorted(by.items()):
        arms, thr = {}, {}
        for arm, per in src.items():
            own = {sk: per[sk] for sk in per if sk.startswith(f"{s}|{b}|")}
            if not own:
                continue
            thr[arm] = [sk for sk in per if sk.startswith(f"{s}|") and not sk.startswith(f"{s}|{b}|") and sk.split("|", 2)[2] in NORMAL]
            arms[arm] = {**own, **{sk: per[sk] for sk in thr[arm]}}
        jobs.append((a.vendor, s, b, arms, {sk: labels[sk] for sk in sks}, thr))
    with mp.get_context("spawn").Pool(18) as pool:
        rows = [r for rs in pool.imap_unordered(mpil.task, jobs) for r in rs]
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False, compression="gzip")
    print(df.shape, df.arm.nunique())


if __name__ == "__main__":
    main()
