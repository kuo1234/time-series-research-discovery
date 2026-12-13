#!/usr/bin/env python3
"""Generate paired-base bootstrap tables from s3_innov_replay.py outputs."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "harness"))
import s3_eval as E  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=("dev6", "conf2"))
    ap.add_argument("--best", required=True)
    ap.add_argument("--ablations", default="BASE_LMP,LMP_Z")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    out = Path(args.out)
    df = pd.read_csv(out / f"{args.dataset}_conditions.csv")
    controls = ["BASE_LMP", "BASE_P", "NUM_knn1_m4", "ZFUSE_NUM"]
    controls += [x for x in args.ablations.split(",") if x]
    groups = ("WS", "S", "SCOPE|BUMP16_a0.5", "SCOPE|VAR64_a0.06", "SCOPE|FREQ96_a0.1")
    rows = []
    for group in groups:
        if group not in set(df.group):
            continue
        for control in dict.fromkeys(controls):
            if control == args.best:
                continue
            if not {args.best, control}.issubset(set(df.method)):
                continue
            p = E.paired(df, args.best, control, group=group)
            if not p.empty:
                rows.append(p)
    paired = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    paired.to_csv(out / f"{args.dataset}_paired_{args.best}.csv", index=False)
    if args.best in set(df.method):
        per_base = E.per_base(df, groups)
        per_base = per_base[per_base.method == args.best]
        per_base.to_csv(out / f"{args.dataset}_per_base_{args.best}.csv", index=False)
    print(f"wrote paired bootstrap rows={len(paired)}; seed={E.BOOT_SEED}; n={E.BOOT_N}")


if __name__ == "__main__":
    main()
