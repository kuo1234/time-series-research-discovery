#!/usr/bin/env python3
"""Compare independently recomputed robust-run anchors with saved E20 scores."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--robust", required=True, type=Path)
    p.add_argument("--e20", required=True, nargs="+", type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    r = pd.read_csv(args.robust)
    e = pd.concat([pd.read_csv(f) for f in args.e20], ignore_index=True)
    e = e.drop_duplicates("series", keep="first")
    pairs = [
        ("raw", "RAW", "k3", "VUS_PR"),
        ("raw", "RAW", "x30", "VUS_PR"),
        ("PCW", "PCW", "k3", "VUS_PR"),
        ("PCW", "PCW", "x30", "VUS_PR"),
        ("raw", "RAW", "k3", "AUC_PR"),
        ("raw", "RAW", "x30", "AUC_PR"),
        ("PCW", "PCW", "k3", "AUC_PR"),
        ("PCW", "PCW", "x30", "AUC_PR"),
    ]
    rows = []
    for method, e_method, stat, metric in pairs:
        a = f"{method}|{stat}|{metric}"
        b = f"{e_method}_{stat}|{metric}"
        sub = r[["series", a]].merge(e[["series", b]], on="series", how="inner").dropna()
        diff = (sub[a] - sub[b]).abs()
        rows.append({
            "robust_method": method,
            "e20_method": e_method,
            "stat": stat,
            "metric": metric,
            "n_series": len(sub),
            "mean_abs_diff": diff.mean() if len(diff) else None,
            "max_abs_diff": diff.max() if len(diff) else None,
            "n_diff_gt_1e-4": int((diff > 1e-4).sum()),
        })
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
