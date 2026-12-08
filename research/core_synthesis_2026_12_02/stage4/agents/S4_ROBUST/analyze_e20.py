#!/usr/bin/env python3
"""Summarize E20's equal-neighbour-count factorial for H_K context (DEV-A only)."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 202712070402
B = 10_000


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    frames = [pd.read_csv(f) for f in args.files]
    d = pd.concat(frames, ignore_index=True).drop_duplicates("series", keep="first")
    rng = np.random.default_rng(SEED)
    contrasts = [
        ("PCW_m3", "PCW_k3", "same 3 neighbors: mean vs 3rd order statistic"),
        ("PCW_o30", "PCW_k3", "order statistic: ceil(30% refs) vs 3 refs"),
        ("PCW_x30", "PCW_o30", "same ceil(30%) neighbors: mean vs order statistic"),
        ("PCW_x30", "PCW_k3", "k3 to x30 total"),
        ("RAW_m3", "RAW_k3", "raw same 3 neighbors: mean vs 3rd order statistic"),
        ("RAW_o30", "RAW_k3", "raw order statistic: ceil(30% refs) vs 3 refs"),
        ("RAW_x30", "RAW_o30", "raw same ceil(30%) neighbors: mean vs order statistic"),
    ]
    out = []
    for a, b, mechanism in contrasts:
        for stratum in ("ALL", "MULTI", "UCR", "NONUCR"):
            sub = d if stratum == "ALL" else d[d.stratum == stratum]
            sub = sub.dropna(subset=[f"{a}|VUS_PR", f"{b}|VUS_PR"])
            gm = sub.groupby("group")[[f"{a}|VUS_PR", f"{b}|VUS_PR"]].mean()
            if len(gm) == 0:
                continue
            delta = (gm[f"{a}|VUS_PR"] - gm[f"{b}|VUS_PR"]).to_numpy()
            idx = rng.integers(0, len(delta), size=(B, len(delta)))
            boot = delta[idx].mean(axis=1)
            out.append({
                "a": a, "b": b, "mechanism": mechanism, "stratum": stratum,
                "n_series": len(sub), "n_groups": len(gm),
                "mean_a": gm[f"{a}|VUS_PR"].mean(),
                "mean_b": gm[f"{b}|VUS_PR"].mean(),
                "delta": delta.mean(),
                "ci_low": np.quantile(boot, .025),
                "ci_high": np.quantile(boot, .975),
                "groups_positive": int((delta > 0).sum()),
                "groups_negative": int((delta < 0).sum()),
            })
    pd.DataFrame(out).to_csv(args.out, index=False)
    print(f"series={d.series.nunique()} groups={d.group.nunique()} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
