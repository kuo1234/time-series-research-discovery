#!/usr/bin/env python3
"""Group-paired bootstrap summaries for S4_ROBUST result CSV."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 202712070401
B = 10_000


def boot_pair(
    d: pd.DataFrame, a: str, b: str, stratum: str, metric: str, rng: np.random.Generator
) -> dict:
    sub = d[d.stratum == stratum].copy()
    sub = sub.dropna(subset=[f"{a}|{metric}", f"{b}|{metric}"])
    # Each group contributes its within-group sequence mean; groups have equal weight.
    gm = sub.groupby("group")[[f"{a}|{metric}", f"{b}|{metric}"]].mean()
    if gm.empty:
        return {
            "a": a, "b": b, "stratum": stratum, "metric": metric,
            "n_series": len(sub), "n_groups": 0, "mean_a": np.nan, "mean_b": np.nan,
            "delta": np.nan, "ci_low": np.nan, "ci_high": np.nan,
            "groups_positive": 0, "groups_negative": 0,
        }
    av = gm[f"{a}|{metric}"].to_numpy()
    bv = gm[f"{b}|{metric}"].to_numpy()
    delta = av - bv
    ids = rng.integers(0, len(gm), size=(B, len(gm)))
    samples = delta[ids].mean(axis=1)
    return {
        "a": a,
        "b": b,
        "stratum": stratum,
        "metric": metric,
        "n_series": len(sub),
        "n_groups": len(gm),
        "mean_a": float(av.mean()),
        "mean_b": float(bv.mean()),
        "delta": float(delta.mean()),
        "ci_low": float(np.quantile(samples, 0.025)),
        "ci_high": float(np.quantile(samples, 0.975)),
        "groups_positive": int((delta > 0).sum()),
        "groups_negative": int((delta < 0).sum()),
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("csv", type=Path)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()
    d = pd.read_csv(args.csv)
    rng = np.random.default_rng(SEED)
    methods = [
        ("T-PCW_q10", "PCW"),
        ("T-PCW_q5", "PCW"),
        ("T-PCW_q20", "PCW"),
        ("IR2-PCW_q5", "PCW"),
        ("IR2-PCW_q10", "PCW"),
        ("IR2-PCW_q20", "PCW"),
        ("SP-REF_q5", "PCW"),
        ("SP-REF_q10", "PCW"),
        ("SP-REF_q20", "PCW"),
        ("T-PCW+SP-REF_q10", "PCW"),
        ("T-PCW+SP-REF_q10", "T-PCW_q10"),
        ("T-PCW+SP-REF_q10", "SP-REF_q10"),
        ("PCW", "raw"),
    ]
    comparisons = []
    strata = ("ALL", "MULTI", "UCR", "NONUCR")
    for a, b in methods:
        for metric in ("k3|VUS_PR", "x30|VUS_PR", "k3|AUC_PR", "x30|AUC_PR"):
            for s in strata:
                if s == "ALL":
                    sub = d.copy()
                    # aggregate across all groups with equal group weighting
                    gm = sub.groupby("group")[[f"{a}|{metric}", f"{b}|{metric}"]].mean()
                    if len(gm):
                        delta = (gm[f"{a}|{metric}"] - gm[f"{b}|{metric}"]).to_numpy()
                        ids = rng.integers(0, len(gm), size=(B, len(gm)))
                        draws = delta[ids].mean(1)
                        comparisons.append({
                            "a": a, "b": b, "stratum": s, "metric": metric,
                            "n_series": len(sub), "n_groups": len(gm),
                            "mean_a": float(gm[f"{a}|{metric}"].mean()),
                            "mean_b": float(gm[f"{b}|{metric}"].mean()),
                            "delta": float(delta.mean()),
                            "ci_low": float(np.quantile(draws, .025)),
                            "ci_high": float(np.quantile(draws, .975)),
                            "groups_positive": int((delta > 0).sum()),
                            "groups_negative": int((delta < 0).sum()),
                        })
                else:
                    comparisons.append(boot_pair(d, a, b, s, metric, rng))
    out = pd.DataFrame(comparisons)
    target = args.out or args.csv.with_name(args.csv.stem + "_contrasts.csv")
    out.to_csv(target, index=False)
    print(target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
