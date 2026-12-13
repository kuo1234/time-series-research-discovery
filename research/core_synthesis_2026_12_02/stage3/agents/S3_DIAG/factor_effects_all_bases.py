#!/usr/bin/env python3
"""Base-level, all-process-family factorial effects and long-event Shapley."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BOOT_N, BOOT_SEED = 10_000, 202712050003


def ci(x):
    x = np.asarray(x, float)
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, len(x), size=(BOOT_N, len(x)))
    means = x[idx].mean(axis=1)
    return float(np.quantile(means, .025)), float(np.quantile(means, .975))


def parse_factors(x):
    p = x.method.str.split("_", expand=True)
    x = x.copy()
    x["scale"] = p[1]
    x["fuse"] = p[2]
    x["preserve"] = p[3].str[1:]
    x["viewex"] = p[4].str[1:]
    return x


def main_effects(base):
    metrics = (
        "weak_local_ap", "weak_recall_1pct", "strong_coverage_1pct",
        "shift128_inner64_coverage_1pct", "far_point_1pct",
        "fa_ep_per_1k_1pct", "vus_pr",
    )
    x = parse_factors(base[
        base.method.str.startswith("F_")
        & base.group.isin(("S", "WS"))
        & base.metric.isin(metrics)
    ])
    levels = {
        "scale": ("RZ", "TAIL"),
        "fuse": ("MEAN", "MAX", "LMP"),
        "preserve": ("0", "1"),
        "viewex": ("0", "1"),
    }
    rows = []
    for factor, factor_levels in levels.items():
        others = [v for v in levels if v != factor]
        balanced = (
            x.groupby(
                ["dataset", "group", "metric", "base", *others, factor],
                as_index=False, dropna=False,
            ).value.mean()
            .groupby(
                ["dataset", "group", "metric", "base", factor],
                as_index=False, dropna=False,
            ).value.mean()
        )
        for i in range(len(factor_levels)):
            for j in range(i + 1, len(factor_levels)):
                a, b = factor_levels[i], factor_levels[j]
                sub = balanced[balanced[factor].isin((a, b))]
                for keys, g in sub.groupby(["dataset", "group", "metric"], sort=True):
                    piv = g.pivot(index="base", columns=factor, values="value").dropna()
                    if a not in piv or b not in piv:
                        continue
                    d = (piv[a] - piv[b]).to_numpy(float)
                    lo, hi = ci(d)
                    rows.append({
                        **dict(zip(["dataset", "group", "metric"], keys)),
                        "factor": factor, "a_level": a, "b_level": b,
                        "delta_a_minus_b": float(d.mean()),
                        "ci95_lo": lo, "ci95_hi": hi,
                        "n_base": len(d),
                        "n_pos": int((d > 1e-12).sum()),
                        "n_neg": int((d < -1e-12).sum()),
                    })
    return pd.DataFrame(rows)


def shapley(base):
    metrics = ("strong_coverage_1pct", "shift128_inner64_coverage_1pct")
    target = base[
        base.group.isin(("S", "WS"))
        & base.metric.isin(metrics)
    ]
    factors = ("numeric_fusion", "mask_preservation", "view_exclusion")
    records = []
    for keys, sub in target.groupby(["dataset", "group", "metric"], sort=True):
        p = sub.pivot(index="base", columns="method", values="value")
        for base_id, row in p.iterrows():
            def value(S):
                fuse = "MEAN" if "numeric_fusion" in S else "LMP"
                preserve = int("mask_preservation" in S)
                viewex = int("view_exclusion" in S)
                return row.get(f"F_RZ_{fuse}_P{preserve}_V{viewex}", np.nan)
            baseline, final = value(set()), value(set(factors))
            if not np.isfinite(baseline) or not np.isfinite(final):
                continue
            for feature in factors:
                others = [q for q in factors if q != feature]
                phi = 0.0
                for mask in range(1 << len(others)):
                    S = {others[j] for j in range(len(others)) if mask & (1 << j)}
                    k = len(S)
                    w = math.factorial(k) * math.factorial(2-k) / math.factorial(3)
                    phi += w * (value(S | {feature}) - value(S))
                records.append({
                    "dataset": keys[0], "group": keys[1], "metric": keys[2],
                    "base": base_id, "component": feature,
                    "shapley_delta": float(phi),
                    "baseline_robust_z_lmp_only": float(baseline),
                    "final_robust_z_equal_preserve_viewex": float(final),
                    "total_delta": float(final - baseline),
                })
    detail = pd.DataFrame(records)
    summary = []
    for keys, sub in detail.groupby(
        ["dataset", "group", "metric", "component"], sort=True
    ):
        x = sub.shapley_delta.to_numpy(float)
        total = sub.groupby("base").total_delta.first().to_numpy(float)
        lo, hi = ci(x)
        summary.append({
            **dict(zip(["dataset", "group", "metric", "component"], keys)),
            "mean_shapley_delta": float(x.mean()),
            "ci95_lo": lo, "ci95_hi": hi,
            "mean_total_delta": float(total.mean()),
            "share_of_total_delta": (
                float(x.mean() / total.mean()) if abs(total.mean()) > 1e-12 else np.nan
            ),
            "n_base": len(x),
            "n_pos": int((x > 1e-12).sum()),
            "n_neg": int((x < -1e-12).sum()),
        })
    return detail, pd.DataFrame(summary)


def main():
    base = pd.read_csv(HERE / "legal_outer_lobo_per_base.csv")
    main_effects(base).to_csv(HERE / "factorial_main_effects_all_bases.csv", index=False)
    detail, summary = shapley(base)
    detail.to_csv(HERE / "long_factor_shapley_per_base.csv", index=False)
    summary.to_csv(HERE / "long_factor_shapley_all_bases.csv", index=False)
    print(f"main effects={len(main_effects(base))}, Shapley rows={len(detail)}")


if __name__ == "__main__":
    main()
