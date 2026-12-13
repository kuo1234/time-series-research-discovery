#!/usr/bin/env python3
"""Post-hoc group-bootstrap sensitivity restricted to wholly normal train groups."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from recompute_group_bootstrap import (
    COMPARISONS, METRICS, REPS, SEED, group_means,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--prefix-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    frame = pd.read_csv(args.metrics)
    audit = pd.read_csv(args.prefix_audit)
    real = frame[frame.cohort.isin(["multi_event", "single_event_ucr"])].copy()
    # Conservative source-group rule: exclude every series in a group if any
    # sampled member of that source group has anomaly labels in its train prefix.
    clean_groups = set(
        audit.groupby("group").train_prefix_normal.all()
        .loc[lambda x: x].index.astype(str)
    )
    clean = real[real.group.astype(str).isin(clean_groups)]
    cohort_groups = group_means(clean, global_groups=False)
    global_groups = group_means(clean, global_groups=True)

    rows = []
    for cohort, groups in (
        ("multi_event", cohort_groups[cohort_groups.cohort == "multi_event"]),
        ("single_event_ucr", cohort_groups[cohort_groups.cohort == "single_event_ucr"]),
        ("primary_all", global_groups),
    ):
        for method, sub in groups.groupby("method"):
            rows.append({
                "cohort": cohort, "method": method,
                "n_groups": int(sub.group.nunique()),
                **{metric: float(sub[metric].mean()) for metric in METRICS},
            })
    pd.DataFrame(rows).to_csv(
        args.output.with_name("clean_prefix_group_means.csv"), index=False
    )

    rng = np.random.default_rng(SEED)
    boot_rows = []
    for cohort, groups in (
        ("multi_event", cohort_groups[cohort_groups.cohort == "multi_event"]),
        ("single_event_ucr", cohort_groups[cohort_groups.cohort == "single_event_ucr"]),
        ("primary_all", global_groups),
    ):
        for drift_value in (None, False, True):
            sub = groups if drift_value is None else groups[
                groups.drift.astype(bool) == drift_value
            ]
            scope = "all" if drift_value is None else (
                "drift" if drift_value else "non_drift"
            )
            index = ["group"] if cohort == "primary_all" else ["cohort", "group"]
            for metric in METRICS:
                wide = sub.pivot_table(
                    index=index, columns="method", values=metric, aggfunc="mean"
                )
                for left, right in COMPARISONS:
                    if left not in wide or right not in wide:
                        continue
                    pair = wide[[left, right]].dropna()
                    if pair.empty:
                        continue
                    diff = (pair[left] - pair[right]).to_numpy(dtype=float)
                    n = len(diff)
                    sampled = rng.integers(0, n, size=(REPS, n))
                    means = diff[sampled].mean(axis=1)
                    lo, hi = np.quantile(means, [0.025, 0.975])
                    p = 2.0 * min(float(np.mean(means <= 0)), float(np.mean(means >= 0)))
                    boot_rows.append({
                        "cohort": cohort, "stratum": scope, "metric": metric,
                        "comparison": f"{left} - {right}", "n_groups": n,
                        "mean_difference": float(diff.mean()),
                        "ci95_low": float(lo), "ci95_high": float(hi),
                        "paired_bootstrap_p_two_sided": min(1.0, p),
                        "bootstrap_reps": REPS, "bootstrap_seed": SEED,
                    })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(boot_rows).to_csv(args.output, index=False)
    print({
        "real_series_in_clean_groups": int(clean.id.nunique()),
        "clean_source_groups": int(clean.group.nunique()),
        "output": str(args.output),
    })


if __name__ == "__main__":
    main()
