#!/usr/bin/env python3
"""Recompute the preregistered paired bootstrap with globally unique source groups.

The original as-run table keeps cohort in the group key for primary_all. One
source group occurs in both real-data cohorts, so this companion analysis
collapses that group across cohorts for the combined estimate (71 units rather
than 72 cohort/group pairs). Cohort-specific estimates remain unchanged.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 202712070102
REPS = 10_000
METRICS = ("VUS_PR_sw100", "AUC_PR", "top1_hit_pm100", "TSBAD_VUS_PR_sw100")
COMPARISONS = (
    ("ON_FULL", "ON_K1"),
    ("ON_M1", "ON_K1"),
    ("ON_M23", "ON_K1"),
    ("ON_FULL", "ON_K0"),
    ("OFF_X_k3", "ON_FULL"),
    ("OFF_PCW_k3", "ON_FULL"),
    ("OFF_PCW_x30", "ON_FULL"),
)


def group_means(frame: pd.DataFrame, *, global_groups: bool) -> pd.DataFrame:
    keys = ["group", "method"]
    if not global_groups:
        keys.insert(0, "cohort")
    grouped = (
        frame.groupby(keys, dropna=False)
        .agg(
            drift=("drift", "max"),
            **{metric: (metric, "mean") for metric in METRICS},
        )
        .reset_index()
    )
    return grouped


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    frame = pd.read_csv(args.metrics)
    real = frame[frame.cohort.isin(["multi_event", "single_event_ucr"])].copy()
    # Drift is sequence-level and label-free. If a source group contains both
    # statuses, classify the group as drift for subgroup reporting, while the
    # all-groups comparison still averages every sequence in the source group.
    cohort_groups = group_means(real, global_groups=False)
    global_groups = group_means(real, global_groups=True)
    mean_rows = []
    for cohort in ("multi_event", "single_event_ucr"):
        subset = cohort_groups[cohort_groups.cohort == cohort]
        for method, method_rows in subset.groupby("method"):
            mean_rows.append({
                "cohort": cohort,
                "method": method,
                "n_groups": int(method_rows.group.nunique()),
                **{metric: float(method_rows[metric].mean()) for metric in METRICS},
            })
    for method, method_rows in global_groups.groupby("method"):
        mean_rows.append({
            "cohort": "primary_all",
            "method": method,
            "n_groups": int(method_rows.group.nunique()),
            **{metric: float(method_rows[metric].mean()) for metric in METRICS},
        })
    mean_path = args.output.with_name("group_mean_metrics_corrected.csv")
    pd.DataFrame(mean_rows).to_csv(mean_path, index=False)

    rng = np.random.default_rng(SEED)
    rows: list[dict] = []
    for cohort in ("multi_event", "single_event_ucr", "primary_all"):
        groups = global_groups if cohort == "primary_all" else cohort_groups[
            cohort_groups.cohort == cohort
        ]
        for drift_value in (None, False, True):
            subset = groups if drift_value is None else groups[
                groups.drift.astype(bool) == drift_value
            ]
            stratum = (
                "all" if drift_value is None
                else ("drift" if drift_value else "non_drift")
            )
            index = ["group"]
            if cohort != "primary_all":
                index.insert(0, "cohort")
            for metric in METRICS:
                wide = subset.pivot_table(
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
                    rows.append({
                        "cohort": cohort,
                        "stratum": stratum,
                        "metric": metric,
                        "comparison": f"{left} - {right}",
                        "n_groups": n,
                        "mean_difference": float(diff.mean()),
                        "ci95_low": float(lo),
                        "ci95_high": float(hi),
                        "paired_bootstrap_p_two_sided": min(1.0, p),
                        "bootstrap_reps": REPS,
                        "bootstrap_seed": SEED,
                    })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)
    audit = {
        "real_series": int(real.id.nunique()),
        "groups_by_cohort": {
            str(k): int(v) for k, v in real.groupby("cohort").group.nunique().items()
        },
        "global_source_groups": int(real.group.nunique()),
        "groups_in_multiple_cohorts": {
            str(group): sorted(str(x) for x in sub.cohort.unique())
            for group, sub in real.groupby("group")
            if sub.cohort.nunique() > 1
        },
        "bootstrap_seed": SEED,
        "bootstrap_reps": REPS,
        "output": str(args.output),
        "group_mean_summary": str(mean_path),
    }
    audit_path = args.output.with_name("bootstrap_group_audit.json")
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
