#!/usr/bin/env python3
"""Write the two secondary followup2 candidates' complete 22-item audit."""
from __future__ import annotations

from pathlib import Path

import pandas as pd


HERE = Path(__file__).resolve().parent
PART_B = HERE / "part_b"
OUT = PART_B / "secondary_decisions_erratum2.csv"
DATASET = "REPLICATION24"
CONTROL = "ZFUSE_NUM"
CANDIDATES = (
    "SCALE_SAFE_ONLY",
    "SCALE_SAFE_PRESERVE_DET_TRIM_NUM",
)


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"refusing to overwrite {OUT}")
    paired = pd.read_csv(PART_B / "paired_deltas.csv")
    summary = pd.read_csv(PART_B / "metric_summary.csv")

    def pair(candidate: str, group: str, metric: str):
        rows = paired[
            (paired.dataset == DATASET)
            & (paired.group == group)
            & (paired.method == candidate)
            & (paired.control == CONTROL)
            & (paired.metric == metric)
        ]
        if len(rows) != 1:
            raise ValueError((candidate, group, metric, len(rows)))
        return rows.iloc[0]

    def absolute(candidate: str, group: str, metric: str):
        rows = summary[
            (summary.dataset == DATASET)
            & (summary.group == group)
            & (summary.method == candidate)
            & (summary.metric == metric)
        ]
        if len(rows) != 1:
            raise ValueError((candidate, group, metric, len(rows)))
        return rows.iloc[0]

    result: list[dict] = []

    def add(candidate: str, criterion: str, passed: bool, observed, required):
        result.append({
            "candidate": candidate,
            "criterion": criterion,
            "passed": bool(passed),
            "observed": str(observed),
            "required": required,
        })

    for candidate in CANDIDATES:
        for metric, minimum in (
            ("shift128_inner64_coverage_1pct", 0.10),
            ("strong_coverage_1pct", 0.03),
        ):
            row = pair(candidate, "WS", metric)
            add(
                candidate, f"WS {metric}",
                row.mean_diff >= minimum and row.ci95_lo > 0,
                (row.mean_diff, row.ci95_lo, row.ci95_hi, row.n_pos, row.n_neg),
                f"mean >= {minimum}; 95% CI lower > 0",
            )
        for metric in ("weak_local_ap", "vus_pr"):
            row = pair(candidate, "WS", metric)
            add(
                candidate, f"WS {metric}", row.ci95_lo >= -0.02,
                (row.mean_diff, row.ci95_lo, row.ci95_hi, row.n_pos, row.n_neg),
                "95% CI lower >= -0.02",
            )
        for metric, upper in (
            ("far_point_1pct", 0.01),
            ("fa_ep_per_1k_1pct", 0.25),
        ):
            row = pair(candidate, "WS", metric)
            add(
                candidate, f"WS {metric}", row.ci95_hi <= upper,
                (row.mean_diff, row.ci95_lo, row.ci95_hi, row.n_pos, row.n_neg),
                f"95% CI upper <= {upper}",
            )
        for metric in ("strong_coverage_1pct", "shift128_inner64_coverage_1pct"):
            row = pair(candidate, "S", metric)
            add(
                candidate, f"S {metric}", row.ci95_lo >= -0.05,
                (row.mean_diff, row.ci95_lo, row.ci95_hi, row.n_pos, row.n_neg),
                "95% CI lower >= -0.05",
            )
        for group in ("N0", "N1"):
            for metric, lower, upper in (
                ("far_point_1pct", -0.005, 0.005),
                ("fa_ep_per_1k_1pct", -0.25, 0.25),
            ):
                row = pair(candidate, group, metric)
                add(
                    candidate, f"{group} {metric}",
                    row.ci95_lo >= lower and row.ci95_hi <= upper,
                    (row.mean_diff, row.ci95_lo, row.ci95_hi, row.n_pos, row.n_neg),
                    f"full 95% CI in [{lower}, {upper}]",
                )
            row = absolute(candidate, group, "far_point_1pct")
            add(
                candidate, f"{group} candidate mean FAR", row["mean"] <= 0.02,
                row["mean"], "candidate mean <= 0.02",
            )
        for group in ("BEN_LVL", "BEN_AMP"):
            for metric, upper in (
                ("far_point_1pct", 0.01),
                ("fa_ep_per_1k_1pct", 0.50),
            ):
                row = pair(candidate, group, metric)
                add(
                    candidate, f"{group} {metric}", row.ci95_hi <= upper,
                    (row.mean_diff, row.ci95_lo, row.ci95_hi, row.n_pos, row.n_neg),
                    f"95% CI upper <= {upper}",
                )
            row = absolute(candidate, group, "far_point_1pct")
            add(
                candidate, f"{group} candidate mean FAR", row["mean"] <= 0.05,
                row["mean"], "candidate mean <= 0.05",
            )
            row = absolute(candidate, group, "fa_ep_per_1k_1pct")
            add(
                candidate, f"{group} candidate episodes",
                row["mean"] <= 3.5, row["mean"],
                "candidate mean <= 3.5 episodes/1k",
            )

    decisions = pd.DataFrame(result)
    if len(decisions) != 44:
        raise AssertionError(f"expected 44 rows, got {len(decisions)}")
    for candidate, group in decisions.groupby("candidate"):
        if len(group) != 22:
            raise AssertionError((candidate, len(group)))
    decisions.to_csv(OUT, index=False)
    print(
        decisions.groupby("candidate").passed.agg(["sum", "count"]).to_string()
    )
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
