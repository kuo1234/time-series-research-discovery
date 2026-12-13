#!/usr/bin/env python3
"""Summarize supplementary legal-threshold outputs by cohort and source group."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def summarize(detail: pd.DataFrame, *, cohort: str) -> list[dict]:
    subset = detail if cohort == "primary_all" else detail[detail.cohort == cohort]
    if subset.empty:
        return []
    group = (
        subset.groupby(["group", "method"], dropna=False)
        .agg(
            event_recall=("event_recall", "mean"),
            point_far=("point_far", "mean"),
            false_positive_episodes=("false_positive_episodes", "mean"),
        )
        .reset_index()
    )
    rows = []
    for method, series in subset.groupby("method"):
        grouped = group[group.method == method]
        events = int(series.n_test_events.sum())
        hits = int(series.event_hits.sum())
        normal_points = int(series.n_normal_test_points.sum())
        fp_points = int(series.false_positive_points.sum())
        rows.append({
            "cohort": cohort,
            "method": method,
            "n_series": int(series.id.nunique()),
            "n_groups": int(grouped.group.nunique()),
            "n_test_events": events,
            "event_hits": hits,
            "event_recall_group_macro": float(grouped.event_recall.mean()),
            "event_recall_pooled": hits / events if events else float("nan"),
            "normal_test_points": normal_points,
            "false_positive_points": fp_points,
            "point_far_group_macro": float(grouped.point_far.mean()),
            "point_far_pooled": fp_points / normal_points if normal_points else float("nan"),
            "false_positive_episodes_group_macro": float(
                grouped.false_positive_episodes.mean()
            ),
            "false_positive_episodes_per_series": float(
                series.false_positive_episodes.mean()
            ),
            "calibration_points_total": int(series.n_calibration_points.sum()),
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-series", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    detail = pd.read_csv(args.per_series)
    rows = []
    for cohort in ("multi_event", "single_event_ucr", "primary_all"):
        rows.extend(summarize(detail, cohort=cohort))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)
    print(f"wrote {len(rows)} cohort×method summaries to {args.output}")


if __name__ == "__main__":
    main()
