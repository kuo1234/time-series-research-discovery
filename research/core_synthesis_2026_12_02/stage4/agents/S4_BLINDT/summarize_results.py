#!/usr/bin/env python3
"""Group-level summaries and per-sequence export for the DEV-A pilot."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 20261206
N_BOOT = 2_000


def bootstrap_mean(values: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    values = np.asarray(values, dtype=np.float64)
    if len(values) == 0:
        return np.nan, np.nan
    draws = rng.integers(0, len(values), size=(N_BOOT, len(values)))
    means = values[draws].mean(axis=1)
    return tuple(np.quantile(means, [0.025, 0.975]).tolist())


def summarize(frame: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    rows = []
    for keys, block in frame.groupby(group_cols, dropna=False, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        groups = block.groupby("group_id", dropna=False)["value"].mean().dropna()
        values = groups.to_numpy(dtype=np.float64)
        low, high = bootstrap_mean(values, rng)
        row = dict(zip(group_cols, keys))
        row.update({
            "n_groups": len(values),
            "mean": float(np.mean(values)) if len(values) else np.nan,
            "median": float(np.median(values)) if len(values) else np.nan,
            "std": float(np.std(values, ddof=1)) if len(values) > 1 else np.nan,
            "bootstrap_95_low": low,
            "bootstrap_95_high": high,
        })
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", type=Path, required=True)
    ap.add_argument("--selection", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    selection = pd.read_csv(args.selection)
    if not selection["split"].eq("DEV-A").all() or not selection["group_id"].is_unique:
        raise RuntimeError("expected one DEV-A record per independent group")
    metrics = pd.read_csv(args.metrics)
    lookup = selection[[
        "id", "dataset", "source_file", "group_id", "group_family", "T", "train_end",
    ]]
    metrics = metrics.merge(lookup, on="id", how="inner", validate="many_to_one",
                            suffixes=("", "_selected"))
    if len(metrics) == 0:
        raise RuntimeError("no metrics joined to selected DEV-A groups")

    metric_map = {
        ("VUS-PR", "whole_series"): "VUS_PR_official",
        ("AUC-PR", "whole_series"): "AUC_PR_official",
        ("VUS-PR", "test_only"): "VUS_PR_test_only",
        ("AUC-PR", "test_only"): "AUC_PR_test_only",
        ("top1_event_hit_pm100", "whole_series"): "UCR_top1_hit_pm100",
        ("op_event_recall_tol8", "test_operating_point"): "op_event_recall_tol8",
        ("op_point_far", "test_operating_point"): "op_point_far",
        ("op_false_episodes_per_1000", "test_operating_point"): "op_false_episodes_per_1000",
        ("op_tau_train995", "test_operating_point"): "op_tau_train995",
        ("op_train_windows", "test_operating_point"): "op_train_windows",
    }
    selected_metrics = metrics[
        metrics.apply(lambda r: (r["metric"], r["scope"]) in metric_map, axis=1)
    ].copy()
    selected_metrics["metric_name"] = [
        metric_map[(metric, scope)]
        for metric, scope in zip(selected_metrics["metric"], selected_metrics["scope"])
    ]
    wide = selected_metrics.pivot_table(
        index=[
            "id", "group_id", "group_family", "dataset", "source_file", "T", "train_end",
            "method",
        ],
        columns="metric_name",
        values="value",
        aggfunc="first",
    ).reset_index()
    wide.columns.name = None
    args.out_dir.mkdir(parents=True, exist_ok=True)
    wide.to_csv(args.out_dir / "per_sequence_scores.csv", index=False)

    long = selected_metrics.assign(metric=selected_metrics["metric_name"])[
        ["id", "group_id", "group_family", "dataset", "method", "metric", "value"]
    ].dropna(subset=["value"])
    summary = summarize(long, ["dataset", "method", "metric"])
    summary.to_csv(args.out_dir / "group_summary.csv", index=False)
    by_family = summarize(long, ["dataset", "group_family", "method", "metric"])
    by_family.to_csv(args.out_dir / "group_family_summary.csv", index=False)

    counts = (
        long.groupby(["dataset", "method", "metric"])["group_id"]
        .nunique().rename("n_groups").reset_index()
    )
    counts.to_csv(args.out_dir / "group_coverage.csv", index=False)
    print(
        f"per_sequence_rows={len(wide)} groups={selection.group_id.nunique()} "
        f"summary_rows={len(summary)}"
    )


if __name__ == "__main__":
    main()
