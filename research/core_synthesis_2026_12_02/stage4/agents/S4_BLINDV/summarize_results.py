#!/usr/bin/env python3
"""Attach group IDs and produce group-level paired summaries for the pilot."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 202712060001


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", type=Path, required=True)
    ap.add_argument("--selection", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    metric_rows = pd.read_csv(args.metrics)
    selection = pd.read_csv(args.selection)
    meta_cols = ["id", "dataset", "family", "group_id", "group_family",
                 "T", "train_end", "event_count", "event_len_median", "event_len_max"]
    id_meta = selection[meta_cols].rename(columns={"family": "source_family"})
    if selection.id.duplicated().any() or selection.group_id.duplicated().any():
        raise ValueError("frozen selection must contain one sequence per unique group")
    unknown_ids = set(metric_rows.id.astype(str)) - set(selection.id.astype(str))
    if unknown_ids:
        raise ValueError(f"metrics contain IDs outside the frozen selection: {sorted(unknown_ids)[:3]}")
    metric_rows = metric_rows.drop(columns=["family", "T", "train_end"], errors="ignore")
    joined = metric_rows.merge(id_meta, on=["id", "dataset"], how="inner",
                               validate="many_to_one")
    if joined.group_id.isna().any():
        raise ValueError("missing group_id after joining the frozen selection")

    # One selected sequence per group by construction; retain a long table so
    # the evaluation scope and each metric remain explicit.
    long_path = args.out_dir / "per_series_group_metrics.csv.gz"
    joined.to_csv(long_path, index=False, compression="gzip")

    wanted = [
        ("whole_series", "VUS-PR", "VUS_PR"),
        ("whole_series", "AUC-PR", "AUC_PR"),
        ("test_only", "VUS-PR", "test_VUS_PR"),
        ("test_only", "AUC-PR", "test_AUC_PR"),
        ("whole_series", "top1_event_hit_pm100", "UCR_top1_hit_pm100"),
        ("test_operating_point", "op_event_recall_tol8", "op_event_recall"),
        ("test_operating_point", "op_point_far", "op_point_FAR"),
        ("test_operating_point", "op_false_episodes_per_1000", "op_false_episodes_per_1000"),
    ]
    wide = id_meta.set_index("id")
    for scope, metric, label in wanted:
        subset = joined.loc[(joined.scope == scope) & (joined.metric == metric),
                            ["id", "method", "value"]]
        if subset.empty:
            continue
        pivot = subset.pivot(index="id", columns="method", values="value")
        pivot.columns = [f"{label}__{method}" for method in pivot.columns]
        wide = wide.join(pivot, how="left", validate="one_to_one")
    wide = wide.reset_index()
    wide_path = args.out_dir / "per_sequence_results.csv"
    wide.to_csv(wide_path, index=False)

    # The chosen pilot is group-disjoint, so a mean over these rows is an
    # unweighted group mean (not a point- or duplicate-sequence-weighted mean).
    valid = joined.loc[joined.scope.isin(["whole_series", "test_only",
                                          "test_operating_point"])]
    group_summary = (
        valid.groupby(["dataset", "group_family", "method", "scope", "metric"],
                      dropna=False)["value"]
        .agg(group_count="count", mean="mean", median="median", std="std")
        .reset_index()
    )
    group_path = args.out_dir / "summary_by_group_family.csv"
    group_summary.to_csv(group_path, index=False)
    dataset_summary = (
        valid.groupby(["dataset", "method", "scope", "metric"], dropna=False)["value"]
        .agg(group_count="count", mean="mean", median="median", std="std")
        .reset_index()
    )
    dataset_path = args.out_dir / "group_summary_by_dataset.csv"
    dataset_summary.to_csv(dataset_path, index=False)

    rng = np.random.default_rng(SEED)
    official = joined.loc[(joined.scope == "whole_series") & (joined.metric == "VUS-PR")]
    vus = official.pivot(index="group_id", columns="method", values="value")
    bootstrap_rows = []
    anchors = [name for name in ("OEWK_LMP", "OEWK_PONLY", "discord_multiscale")
               if name in vus.columns]
    candidates = [
        "CTX3x3_PONLY", "RGB_LSC_PONLY", "RP_rowcol_PONLY",
        "M0_FIXED", "M0_ORIG",
    ]
    for anchor in anchors:
        for candidate in candidates:
            if candidate not in vus.columns:
                continue
            pair = vus[[candidate, anchor]].dropna()
            if pair.empty:
                continue
            delta = (pair[candidate] - pair[anchor]).to_numpy(dtype=float)
            boot = rng.choice(delta, size=(10_000, len(delta)), replace=True).mean(axis=1)
            bootstrap_rows.append({
                "metric": "VUS-PR", "scope": "whole_series",
                "candidate": candidate, "anchor": anchor, "n_groups": len(delta),
                "mean_delta": float(delta.mean()), "median_delta": float(np.median(delta)),
                "ci95_low": float(np.quantile(boot, 0.025)),
                "ci95_high": float(np.quantile(boot, 0.975)),
                "n_groups_candidate_better": int(np.sum(delta > 0)),
                "n_groups_tie": int(np.sum(delta == 0)),
            })
    # UCR top-1 is computed only over single-event UCR series and resampled by
    # group.  Report candidate means as well as paired changes vs ViT anchors.
    top1 = joined.loc[(joined.scope == "whole_series")
                      & (joined.metric == "top1_event_hit_pm100")
                      & (joined.dataset == "UCR-Archive-2021")]
    top1p = top1.pivot(index="group_id", columns="method", values="value")
    for anchor in anchors:
        if anchor not in top1p.columns:
            continue
        for candidate in candidates:
            if candidate not in top1p.columns:
                continue
            pair = top1p[[candidate, anchor]].dropna()
            if pair.empty:
                continue
            delta = (pair[candidate] - pair[anchor]).to_numpy(dtype=float)
            boot = rng.choice(delta, size=(10_000, len(delta)), replace=True).mean(axis=1)
            bootstrap_rows.append({
                "metric": "UCR_top1_event_hit_pm100", "scope": "whole_series",
                "candidate": candidate, "anchor": anchor, "n_groups": len(delta),
                "mean_delta": float(delta.mean()), "median_delta": float(np.median(delta)),
                "ci95_low": float(np.quantile(boot, 0.025)),
                "ci95_high": float(np.quantile(boot, 0.975)),
                "n_groups_candidate_better": int(np.sum(delta > 0)),
                "n_groups_tie": int(np.sum(delta == 0)),
            })
    paired_path = args.out_dir / "paired_group_bootstrap.csv"
    pd.DataFrame(bootstrap_rows).to_csv(paired_path, index=False)

    print({
        "n_sequences": int(joined.id.nunique()),
        "n_groups": int(joined.group_id.nunique()),
        "n_methods": int(joined.method.nunique()),
        "metrics_input_sha256": sha256(args.metrics),
        "outputs": {
            p.name: sha256(p) for p in
            (long_path, wide_path, group_path, dataset_path, paired_path)
        },
    })


if __name__ == "__main__":
    main()
