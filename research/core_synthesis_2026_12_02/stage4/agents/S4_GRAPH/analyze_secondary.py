"""Secondary AUC-PR paired bootstrap and UCR top-1 summaries.

This does not alter the preregistered VUS-PR decision or its stopping rule.
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 202712070402
N_BOOT = 10_000


def paired_group_boot(df: pd.DataFrame, a: str, b: str) -> dict:
    grouped = df.groupby("group", sort=True)[[a, b]].mean().dropna()
    delta = (grouped[a] - grouped[b]).to_numpy(dtype=float)
    if not len(delta):
        raise ValueError(f"no valid paired groups for {a} - {b}")
    rng = np.random.default_rng(SEED)
    boot = rng.choice(delta, size=(N_BOOT, len(delta)), replace=True).mean(axis=1)
    return {
        "groups": int(len(delta)),
        "A": float(grouped[a].mean()),
        "B": float(grouped[b].mean()),
        "diff": float(delta.mean()),
        "lo": float(np.percentile(boot, 2.5)),
        "hi": float(np.percentile(boot, 97.5)),
        "n_pos": int((delta > 0).sum()),
        "n_neg": int((delta < 0).sum()),
        "n_tied": int((delta == 0).sum()),
    }


def main():
    if len(sys.argv) != 4:
        raise SystemExit(
            "usage: analyze_secondary.py pilot_rows.csv e20_baseline_dir output_dir"
        )
    graph_path, baseline_dir, output_dir = map(Path, sys.argv[1:])
    output_dir.mkdir(parents=True, exist_ok=True)
    shards = sorted(glob.glob(str(baseline_dir / "e20_s*.csv")))
    if not shards:
        raise FileNotFoundError(f"no E20 baseline shards in {baseline_dir}")
    baseline = pd.concat([pd.read_csv(path) for path in shards], ignore_index=True)
    baseline = baseline.drop_duplicates("series", keep="last")
    graph = pd.read_csv(graph_path)

    specs = [
        ("MULTI_RAW_PPR_MINUS_RAW_X30", "MULTI",
         "RAW_PPR|AUC_PR", "RAW_x30|AUC_PR"),
        ("UCR_RAW_PPR_MINUS_PCW_K3", "UCR",
         "RAW_PPR|AUC_PR", "PCW_k3|AUC_PR"),
        ("ALL_RAW_PPR_MINUS_RAW_K3", None,
         "RAW_PPR|AUC_PR", "RAW_k3|AUC_PR"),
    ]
    baseline_columns = sorted({b for _, _, _, b in specs})
    score_columns = sorted({x for _, _, a, b in specs for x in (a, b)})
    joined = graph.merge(
        baseline[["series", "group", *baseline_columns]],
        on="series",
        suffixes=("", "_base"),
        how="left",
        validate="one_to_one",
    )
    valid = joined[
        (joined.status == "ok")
        & joined.group.eq(joined.group_base)
        & joined[score_columns].notna().all(axis=1)
    ].copy()

    rows = []
    for label, stratum, a, b in specs:
        subset = valid if stratum is None else valid[valid.stratum == stratum]
        rows.append({"contrast": label, **paired_group_boot(subset, a, b)})
    pd.DataFrame(rows).to_csv(output_dir / "pilot_auc_contrasts.csv", index=False)

    ucr = graph[graph.stratum == "UCR"]
    top1_cols = [
        "RAW_PPR|top1", "RAW_COMP|top1", "RAW_BOTTLENECK|top1",
        "PCW_PPR|top1", "PCW_COMP|top1", "PCW_BOTTLENECK|top1",
    ]
    top1_rows = []
    for column in top1_cols:
        values = ucr[column].dropna()
        top1_rows.append({
            "score": column,
            "ucr_series": int(len(values)),
            "top1_hits": int(values.sum()),
            "top1_hit_rate": float(values.mean()) if len(values) else np.nan,
            "baseline_top1_available": False,
        })
    pd.DataFrame(top1_rows).to_csv(output_dir / "pilot_top1_summary.csv", index=False)
    meta = {
        "status": "secondary_only_no_change_to_preregistered_decision",
        "bootstrap_seed": SEED,
        "n_bootstrap": N_BOOT,
        "valid_joined": int(len(valid)),
        "sampled_rows": int(len(graph)),
        "baseline_group_mismatch_or_missing": int(len(graph) - len(valid)),
    }
    (output_dir / "pilot_secondary_metrics.json").write_text(
        json.dumps(meta, indent=2)
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
