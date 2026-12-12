#!/usr/bin/env python3
"""Run W2-R's pre-training, label/geometry-only readiness counts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from w2r_preflight import (
    PREF_COPY_SLOTS,
    count_n1_pool,
    estimate_w2r_cost,
    load_label_array,
    pref_geometry_bounds,
    validate_pref_fold_membership,
)

HERE = Path(__file__).resolve().parent
PREF_METHOD = "APP"
PREF_CONDITION = "A"
PREF_SHAPE = "spike"
PREF_COPY_MODE = "perturbed"
P5_RECEIPT_MEDIAN_SECONDS = 69.14


def run_preflight(
    *,
    pool_manifest: Path,
    frozen_fold_map: Path,
    pref_score_table: Path,
    pref_selection_counts_path: Path,
) -> dict:
    pool = pd.read_csv(pool_manifest, dtype={"series": str})
    frozen = pd.read_csv(frozen_fold_map, dtype={"series": str})
    pref = pd.read_csv(
        pref_score_table,
        usecols=[
            "group_id",
            "series_id",
            "group_status",
            "method",
            "arm",
            "shape",
            "copy_mode",
        ],
        dtype={
            "group_id": str,
            "series_id": str,
            "group_status": str,
            "method": str,
            "arm": str,
            "shape": str,
            "copy_mode": str,
        },
    )
    pref_counts = json.loads(pref_selection_counts_path.read_text())
    shuffle_counts = pref_counts.get("p_ref_c_shuffle")
    if (
        pref_counts.get("status") != "PASS_PREF_SELECTION_COUNTS_CACHE_ONLY"
        or pref_counts.get("encoder_invocations") != 0
        or pref_counts.get("label_or_metric_reads") is not False
        or set(pref_counts.get("perturbed_copy_mode", {})) != set(PREF_COPY_SLOTS)
        or not isinstance(shuffle_counts, dict)
        or set(shuffle_counts.get("query_selection_counts", {}))
        != set(PREF_COPY_SLOTS)
        or len(shuffle_counts.get("post_masking_diagnostics_by_group", {})) != 16
        or len(shuffle_counts.get("a_condition_anchor_diagnostics_by_group", {}))
        != 16
    ):
        raise ValueError(
            "P-REF exact selection/shuffle preflight receipt failed closed validation"
        )
    required_pool = {
        "series",
        "group",
        "stratum",
        "fold",
        "n_windows",
        "starts_path",
        "label_path",
    }
    if not required_pool.issubset(pool.columns):
        raise ValueError(
            f"P5 pool manifest lacks {sorted(required_pool - set(pool.columns))}"
        )
    required_frozen = {"series", "group", "fold"}
    if not required_frozen.issubset(frozen.columns):
        raise ValueError(
            f"frozen fold map lacks {sorted(required_frozen - set(frozen.columns))}"
        )
    if len(pool) != 511 or pool.group.astype(str).nunique() != 381:
        raise ValueError("P5 pool must contain the frozen 511 sequences/381 groups")

    runtime_map = pool[["series", "group", "fold"]].copy()
    runtime_map["series"] = runtime_map.series.astype(str)
    runtime_map["group"] = runtime_map.group.astype(str)
    runtime_map["fold"] = runtime_map.fold.astype(int)
    frozen = frozen[["series", "group", "fold"]].copy()
    frozen["series"] = frozen.series.astype(str)
    frozen["group"] = frozen.group.astype(str)
    frozen["fold"] = frozen.fold.astype(int)
    if runtime_map.duplicated("series").any() or frozen.duplicated("series").any():
        raise ValueError("sequence-to-group/fold maps must have unique series")
    comparison = runtime_map.merge(
        frozen,
        on="series",
        how="outer",
        suffixes=("_runtime", "_frozen"),
        indicator=True,
        validate="one_to_one",
    )
    if (
        not comparison["_merge"].eq("both").all()
        or not comparison.group_runtime.eq(comparison.group_frozen).all()
        or not comparison.fold_runtime.eq(comparison.fold_frozen).all()
    ):
        raise ValueError("P5 runtime pool does not match the frozen sequence/group/fold map")

    pref_primary = pref[
        pref.method.eq(PREF_METHOD)
        & pref.arm.eq(PREF_CONDITION)
        & pref["shape"].eq(PREF_SHAPE)
        & pref.copy_mode.eq(PREF_COPY_MODE)
    ]
    fold_receipt = validate_pref_fold_membership(pref_primary, frozen)
    n1 = count_n1_pool(
        pool,
        lambda row: load_label_array(str(row["label_path"])),
        lambda row: np.load(
            str(row["starts_path"]), allow_pickle=False, mmap_mode="r"
        ),
    )
    cost = estimate_w2r_cost(
        pool,
        total_windows=int(pool.n_windows.astype(int).sum()),
        p5_seconds_per_3020_steps=P5_RECEIPT_MEDIAN_SECONDS,
    )
    return {
        "status": "PASS_PREFLIGHT_COUNTS_COMPLETE",
        "preregistration": "PREREG_W2.md v3; frozen commit 639d44b",
        "training_started": False,
        "scores_or_metrics_read": False,
        "inputs": {
            "pool_manifest": str(pool_manifest),
            "frozen_fold_map": str(frozen_fold_map),
            "p_ref_score_inventory": str(pref_score_table),
            "p_ref_selection_counts": str(pref_selection_counts_path),
            "label_source": "P5 prepared point-label arrays",
        },
        "pool": {
            "sequences": int(len(pool)),
            "groups": int(pool.group.astype(str).nunique()),
            "windows": int(pool.n_windows.astype(int).sum()),
            "group_fold_map": "PASS_EXACT_FROZEN_MATCH",
        },
        "pref_fold_membership": fold_receipt,
        "pref_geometry_bounds": pref_geometry_bounds(),
        "pref_selection_counts": {
            "status": pref_counts["status"],
            "encoder_invocations": pref_counts["encoder_invocations"],
            "cache": pref_counts["cache"],
            "perturbed_copy_mode": pref_counts["perturbed_copy_mode"],
            "exact_copy_mode_supplement": pref_counts["exact_copy_mode_supplement"],
            "p_ref_c_shuffle": shuffle_counts,
        },
        "n1_applicability": n1,
        "cost_estimate": cost,
        "p5_timing_context_seconds_per_3020_steps": {
            "RR-gate-only_median": 61.66,
            "RR-shuffle_median": 62.11,
            "EGR-RR_median_used_for_conservative_anchor": 69.14,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool-manifest", type=Path, required=True)
    parser.add_argument("--frozen-fold-map", type=Path, required=True)
    parser.add_argument("--pref-score-table", type=Path, required=True)
    parser.add_argument("--pref-selection-counts", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=HERE / "w2r_preflight_counts.json",
    )
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(HERE.resolve()):
        raise ValueError("preflight output must remain under S6_W2R")
    result = run_preflight(
        pool_manifest=args.pool_manifest,
        frozen_fold_map=args.frozen_fold_map,
        pref_score_table=args.pref_score_table,
        pref_selection_counts_path=args.pref_selection_counts,
    )
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
