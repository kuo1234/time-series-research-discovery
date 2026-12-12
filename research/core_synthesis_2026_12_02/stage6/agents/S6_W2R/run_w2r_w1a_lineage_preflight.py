#!/usr/bin/env python3
"""Audit frozen W1a group membership against the W2-R P5 outer-fold map."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

W1A_CLASSES = ("UCR", "MULTI")


def audit(
    *,
    materials_path: Path,
    pool_manifest: Path,
    frozen_fold_map: Path,
    lineage_exclusions: Path,
) -> dict:
    materials = pd.read_csv(materials_path, dtype=str, keep_default_na=False)
    required_materials = {"material_class", "group_id", "series_id"}
    if not required_materials.issubset(materials.columns):
        raise ValueError(
            f"W1 materials lack {sorted(required_materials - set(materials.columns))}"
        )
    w1a = materials.loc[materials.material_class.isin(W1A_CLASSES)].copy()
    if len(w1a) != 40 or w1a.group_id.astype(str).nunique() != 40:
        raise ValueError("frozen W1a inventory must contain exactly 40 groups")

    pool = pd.read_csv(pool_manifest, dtype={"series": str, "group": str})
    frozen = pd.read_csv(frozen_fold_map, dtype={"series": str, "group": str})
    lineage = pd.read_csv(lineage_exclusions, dtype={"group": str})
    if not {"series", "group", "fold"}.issubset(pool.columns):
        raise ValueError("P5 pool lacks sequence/group/fold columns")
    if not {"series", "group", "fold"}.issubset(frozen.columns):
        raise ValueError("frozen P5 map lacks sequence/group/fold columns")
    if "group" not in lineage:
        raise ValueError("P5 lineage-exclusion manifest lacks group IDs")

    pool_map = pool[["series", "group", "fold"]].copy()
    frozen_map = frozen[["series", "group", "fold"]].copy()
    for frame in (pool_map, frozen_map):
        frame["series"] = frame.series.astype(str)
        frame["group"] = frame.group.astype(str)
        frame["fold"] = frame.fold.astype(int)
    check = pool_map.merge(
        frozen_map,
        on="series",
        how="outer",
        suffixes=("_pool", "_frozen"),
        indicator=True,
        validate="one_to_one",
    )
    if (
        not check["_merge"].eq("both").all()
        or not check.group_pool.eq(check.group_frozen).all()
        or not check.fold_pool.eq(check.fold_frozen).all()
    ):
        raise ValueError("P5 pool differs from the frozen sequence/group/fold map")

    pool_groups = set(pool_map.group.astype(str))
    excluded_groups = set(lineage.group.dropna().astype(str))
    lineage_overlap = pool_groups & excluded_groups
    if lineage_overlap:
        raise ValueError(
            "P5 training pool contains groups listed in the frozen lineage exclusions"
        )

    group_folds = pool_map.groupby("group").fold.nunique()
    if (group_folds != 1).any():
        raise ValueError("a frozen P5 group crosses outer folds")
    fold_by_group = (
        pool_map[["group", "fold"]]
        .drop_duplicates()
        .set_index("group")["fold"]
        .astype(int)
        .to_dict()
    )
    w1_groups = sorted(w1a.group_id.astype(str).unique())
    absent = sorted(set(w1_groups) - pool_groups)
    if absent:
        raise ValueError(f"W1a groups outside the frozen P5 pool: {absent}")

    group_receipts = []
    for group in w1_groups:
        fold = int(fold_by_group[group])
        heldout = pool_map.loc[
            pool_map.group.eq(group) & pool_map.fold.eq(fold), "series"
        ].astype(str)
        training_groups = set(
            pool_map.loc[pool_map.fold.ne(fold), "group"].astype(str)
        )
        if group in training_groups:
            raise AssertionError(f"{group}: W1a group occurs in its training folds")
        group_receipts.append(
            {
                "group": group,
                "heldout_fold": fold,
                "heldout_sequence_count": int(len(heldout)),
                "same_group_in_training_folds": False,
            }
        )

    return {
        "status": "PASS_W1A_GROUP_FOLD_PREFLIGHT",
        "materials_sha256": hashlib.sha256(materials_path.read_bytes()).hexdigest(),
        "pool_manifest": str(pool_manifest.resolve()),
        "frozen_fold_map": str(frozen_fold_map.resolve()),
        "lineage_exclusions_sha256": hashlib.sha256(
            lineage_exclusions.read_bytes()
        ).hexdigest(),
        "w1a_group_count": len(w1_groups),
        "w1a_groups_in_p5_pool": len(w1_groups) - len(absent),
        "w1a_group_outside_p5_pool": absent,
        "lineage_excluded_group_count": len(excluded_groups),
        "lineage_excluded_groups_in_training_pool": sorted(lineage_overlap),
        "all_lineage_excluded_groups_absent_from_training_pool": not lineage_overlap,
        "group_receipts": group_receipts,
        "scores_or_metrics_read": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--materials", type=Path, required=True)
    parser.add_argument("--pool-manifest", type=Path, required=True)
    parser.add_argument("--frozen-fold-map", type=Path, required=True)
    parser.add_argument("--lineage-exclusions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(
        materials_path=args.materials,
        pool_manifest=args.pool_manifest,
        frozen_fold_map=args.frozen_fold_map,
        lineage_exclusions=args.lineage_exclusions,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    temporary.replace(args.output)
    summary = {
        key: value for key, value in result.items() if key != "group_receipts"
    }
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
