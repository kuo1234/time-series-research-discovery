#!/usr/bin/env python3
"""Freeze a 40-group DEV-A pilot without reading labels or detector metrics."""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import pandas as pd

ROOT = Path("/Users/kuo/Desktop/code/tsrd-core/research/core_synthesis_2026_12_02/stage4/agents")
SPLIT = ROOT / "S4_DATA/dev_split_v1.csv"
UNIVERSE = ROOT / "S4_MAIN/e20_list.csv"
OUT = Path("/Users/kuo/Desktop/code/tsrd-core/research/core_synthesis_2026_12_02/stage4/agents/S4_POP")
SEED = 202712070401
QUOTAS = {
    "MULTI_EXTERNAL": 25,
    "MULTI_FALLBACK": 2,
    "UCR_EXTERNAL": 10,
    "NONUCR_EXTERNAL": 3,
}


def main() -> None:
    split = pd.read_csv(SPLIT)
    universe = pd.read_csv(UNIVERSE)
    universe["series_id"] = universe["name"].astype(str) + ".csv"
    frame = universe.merge(split, on="series_id", how="left", validate="one_to_one")
    frame = frame[frame["split"].eq("DEV-A")].copy()
    if len(frame) != len(universe):
        raise RuntimeError(f"Expected all {len(universe)} E20 targets to be DEV-A; got {len(frame)}")

    deva = split[split["split"].eq("DEV-A")]
    family_group_counts = deva.groupby("group_family")["group_id"].nunique().to_dict()
    frame["has_external_group"] = frame.apply(
        lambda row: family_group_counts[row["group_family"]] > 1, axis=1
    )

    # A source group present in multiple E20 strata must appear once. MULTI
    # takes precedence, then UCR, then NONUCR; this assignment is label-free.
    stratum_priority = {"MULTI": 0, "UCR": 1, "NONUCR": 2}
    assignments: dict[str, str] = {}
    for group_id, rows in frame.groupby("group_id", sort=True):
        strata = sorted(rows["stratum"].unique(), key=lambda value: stratum_priority[value])
        assignments[group_id] = strata[0]

    candidates: dict[str, dict[str, list[dict[str, object]]]] = {
        key: {} for key in QUOTAS
    }
    for group_id, rows in frame.groupby("group_id", sort=True):
        stratum = assignments[group_id]
        rows = rows[rows["stratum"].eq(stratum)].sort_values("series_id")
        covered = bool(rows["has_external_group"].iloc[0])
        if stratum == "MULTI":
            bucket = "MULTI_EXTERNAL" if covered else "MULTI_FALLBACK"
        elif stratum == "UCR":
            bucket = "UCR_EXTERNAL" if covered else "UCR_FALLBACK"
        else:
            bucket = "NONUCR_EXTERNAL" if covered else "NONUCR_FALLBACK"
        candidates.setdefault(bucket, {})[group_id] = rows.to_dict("records")

    rng = random.Random(SEED)
    selected: list[dict[str, object]] = []
    bucket_metadata = {}
    for bucket, quota in QUOTAS.items():
        groups = sorted(candidates.get(bucket, {}))
        if len(groups) < quota:
            raise RuntimeError(f"{bucket}: need {quota} groups; only {len(groups)} available")
        chosen_groups = rng.sample(groups, quota)
        chosen_groups.sort()
        for group_id in chosen_groups:
            series_rows = candidates[bucket][group_id]
            row = rng.choice(series_rows)
            selected.append(
                {
                    "pilot_bucket": bucket,
                    "pilot_seed": SEED,
                    "series_id": row["series_id"],
                    "name": row["name"],
                    "group_id": group_id,
                    "group_family": row["group_family"],
                    "stratum": row["stratum"],
                    "crop": bool(row["crop"]),
                    "has_external_group": bool(row["has_external_group"]),
                    "split": row["split"],
                    "hash_sha256": row["hash_sha256"],
                }
            )
        bucket_metadata[bucket] = {
            "quota": quota,
            "available_groups": len(groups),
            "selected_groups": chosen_groups,
        }

    result = pd.DataFrame(selected).sort_values(
        ["pilot_bucket", "group_id"], kind="stable"
    ).reset_index(drop=True)
    if len(result) != 40 or result["group_id"].nunique() != 40:
        raise RuntimeError("Pilot must have exactly 40 rows from 40 distinct groups")
    result.to_csv(OUT / "pilot_manifest.csv", index=False)

    sha = hashlib.sha256((OUT / "pilot_manifest.csv").read_bytes()).hexdigest()
    metadata = {
        "seed": SEED,
        "sampling_unit": "group_id",
        "one_target_series_per_group": True,
        "group_stratum_priority": ["MULTI", "UCR", "NONUCR"],
        "quotas": bucket_metadata,
        "n_rows": len(result),
        "n_groups": int(result["group_id"].nunique()),
        "manifest_sha256": sha,
        "label_fields_read": False,
        "score_fields_read": False,
        "input_sha256": {
            str(SPLIT): hashlib.sha256(SPLIT.read_bytes()).hexdigest(),
            str(UNIVERSE): hashlib.sha256(UNIVERSE.read_bytes()).hexdigest(),
        },
    }
    (OUT / "selection_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps(metadata, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
