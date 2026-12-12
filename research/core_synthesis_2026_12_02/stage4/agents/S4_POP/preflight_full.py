#!/usr/bin/env python3
"""Estimate full-E20 reference coverage/encode budget without reading labels."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

import pop_runner as pop

HERE = Path(__file__).resolve().parent
QUOTA = 25_000


def main() -> None:
    universe = pd.read_csv(pop.E20_LIST)
    split = pd.read_csv(pop.SPLIT)
    universe["series_id"] = universe["name"].astype(str) + ".csv"
    targets = universe.merge(
        split,
        on="series_id",
        how="left",
        validate="one_to_one",
    )
    if not targets["split"].eq("DEV-A").all():
        raise RuntimeError("Full E20 universe contains non-DEV-A targets")

    deva = split[split["split"].eq("DEV-A")].copy()
    family_group_counts = deva.groupby("group_family")["group_id"].nunique()
    targets["has_external_group"] = targets["group_family"].map(
        family_group_counts
    ).gt(1)
    targets["pilot_bucket"] = "FULL_E20"
    crop_map = {
        str(row["name"]) + ".csv": bool(row["crop"])
        for _, row in universe.iterrows()
    }
    e20_ids = set(universe["series_id"].astype(str))
    length_cache: dict[str, int] = {}
    e20_cache_status: dict[str, bool] = {}
    rows = []

    for _, target in targets.iterrows():
        plan = pop.target_cache_plan(target, crop_map)
        pool = (
            []
            if not bool(target["has_external_group"])
            else pop.build_candidate_pool(target, deva, crop_map, length_cache)
        )
        selected = pop.uniform_cap(pool)
        selected_ids = {row[0] for row in selected}
        out_of_e20 = sum(row[0] not in e20_ids for row in selected)
        missing_inlist_ids = selected_ids & e20_ids
        missing_inlist_windows = 0
        for sid in sorted(missing_inlist_ids):
            if sid not in e20_cache_status:
                x = pop.load_data_only(sid, crop_map.get(sid, False))
                _, imgs = pop.full_windows(x)
                cached, _ = pop.read_cached_full(imgs)
                e20_cache_status[sid] = cached is not None
                del x, imgs, cached
            if not e20_cache_status[sid]:
                missing_inlist_windows += sum(row[0] == sid for row in selected)
        rows.append({
            "series_id": str(target["series_id"]),
            "group_id": str(target["group_id"]),
            "group_family": str(target["group_family"]),
            "stratum": str(target["stratum"]),
            "fallback": not bool(target["has_external_group"]),
            "target_token_cache": str(plan["cache_source"]),
            "query_views": len(plan["starts"]),
            "candidate_prefix_windows": len(pool),
            "selected_pool_refs": len(selected),
            "selected_ref_series": len(selected_ids),
            "selected_out_of_e20_forward_upper_bound": int(out_of_e20),
            "selected_e20_refs_missing_full_cache_windows": int(missing_inlist_windows),
        })
        del plan

    coverage = pd.DataFrame(rows)
    coverage.to_csv(HERE / "full_preflight_coverage.csv", index=False)
    summary = {
        "n_targets": len(coverage),
        "target_cache_misses": int(coverage["target_token_cache"].eq("miss").sum()),
        "candidate_prefix_windows_sum": int(coverage["candidate_prefix_windows"].sum()),
        "selected_reference_windows_sum": int(coverage["selected_pool_refs"].sum()),
        "selected_out_of_e20_forward_upper_bound": int(
            coverage["selected_out_of_e20_forward_upper_bound"].sum()
        ),
        "selected_e20_refs_missing_full_cache_windows": int(
            coverage["selected_e20_refs_missing_full_cache_windows"].sum()
        ),
        "quota_forwards": QUOTA,
        "quota_pass": bool(
            coverage["target_token_cache"].ne("miss").all()
            and coverage["selected_e20_refs_missing_full_cache_windows"].sum() == 0
            and coverage["selected_out_of_e20_forward_upper_bound"].sum() <= QUOTA
        ),
        "input_hashes": {
            str(pop.E20_LIST): pop.sha_file(pop.E20_LIST),
            str(pop.SPLIT): pop.sha_file(pop.SPLIT),
            str(HERE / "preflight_full.py"): pop.sha_file(HERE / "preflight_full.py"),
            str(HERE / "pop_runner.py"): pop.sha_file(HERE / "pop_runner.py"),
        },
        "labels_read": False,
        "scores_read_or_written": False,
    }
    (HERE / "full_preflight_coverage.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
