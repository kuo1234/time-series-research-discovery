#!/usr/bin/env python3
"""Label-free coverage audit for the preregistered literal `_tr_`-only pool."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

import pop_runner as pop

HERE = Path(__file__).resolve().parent


def strict_pool(target, deva, crop_map, length_cache):
    candidates = deva[
        deva["group_family"].eq(target["group_family"])
        & ~deva["group_id"].eq(target["group_id"])
    ].sort_values("series_id")
    pool = []
    for _, ref in candidates.iterrows():
        sid = str(ref["series_id"])
        if re.search(r"_tr_\d+_", sid) is None:
            continue
        if sid not in length_cache:
            x = pop.load_data_only(sid, crop_map.get(sid, False))
            length_cache[sid] = len(x)
        starts = pop.lab.starts_of(length_cache[sid], pop.W, pop.STRIDE)
        train_end = pop.parse_train_end(sid)
        pool.extend(
            (sid, int(start), str(ref["group_id"]))
            for start in starts
            if int(start) + pop.W <= train_end
        )
    return pool


def main() -> None:
    manifest, deva, crop_map = pop.target_rows()
    affected = manifest[
        manifest["group_family"].eq("UCR-linked-source")
        & manifest["has_external_group"].astype(bool)
    ]
    universe = pd.read_csv(pop.E20_LIST)
    e20_ids = {str(name) + ".csv" for name in universe["name"]}
    length_cache = {}
    rows = []
    for _, target in affected.iterrows():
        pool = strict_pool(target, deva, crop_map, length_cache)
        selected = pop.uniform_cap(pool)
        rows.append({
            "series_id": str(target["series_id"]),
            "group_id": str(target["group_id"]),
            "stratum": str(target["stratum"]),
            "strict_candidate_windows": len(pool),
            "strict_selected_refs": len(selected),
            "strict_selected_ref_series": len({item[0] for item in selected}),
            "strict_selected_groups": len({item[2] for item in selected}),
            "selected_out_of_e20_forward_upper_bound": sum(
                item[0] not in e20_ids for item in selected
            ),
        })
    frame = pd.DataFrame(rows)
    frame.to_csv(HERE / "strict_prefix_preflight.csv", index=False)
    summary = {
        "targets": len(frame),
        "strict_candidate_windows_sum": int(frame["strict_candidate_windows"].sum()),
        "strict_selected_refs_sum": int(frame["strict_selected_refs"].sum()),
        "selected_out_of_e20_forward_upper_bound": int(
            frame["selected_out_of_e20_forward_upper_bound"].sum()
        ),
        "n_targets_with_at_least_3_refs": int((frame["strict_selected_refs"] >= 3).sum()),
        "label_fields_read": False,
        "scores_read_or_written": False,
        "input_sha256": {
            str(pop.MANIFEST): pop.sha_file(pop.MANIFEST),
            str(pop.SPLIT): pop.sha_file(pop.SPLIT),
            str(pop.E20_LIST): pop.sha_file(pop.E20_LIST),
            str(HERE / "strict_prefix_preflight.py"): pop.sha_file(
                HERE / "strict_prefix_preflight.py"
            ),
        },
    }
    (HERE / "strict_prefix_preflight.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
