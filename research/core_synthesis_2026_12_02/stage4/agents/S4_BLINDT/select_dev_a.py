#!/usr/bin/env python3
"""Create a label-free, group-disjoint DEV-A compute-budget subset."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SEED = 20261206
UCR_MAX_T = 50_000
TSB_MAX_T = 50_000
TSB_MAX_VIEWS_PER_GROUP = 1_000
TSB_VIEW_BUDGET = 15_000


def main() -> None:
    split = pd.read_csv(ROOT / "data_manifests/dev_split_v1.csv")
    split = split.loc[split["split"].eq("DEV-A")].copy()
    manifest = pd.read_csv(ROOT / "data_manifests/dev_series_v1.csv")
    dev = split.merge(
        manifest,
        left_on="series_id",
        right_on="source_file",
        validate="one_to_one",
        suffixes=("_split", ""),
    ).sort_values("source_file")
    dev["views"] = ((dev["T"] - 240) // 60 + 1).clip(lower=0).astype(int)
    if not dev["split"].eq("DEV-A").all():
        raise RuntimeError("non-DEV-A row reached selection")

    rng = np.random.default_rng(SEED)
    ucr = (
        dev.loc[dev["dataset"].eq("UCR-Archive-2021") & dev["T"].le(UCR_MAX_T)]
        .drop_duplicates("group_id")
        .copy()
    )
    seen = set(ucr["group_id"])
    tsb = (
        dev.loc[dev["dataset"].eq("TSB-AD-U") & dev["T"].le(TSB_MAX_T)]
        .drop_duplicates("group_id")
        .copy()
    )

    # Guarantee one random eligible group per source family where possible,
    # then fill the remaining view budget in randomized round-robin order.
    chosen: list[dict] = []
    for _family, block in tsb.groupby("group_family", sort=True):
        block = block.loc[~block["group_id"].isin(seen)]
        if len(block):
            row = block.iloc[int(rng.integers(len(block)))]
            chosen.append(row.to_dict())
            seen.add(row["group_id"])
    used_views = sum(int(row["views"]) for row in chosen)
    remaining = TSB_VIEW_BUDGET - used_views
    rest = tsb.loc[~tsb["group_id"].isin(seen)]
    queues = {
        family: list(block.iloc[rng.permutation(len(block))].itertuples(index=False))
        for family, block in rest.groupby("group_family", sort=True)
    }
    added_views = 0
    while True:
        added = False
        for family in sorted(queues):
            queue = queues[family]
            while queue:
                row = queue.pop()
                if (
                    int(row.views) <= TSB_MAX_VIEWS_PER_GROUP
                    and added_views + int(row.views) <= remaining
                ):
                    chosen.append(row._asdict())
                    seen.add(row.group_id)
                    added_views += int(row.views)
                    added = True
                    break
        if not added:
            break

    tsb_selected = pd.DataFrame(chosen)
    tsb_selected["selection_reason"] = "TSB family-stratified randomized group; DEV-A, T<=50k"
    ucr["selection_reason"] = "UCR DEV-A group; T<=50k"
    selected = pd.concat([ucr, tsb_selected], ignore_index=True)
    selected = selected.sort_values(["dataset", "source_file"]).reset_index(drop=True)
    if selected["group_id"].duplicated().any():
        raise RuntimeError("group leakage: selection contains repeated group_id")
    if not selected["split"].eq("DEV-A").all():
        raise RuntimeError("selection contains a non-DEV-A record")

    columns = [
        "id", "dataset", "split", "source_file", "group_id", "group_family",
        "T", "train_end", "views", "selection_reason",
    ]
    out = Path(__file__).resolve().parent / "selected_dev_a.csv"
    selected[columns].to_csv(out, index=False)
    n_ucr = selected.loc[selected["dataset"].eq("UCR-Archive-2021"), "group_id"].nunique()
    n_tsb = selected.loc[selected["dataset"].eq("TSB-AD-U"), "group_id"].nunique()
    print(
        f"groups={selected.group_id.nunique()} rows={len(selected)} "
        f"forwards={int(selected.views.sum())} "
        f"UCR-groups={n_ucr} TSB-groups={n_tsb}"
    )
    print(selected.groupby("dataset").agg(
        groups=("group_id", "nunique"), views=("views", "sum")
    ).to_string())
    print(selected.groupby("group_family").agg(
        groups=("group_id", "nunique"), views=("views", "sum")
    ).to_string())


if __name__ == "__main__":
    main()
