#!/usr/bin/env python3
"""Freeze the label-blind DEV-A sample for S4_ADAPT."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from importlib.metadata import PackageNotFoundError, version

import numpy as np
import pandas as pd

SEED = 202712060201
MAX_T = 30_000
MAX_TSB_GROUPS_PER_FAMILY = 4


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def select(split_csv: Path, manifest_csv: Path) -> tuple[pd.DataFrame, dict]:
    split = pd.read_csv(split_csv)
    manifest = pd.read_csv(manifest_csv)
    dev = split.loc[split["split"].eq("DEV-A")].copy()
    # The split's series_id is the basename in the manifest's source_file.
    dev = dev.merge(
        manifest[["source_file", "id", "T", "train_end", "sha256", "family", "ucr_archive_match"]],
        left_on="series_id",
        right_on="source_file",
        how="left",
        validate="one_to_one",
    )
    if dev["id"].isna().any() or dev["T"].isna().any():
        missing = dev.loc[dev["id"].isna(), "series_id"].tolist()
        raise ValueError(f"DEV-A rows missing from manifest: {missing[:5]}")
    dev["T"] = dev["T"].astype(int)

    # UCR is exhaustive within DEV-A and the length limit. TSB UCR-linked
    # records are omitted because the corresponding UCR source rows are already
    # in the exhaustive UCR arm; other TSB families are sampled by group.
    ucr = dev.loc[(dev["dataset"] == "UCR2021") & (dev["T"] <= MAX_T)].copy()
    tsb = dev.loc[
        (dev["dataset"] == "TSB-AD-U")
        & (dev["T"] <= MAX_T)
        & (dev["group_family"] != "UCR-linked-source")
    ].copy()

    rng = np.random.default_rng(SEED)
    chosen_rows: list[pd.Series] = []
    family_counts: dict[str, dict[str, int]] = {}
    for family, fam in tsb.groupby("group_family", sort=True):
        group_ids = np.asarray(sorted(fam["group_id"].unique()), dtype=object)
        n_groups = min(MAX_TSB_GROUPS_PER_FAMILY, len(group_ids))
        picked_groups = rng.choice(group_ids, size=n_groups, replace=False)
        for group_id in picked_groups:
            candidates = fam.loc[fam["group_id"].eq(group_id)].sort_values("series_id")
            row_idx = int(rng.integers(len(candidates)))
            chosen_rows.append(candidates.iloc[row_idx])
        family_counts[str(family)] = {
            "eligible_series": int(len(fam)),
            "eligible_groups": int(fam["group_id"].nunique()),
            "selected_groups": int(n_groups),
        }

    tsb_selected = pd.DataFrame(chosen_rows)
    selected = pd.concat([ucr, tsb_selected], ignore_index=True)
    selected["sample_arm"] = np.where(selected["dataset"].eq("UCR2021"), "UCR_all", "TSB_sample")
    selected["source_family"] = np.where(
        selected["dataset"].eq("UCR2021"),
        selected["family"],
        selected["group_family"],
    )
    selected = selected.sort_values(["dataset", "source_family", "group_id", "series_id"]).reset_index(drop=True)
    if selected["id"].duplicated().any():
        raise ValueError("duplicate selected ids")
    selected["n_views"] = np.maximum(0, (selected["T"] - 240) // 60 + 1)

    keep = [
        "id", "series_id", "dataset", "group_id", "group_family", "source_family",
        "sample_arm", "T", "n_views", "train_end", "hash_sha256", "sha256",
        "ucr_archive_match", "seed_rule",
    ]
    # The local selection manifest contains no labels or event coordinates.
    out = selected[keep].rename(columns={"sha256": "raw_sha256"})
    summary = {
        "seed": SEED,
        "max_T": MAX_T,
        "tsb_max_groups_per_group_family": MAX_TSB_GROUPS_PER_FAMILY,
        "selection_rule": (
            "DEV-A only; include every UCR2021 row with T<=30000; for TSB-AD-U "
            "include non-UCR-linked-source rows with T<=30000, group by group_family, "
            "uniformly choose up to four distinct group_id without replacement, then "
            "uniformly choose one series within each selected group_id. Families and "
            "candidate series are sorted before seeded draws. No scores or labels used."
        ),
        "excluded_tsb_family": "UCR-linked-source (UCR source rows are included exhaustively)",
        "ucr_series": int(len(ucr)),
        "ucr_groups": int(ucr["group_id"].nunique()),
        "tsb_series": int(len(tsb_selected)),
        "tsb_groups": int(tsb_selected["group_id"].nunique()),
        "tsb_by_family": family_counts,
        "total_series": int(len(out)),
        "total_groups": int(out["group_id"].nunique()),
        "total_n_forward": int(out["n_views"].sum()),
        "split_sha256": sha256(split_csv),
        "manifest_sha256": sha256(manifest_csv),
        "package_versions": {},
    }
    for package in ("numpy", "pandas"):
        try:
            summary["package_versions"][package] = version(package)
        except PackageNotFoundError:
            summary["package_versions"][package] = "not-installed"
    return out, summary


def main() -> None:
    default_dir = Path(__file__).resolve().parent
    stage = default_dir.parent.parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", type=Path, default=stage / "agents/S4_DATA/dev_split_v1.csv")
    ap.add_argument("--manifest", type=Path, default=stage / "data_manifests/dev_series_v1.csv")
    ap.add_argument("--out", type=Path, default=default_dir / "selection_dev_a.csv")
    ap.add_argument("--summary", type=Path, default=default_dir / "selection_rule.json")
    args = ap.parse_args()
    selected, summary = select(args.split, args.manifest)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    selected.to_csv(args.out, index=False)
    summary["selection_csv_sha256"] = sha256(args.out)
    args.summary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "tsb_by_family"}, sort_keys=True))


if __name__ == "__main__":
    main()
