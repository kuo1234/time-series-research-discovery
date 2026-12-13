#!/usr/bin/env python3
"""B0-only parity check against the S4_BENCH official per-series VUS-PR table."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def selected_dev_ids(manifest: Path, groups: Path, lineage: Path) -> tuple[pd.DataFrame, set[str]]:
    """Return all 600 dev_core IDs; lineage is counted but does not narrow parity."""
    dev = pd.read_csv(manifest)
    dev = dev[
        ((dev["dataset"] == "UCR-Archive-2021"))
        | ((dev["dataset"] == "TSB-AD-U") & dev["eva_member"].astype(bool))
    ].copy()
    if len(dev) != 600 or dev["id"].nunique() != 600:
        raise ValueError("expected the S4_BENCH 600-ID UCR+Eva dev_core cohort")

    group_frame = pd.read_csv(groups, usecols=["series_id", "dataset", "group_id"])
    group_frame["series_id"] = group_frame["series_id"].map(
        lambda value: Path(str(value)).name
    )
    group_lookup = {
        (
            "UCR2021" if str(row.dataset) == "UCR-Archive-2021"
            else str(row.dataset),
            str(row.series_id),
        ): str(row.group_id)
        for row in group_frame.itertuples(index=False)
    }
    dev["source_file"] = dev["source_file"].map(
        lambda value: Path(str(value)).name
    )
    dev["group_id"] = [
        group_lookup.get((
            "UCR2021" if str(row.dataset) == "UCR-Archive-2021"
            else str(row.dataset),
            str(row.source_file),
        ), "")
        for row in dev.itertuples(index=False)
    ]
    if dev["group_id"].eq("").any():
        missing = dev.loc[dev["group_id"].eq(""), "id"].head(5).tolist()
        raise ValueError(f"DEV IDs missing source group mapping: {missing}")
    lineage_groups = set(
        pd.read_csv(lineage, usecols=["group"])["group"].dropna().astype(str)
    )
    excluded_ids = set(dev.loc[dev["group_id"].isin(lineage_groups), "id"].astype(str))
    return dev, excluded_ids


def check_b0(
    *,
    manifest: Path,
    groups: Path,
    lineage: Path,
    official_per_series: Path,
    data_dir: Path,
    vit_dir: Path,
    harness_dir: Path,
    tolerance: float = 1e-6,
) -> dict:
    sys.path.insert(0, str(harness_dir.resolve()))
    import s4_metrics

    eligible, excluded = selected_dev_ids(manifest, groups, lineage)
    ids = set(eligible["id"].astype(str))
    reference = pd.read_csv(
        official_per_series,
        usecols=["id", "method", "VUS-PR"],
    )
    reference = reference[
        reference["method"].eq("PCW_x30") & reference["id"].astype(str).isin(ids)
    ].copy()
    if len(reference) != len(ids) or reference["id"].nunique() != len(ids):
        raise ValueError("S4_BENCH PCW_x30 table does not cover the eligible IDs exactly")
    reference_by_id = reference.set_index("id")["VUS-PR"].to_dict()
    meta_by_id = eligible.set_index("id").to_dict(orient="index")

    compared = []
    for sid in sorted(ids):
        row = meta_by_id[sid]
        record = s4_metrics.load_record(data_dir, sid)
        score_arrays, score_meta = s4_metrics.load_scores(vit_dir, sid, "")
        if score_meta.get("id") != sid:
            raise ValueError(f"{sid}: S4 score provenance ID mismatch")
        if score_meta.get("raw_sha256") != str(row["sha256"]):
            raise ValueError(f"{sid}: S4 score provenance hash mismatch")
        score_key = "score_AP_x30_ovl_PCW_PONLY"
        if score_key not in score_arrays:
            raise ValueError(f"{sid}: missing B0 source score {score_key}")
        label = np.asarray(record["label"], dtype=np.uint8)
        raw_x = np.asarray(record["x"], dtype=np.float64)
        score = np.asarray(score_arrays[score_key], dtype=np.float64)
        if len(score) != len(label) or len(score) != len(raw_x):
            raise ValueError(f"{sid}: B0 score/label/value length mismatch")
        metric_rows = s4_metrics.evaluate_one(
            SimpleNamespace(
                id=sid,
                dataset=str(row["dataset"]),
                family=str(row["family"]),
                train_end=int(row["train_end"]),
            ),
            label, raw_x, {"B0_PCW_x30": score},
        )
        calculated = next(
            (
                float(item["value"]) for item in metric_rows
                if item["metric"] == "VUS-PR"
                and item["scope"] == "whole_series"
            ),
            float("nan"),
        )
        expected = float(reference_by_id[sid])
        both_nan = bool(np.isnan(expected) and np.isnan(calculated))
        diff = 0.0 if both_nan else abs(expected - calculated)
        compared.append({
            "id": sid,
            "official_B0_VUS-PR": expected,
            "recomputed_B0_VUS-PR": calculated,
            "absolute_difference": diff,
            "both_undefined": both_nan,
        })

    diffs = np.asarray(
        [row["absolute_difference"] for row in compared if not row["both_undefined"]],
        dtype=np.float64,
    )
    failed = [
        row for row in compared
        if not row["both_undefined"]
        and (not np.isfinite(row["absolute_difference"])
             or row["absolute_difference"] > tolerance)
    ]
    if not all(
        row["both_undefined"]
        or np.isfinite(row["official_B0_VUS-PR"])
        == np.isfinite(row["recomputed_B0_VUS-PR"])
        for row in compared
    ):
        raise AssertionError("B0 undefined/defined parity mismatch")
    return {
        "status": "passed" if not failed else "failed",
        "cohort": "all 600 S4_BENCH dev_core IDs (UCR Archive 250 + official Eva 350); lineage exclusions apply to later selection, not parity",
        "n_dev_core_ids": 600,
        "n_lineage_excluded_ids": len(excluded),
        "n_compared_ids": len(compared),
        "method": "B0 / PCW_x30 only",
        "official_metric": "s4_metrics.evaluate_one → TSB_AD.get_metrics VUS-PR whole-series",
        "tolerance": float(tolerance),
        "n_defined": int(sum(not row["both_undefined"] for row in compared)),
        "n_undefined_both": int(sum(row["both_undefined"] for row in compared)),
        "max_absolute_difference": float(diffs.max()) if len(diffs) else 0.0,
        "mean_absolute_difference": float(diffs.mean()) if len(diffs) else 0.0,
        "n_over_tolerance": len(failed),
        "failed_ids": [row["id"] for row in failed],
        "input_sha256": {
            "dev_manifest": sha256(manifest),
            "groups_manifest": sha256(groups),
            "lineage_exclusion": sha256(lineage),
            "official_per_series_metrics": sha256(official_per_series),
            "s4_metrics": sha256(harness_dir / "s4_metrics.py"),
        },
        "per_series_B0_only": compared,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--groups", type=Path, required=True)
    parser.add_argument("--lineage", type=Path, required=True)
    parser.add_argument("--official-per-series", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--vit-dir", type=Path, required=True)
    parser.add_argument("--harness-dir", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-csv", type=Path, required=True)
    args = parser.parse_args()
    result = check_b0(
        manifest=args.manifest.expanduser().resolve(strict=True),
        groups=args.groups.expanduser().resolve(strict=True),
        lineage=args.lineage.expanduser().resolve(strict=True),
        official_per_series=args.official_per_series.expanduser().resolve(strict=True),
        data_dir=args.data_dir.expanduser().resolve(strict=True),
        vit_dir=args.vit_dir.expanduser().resolve(strict=True),
        harness_dir=args.harness_dir.expanduser().resolve(strict=True),
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    pd.DataFrame(result.pop("per_series_B0_only")).to_csv(args.out_csv, index=False)
    print(json.dumps({k: v for k, v in result.items()}, sort_keys=True))
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())

