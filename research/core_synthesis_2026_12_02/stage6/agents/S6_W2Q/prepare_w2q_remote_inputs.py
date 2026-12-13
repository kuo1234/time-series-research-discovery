#!/usr/bin/env python3
"""Validate staged frozen P5 inputs and link their original paths onto HDD."""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from w2q_store import EXPECTED_LINEAGE_SHA256, sha256_file, verify_frozen_pool

EXPECTED_SERIES = 511
EXPECTED_GROUPS = 381
EXPECTED_WINDOWS = 101_998


def _write_json(path: Path, payload: dict) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite input-staging receipt: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    os.replace(temporary, path)


def stage_inputs(root: Path) -> dict:
    root = root.resolve()
    inputs = root / "inputs"
    assets = root / "assets"
    pool_path = inputs / "p5_d_a_pool_manifest.csv"
    fold_map_path = inputs / "p5_d_a_frozen_fold_map.csv"
    lineage_path = inputs / "p5_training_lineage_exclusion_v1.csv"
    materials_path = inputs / "S6_material_manifest_v1.csv"
    precount_path = inputs / "S6_E1_W1bp_precount.json"
    data_dir = root / "data" / "TSB-AD-U"
    required = (pool_path, lineage_path, materials_path, precount_path)
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"frozen W2-Q inputs are missing: {missing}")

    pool = pd.read_csv(pool_path, dtype={"series": str, "group": str})
    frozen = (
        pool[["series", "group", "fold"]]
        .drop_duplicates()
        .sort_values("series", kind="stable")
        .reset_index(drop=True)
    )
    if fold_map_path.exists():
        observed_frozen = pd.read_csv(
            fold_map_path, dtype={"series": str, "group": str}
        )
        if not observed_frozen.equals(frozen):
            raise ValueError("existing staged fold-map projection differs from P5 pool")
    else:
        frozen.to_csv(fold_map_path, index=False)
    audit = verify_frozen_pool(pool, frozen)
    if (
        audit["series"] != EXPECTED_SERIES
        or audit["groups"] != EXPECTED_GROUPS
        or audit["windows"] != EXPECTED_WINDOWS
    ):
        raise ValueError("staged P5 manifest differs from the registered 511/381 pool")
    lineage_sha = sha256_file(lineage_path)
    if lineage_sha != EXPECTED_LINEAGE_SHA256:
        raise ValueError("staged P5 lineage exclusion hash is not the frozen S5_DATA hash")

    materials = pd.read_csv(
        materials_path,
        dtype={"series_id": str, "group_id": str, "material_class": str},
    )
    precount = json.loads(precount_path.read_text())
    if (
        precount.get("status") != "PRECOUNT_NO_MODEL_NO_SCORES"
        or precount.get("materials_sha256") != sha256_file(materials_path)
        or sum(bool(row.get("primary")) for row in precount.get("groups", [])) != 13
    ):
        raise ValueError("frozen W1 materials do not match the no-score W1b' pre-count")

    starts_root = assets / "starts"
    labels_root = assets / "labels"
    series_rows = []
    runtime_pool = pool.copy()
    for row in pool.itertuples(index=False):
        name = str(row.series)
        raw_csv = data_dir / f"{name}.csv"
        start_file = starts_root / Path(str(row.starts_path)).name
        label_file = labels_root / Path(str(row.label_path)).name
        if not raw_csv.is_file() or not start_file.is_file() or not label_file.is_file():
            raise FileNotFoundError(
                f"{name}: missing raw CSV, starts, or labels in the lab staging tree"
            )
        starts = np.load(start_file, mmap_mode="r", allow_pickle=False)
        labels = np.load(label_file, mmap_mode="r", allow_pickle=False)
        if (
            starts.shape != (int(row.n_windows),)
            or starts.dtype.kind not in "iu"
            or labels.shape != (int(row.T),)
            or not np.isin(labels, (0, 1)).all()
        ):
            raise ValueError(f"{name}: staged P5 starts/labels do not match frozen metadata")
        original_starts_path = str(row.starts_path)
        original_label_path = str(row.label_path)
        if (
            not original_starts_path.startswith(str(Path.home() / "core2612") + "/")
            or not original_label_path.startswith(str(Path.home() / "core2612") + "/")
        ):
            raise ValueError(f"{name}: unexpected frozen P5 asset paths")
        runtime_pool.loc[runtime_pool.series.astype(str).eq(name), "starts_path"] = str(
            start_file.resolve()
        )
        runtime_pool.loc[runtime_pool.series.astype(str).eq(name), "label_path"] = str(
            label_file.resolve()
        )
        series_rows.append(
            {
                "series": name,
                "group": str(row.group),
                "fold": int(row.fold),
                "source_starts_path": original_starts_path,
                "source_label_path": original_label_path,
                "raw_csv_sha256": sha256_file(raw_csv),
                "starts_sha256": sha256_file(start_file),
                "labels_sha256": sha256_file(label_file),
            }
        )

    runtime_pool_path = inputs / "p5_d_a_pool_manifest_runtime.csv"
    if runtime_pool_path.exists():
        raise FileExistsError(f"refusing to overwrite runtime path map: {runtime_pool_path}")
    runtime_pool.to_csv(runtime_pool_path, index=False)

    payload = {
        "status": "PASS_W2Q_LAB_INPUT_STAGING",
        "host": os.uname().nodename,
        "root": str(root),
        "pool_manifest": {
            "path": str(pool_path),
            "sha256": sha256_file(pool_path),
            "rows": len(pool),
            "groups": int(pool.group.nunique()),
            "windows": int(pool.n_windows.sum()),
            "folds": sorted(int(value) for value in pool.fold.unique()),
        },
        "runtime_pool_manifest": {
            "path": str(runtime_pool_path),
            "sha256": sha256_file(runtime_pool_path),
            "purpose": "same frozen rows with only starts_path/label_path mapped to HDD copies",
        },
        "frozen_fold_map": {
            "source": "stable series/group/fold projection of the hash-verified P5 pool",
            "path": str(fold_map_path),
            "sha256": sha256_file(fold_map_path),
            "source_pool_manifest_sha256": sha256_file(pool_path),
        },
        "lineage_sha256": lineage_sha,
        "materials_sha256": sha256_file(materials_path),
        "precount_sha256": sha256_file(precount_path),
        "raw_data_dir": str(data_dir),
        "staged_sequences": len(series_rows),
        "runtime_path_mapping": "starts_path and label_path resolve to per-run HDD copies; original paths/hashes retained above",
        "sequence_assets": series_rows,
        "completed_epoch_seconds": time.time(),
    }
    _write_json(root / "inputs" / "input_staging_receipt.json", payload)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(stage_inputs(args.root), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
