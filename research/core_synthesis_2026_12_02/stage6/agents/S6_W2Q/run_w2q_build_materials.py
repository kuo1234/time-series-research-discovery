#!/usr/bin/env python3
"""Build fold-labelled token assets for the frozen W1a/W1b' W2-Q pairs."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from w2q_store import LAYERS, encode_column_batch, sha256_file
from w2q_materials import (
    PairedViews,
    build_w1a_paired_views,
    build_w1_probe_images,
    build_w1bp_paired_views,
)

HERE = Path(__file__).resolve().parent
W0_DIR = HERE.parent / "S6_W0"
W2R_DIR = HERE.parent / "S6_W2R"
DEFAULT_BATCH_SIZE = 64
GPU_FRACTION = 0.08


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _sha_array(values: np.ndarray, dtype: str) -> str:
    array = np.ascontiguousarray(np.asarray(values, dtype=dtype))
    return hashlib.sha256(array.view(np.uint8)).hexdigest()


def _w1_material_rows(materials: pd.DataFrame) -> pd.DataFrame:
    expected = {"UCR": 16, "MULTI": 24, "W3_EXTRA": 30}
    observed = {
        str(material_class): int(count)
        for material_class, count in materials["material_class"]
        .value_counts(dropna=False)
        .items()
    }
    if observed != expected:
        raise ValueError(
            f"frozen W1/W3 material classes differ from S6-W0: {observed}"
        )
    w1 = materials.loc[materials.material_class.isin(("UCR", "MULTI"))].copy()
    if w1["copy_group_index"].isna().any():
        raise ValueError("a frozen W1 material is missing its copy-group index")
    hash_columns = (
        "source_data_sha256",
        "source_label_sha256",
        "segment_sha256_le_f64",
        "segment_label_sha256_u8",
    )
    if any(column not in w1.columns for column in hash_columns):
        raise ValueError("frozen W1 materials lack source/segment hash columns")
    if w1.loc[:, list(hash_columns)].isna().any().any():
        raise ValueError("a frozen W1 material is missing a source/segment hash")
    if materials.loc[
        materials.material_class.eq("W3_EXTRA"), "copy_group_index"
    ].notna().any():
        raise ValueError("W3_EXTRA rows unexpectedly carry W1 copy-group indices")
    return w1


def _write_json(path: Path, payload: dict) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite W2-Q assets receipt: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    os.replace(temporary, path)


def _verified_materials(
    materials_path: Path,
    precount_path: Path,
    pool_manifest: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, dict, str]:
    if not materials_path.is_file() or not precount_path.is_file():
        raise FileNotFoundError("frozen W1 material manifest or W1b' pre-count is missing")
    if not pool_manifest.is_file():
        raise FileNotFoundError("frozen P5 pool manifest is missing")
    materials = pd.read_csv(
        materials_path,
        dtype={"series_id": str, "group_id": str, "material_class": str},
    )
    pool = pd.read_csv(pool_manifest, dtype={"series": str, "group": str})
    precount = json.loads(precount_path.read_text())
    if precount.get("status") != "PRECOUNT_NO_MODEL_NO_SCORES":
        raise ValueError("W1b' pre-count is not the frozen no-model pre-count")
    manifest_sha = sha256_file(materials_path)
    if precount.get("materials_sha256") != manifest_sha:
        raise ValueError("W1b' pre-count is bound to a different W1 material manifest")
    primary = {
        str(row["group_id"]): row
        for row in precount.get("groups", [])
        if bool(row.get("primary"))
    }
    if len(primary) != 13:
        raise ValueError(f"frozen FULL_W2_Q requires the 13 primary W1b' groups, got {len(primary)}")
    w1_materials = _w1_material_rows(materials)
    pool_groups = pool.set_index(pool.group.astype(str), drop=False)
    pool_by_series = pool.set_index(pool.series.astype(str), drop=False)
    selected = []
    for row in w1_materials.itertuples(index=False):
        group = str(row.group_id)
        series = str(row.series_id).removesuffix(".csv")
        if group not in pool_groups.index or series not in pool_by_series.index:
            raise ValueError(f"{group}/{series}: W1 material is outside the P5 frozen pool")
        frozen = pool_by_series.loc[series]
        if str(frozen["group"]) != group:
            raise ValueError(f"{series}: W1 material source group differs from P5")
        selected.append(
            {
                "series": series,
                "group": group,
                "fold": int(frozen["fold"]),
                "interval_start": int(row.interval_start),
                "interval_end": int(row.interval_end),
                "copy_group_index": int(row.copy_group_index),
                "material_class": str(row.material_class),
                "series_id": str(row.series_id),
                "source_data_sha256": str(row.source_data_sha256),
                "source_label_sha256": str(row.source_label_sha256),
                "segment_sha256_le_f64": str(row.segment_sha256_le_f64),
                "segment_label_sha256_u8": str(row.segment_label_sha256_u8),
                "clean_label_verified": str(row.clean_label_verified),
            }
        )
    selected_frame = pd.DataFrame(selected)
    if len(selected_frame) != 40 or selected_frame.group.nunique() != 40:
        raise ValueError("W1a materials must contain the frozen 40 unique groups")
    if not set(primary).issubset(set(selected_frame.group)):
        raise ValueError("W1b' primary groups are not covered by W1a clean materials")
    selected_frame["w1bp_primary"] = selected_frame.group.isin(primary)
    selected_frame["w1bp_period"] = selected_frame.group.map(
        {group: int(row["period"]) for group, row in primary.items()}
    )
    selected_frame["w1bp_acf_at_period"] = selected_frame.group.map(
        {group: float(row["acf_at_period"]) for group, row in primary.items()}
    )
    fold_counts = (
        selected_frame.loc[selected_frame.w1bp_primary]
        .groupby("fold")
        .group.nunique()
        .to_dict()
    )
    expected = {1: 2, 2: 4, 3: 2, 4: 1, 5: 4}
    if {int(key): int(value) for key, value in fold_counts.items()} != expected:
        raise ValueError("W1b' primary-group fold distribution differs from frozen metadata")
    return materials, selected_frame.sort_values("group", kind="stable"), precount, manifest_sha


def _load_clean_source(
    material,
    *,
    data_dir: Path,
    pool_by_series: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, dict]:
    row = pool_by_series.loc[str(material.series)]
    source_path = data_dir / f"{str(material.series).removesuffix('.csv')}.csv"
    frame = pd.read_csv(source_path, usecols=["Data", "Label"])
    values = frame["Data"].to_numpy(dtype=np.float64)
    labels = frame["Label"].to_numpy(dtype=np.uint8)
    begin, end = int(material.interval_start), int(material.interval_end)
    clean = np.asarray(values[begin:end], dtype=np.float64)
    clean_labels = np.asarray(labels[begin:end], dtype=np.uint8)
    if (
        labels.shape != values.shape
        or end > int(row["T"])
        or clean.shape != (1740,)
        or clean_labels.shape != (1740,)
        or clean_labels.any()
    ):
        raise ValueError(f"{material.series}: clean W1 source/labels failed frozen geometry")
    raw_data_sha = _sha_array(values, "<f8")
    raw_labels_sha = _sha_array(labels, "|u1")
    if raw_data_sha != str(material.source_data_sha256):
        raise ValueError(f"{material.series}: full Data vector differs from W1 manifest")
    if raw_labels_sha != str(material.source_label_sha256):
        raise ValueError(f"{material.series}: point labels differ from W1 manifest")
    segment_sha = _sha_array(clean, "<f8")
    segment_label_sha = _sha_array(clean_labels, "|u1")
    if (
        segment_sha != str(material.segment_sha256_le_f64)
        or segment_label_sha != str(material.segment_label_sha256_u8)
        or str(material.clean_label_verified) not in {"1", "True", "true"}
    ):
        raise ValueError(f"{material.series}: W1 clean-material hash/label oracle mismatch")
    return clean, clean_labels, {
        "source_data_sha256": raw_data_sha,
        "source_label_sha256": raw_labels_sha,
        "segment_sha256": segment_sha,
        "segment_label_sha256": segment_label_sha,
    }


def _encode_images(encoder, images: np.ndarray) -> np.ndarray:
    chunks = []
    for begin in range(0, len(images), DEFAULT_BATCH_SIZE):
        with torch.no_grad():
            chunks.append(
                encode_column_batch(encoder, images[begin : begin + DEFAULT_BATCH_SIZE])
            )
    return np.concatenate(chunks, axis=0).astype(np.float32, copy=False)


def build_assets(
    *,
    pool_manifest: Path,
    materials_path: Path,
    precount_path: Path,
    lab_path: Path,
    data_dir: Path,
    cache_dir: Path,
    output_root: Path,
    receipt_path: Path,
    max_groups: int | None = None,
) -> dict:
    if os.environ.get("S4LAB_DEVICE") != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("W2-Q material encoding requires S4LAB_DEVICE=cuda and CUDA")
    if receipt_path.exists():
        raise FileExistsError(f"refusing to overwrite W2-Q assets receipt: {receipt_path}")
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(GPU_FRACTION, device=0)
    _materials, selected, precount, material_manifest_sha = _verified_materials(
        materials_path, precount_path, pool_manifest
    )
    if max_groups is not None:
        if max_groups < 1:
            raise ValueError("--max-groups must be positive")
        selected = selected.head(max_groups).copy()
    pool = pd.read_csv(pool_manifest, dtype={"series": str, "group": str})
    pool_by_series = pool.assign(series=pool.series.astype(str)).set_index("series")
    lab = _load_module(lab_path.resolve(), "s6_w2q_material_lab")
    lab.DATA = data_dir.resolve()
    lab.CACHE = cache_dir.resolve()
    lab.DEVICE = "cuda"
    encoder = lab.enc()
    output_root.mkdir(parents=True, exist_ok=True)
    asset_dir = output_root / "materials"
    asset_dir.mkdir(parents=True, exist_ok=True)
    records = []
    started = time.perf_counter()
    for index, material in enumerate(selected.itertuples(index=False), start=1):
        group = str(material.group)
        clean, clean_labels, source_hashes = _load_clean_source(
            material,
            data_dir=data_dir,
            pool_by_series=pool_by_series,
        )
        point_views = build_w1a_paired_views(
            clean,
            clean_labels,
            series=str(material.series),
            group=group,
            fold=int(material.fold),
            group_index=int(material.copy_group_index),
            draw=lab.draw,
        )
        point_tokens = {
            "w1a_clean": _encode_images(encoder, point_views.clean_images),
            "w1a_nuisance": _encode_images(encoder, point_views.intervention_images),
            "w1a_benign": _encode_images(encoder, point_views.benign_images),
        }
        probe_images = build_w1_probe_images(
            clean,
            group_index=int(material.copy_group_index),
            draw=lab.draw,
        )
        probe_tokens = {
            key.replace("_images", "_tokens"): _encode_images(encoder, images)
            for key, images in probe_images.items()
        }
        arrays = {
            **point_tokens,
            **probe_tokens,
            "w1a_labels": point_views.labels,
            "w1a_nuisance_labels": point_views.intervention_labels,
            "w1a_benign_labels": point_views.benign_labels,
            "w1a_valid_label_mask": point_views.valid_label_mask.astype(np.uint8),
            "w1a_benign_valid_label_mask": point_views.benign_valid_label_mask.astype(np.uint8),
        }
        metadata = {
            "group": group,
            "series": str(material.series),
            "fold": int(material.fold),
            "source_hashes": source_hashes,
            "w1a": dict(point_views.metadata),
        }
        if bool(material.w1bp_primary):
            context_views = build_w1bp_paired_views(
                clean,
                clean_labels,
                series=str(material.series),
                group=group,
                fold=int(material.fold),
                period=int(material.w1bp_period),
                acf_at_period=float(material.w1bp_acf_at_period),
                draw=lab.draw,
            )
            arrays.update(
                {
                    "w1bp_baseline": _encode_images(encoder, context_views.baseline_images),
                    "w1bp_q2_cells": _encode_images(encoder, context_views.q2_cell_images),
                    "w1bp_q3_cells": _encode_images(encoder, context_views.q3_cell_images),
                    "w1bp_masked_cells": _encode_images(
                        encoder, context_views.masked_cell_images
                    ),
                    "w1bp_labels": context_views.labels,
                    "w1bp_valid_label_mask": context_views.valid_label_mask.astype(np.uint8),
                }
            )
            metadata["w1bp"] = dict(context_views.metadata)
        path = asset_dir / f"{group}.npz"
        if path.exists():
            raise FileExistsError(f"refusing to overwrite W2-Q group assets: {path}")
        temporary = path.with_name(path.name + f".tmp.{os.getpid()}.npz")
        np.savez(temporary, **arrays)
        os.replace(temporary, path)
        records.append(
            {
                **metadata,
                "path": str(path),
                "sha256": sha256_file(path),
                "token_shapes": {
                    key: list(value.shape)
                    for key, value in arrays.items()
                    if value.ndim >= 3
                },
                "w1bp_primary": bool(material.w1bp_primary),
            }
        )
        print(
            f"W2-Q intervention tokens {index}/{len(selected)} group={group} "
            f"w1bp={bool(material.w1bp_primary)} elapsed={time.perf_counter()-started:.1f}s",
            flush=True,
        )
    complete = max_groups is None
    expected_groups = 40 if complete else len(selected)
    if len(records) != expected_groups:
        raise RuntimeError("W2-Q material generation did not cover its requested group set")
    payload = {
        "status": "PASS_W2Q_INTERVENTION_ASSETS" if complete else "SMOKE_ONLY_NOT_RESULT",
        "material_manifest_sha256": material_manifest_sha,
        "precount_sha256": sha256_file(precount_path),
        "precount_primary_groups": int(
            sum(bool(row.get("primary")) for row in precount["groups"])
        ),
        "encoded_groups": len(records),
        "w1bp_primary_encoded": int(sum(row["w1bp_primary"] for row in records)),
        "w1a_point_seam_exception_groups": [
            row["group"]
            for row in records
            if not bool(row["w1a"]["benign_seam_quality_pass"])
        ],
        "layers": list(LAYERS),
        "token_shape_per_view": [3, 15, 896],
        "token_dtype": "float32",
        "assets": records,
        "elapsed_wall_seconds": float(time.perf_counter() - started),
        "code_sha256": {
            "runner": sha256_file(Path(__file__)),
            "materials": sha256_file(HERE / "w2q_materials.py"),
            "w1a_builder": sha256_file(W0_DIR / "w1_probes.py"),
            "w1bp_builder": sha256_file(HERE.parent / "S6_E1" / "e1_probes.py"),
        },
        "label_preservation_verified": all(
            bool(row["w1a"]["labels_retained"])
            and (
                not row["w1bp_primary"]
                or bool(row["w1bp"]["labels_retained"])
                and bool(row["w1bp"]["benign_seam_quality_pass"])
            )
            for row in records
        ),
    }
    if complete and (
        payload["w1bp_primary_encoded"] != 13
        or not payload["label_preservation_verified"]
    ):
        raise RuntimeError("full W2-Q benign/intervention materials failed their contracts")
    _write_json(receipt_path, payload)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool-manifest", type=Path, required=True)
    parser.add_argument("--materials", type=Path, required=True)
    parser.add_argument("--w1bp-precount", type=Path, required=True)
    parser.add_argument("--lab", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--max-groups", type=int)
    parser.add_argument("--wait-for-gpu-slot", action="store_true")
    args = parser.parse_args()

    if str(W2R_DIR) not in sys.path:
        sys.path.insert(0, str(W2R_DIR))
    ledger = Path(
        os.environ.get(
            "S4LAB_LEDGER",
            str(Path.home() / "core2612/S4_LEDGER/stage4_ledger.jsonl"),
        )
    )
    run_id = f"S6_W2Q_materials_pid-{os.getpid()}_{time.time_ns()}"
    lock_dir = None
    try:
        from w2r_resources import acquire_shared_gpu_slot, release_shared_gpu_slot

        lock_dir, reservation = acquire_shared_gpu_slot(
            ledger,
            run_id=run_id,
            requested_fraction=GPU_FRACTION,
            wait=args.wait_for_gpu_slot,
        )
        print("W2Q_GPU_RESERVATION=" + json.dumps(reservation, sort_keys=True), flush=True)
        result = build_assets(
            pool_manifest=args.pool_manifest,
            materials_path=args.materials,
            precount_path=args.w1bp_precount,
            lab_path=args.lab,
            data_dir=args.data_dir,
            cache_dir=args.cache_dir,
            output_root=args.output_root,
            receipt_path=args.receipt,
            max_groups=args.max_groups,
        )
        print(json.dumps({key: value for key, value in result.items() if key != "assets"}, indent=2))
    finally:
        if lock_dir is not None:
            release_shared_gpu_slot(lock_dir, run_id=run_id)


if __name__ == "__main__":
    main()
