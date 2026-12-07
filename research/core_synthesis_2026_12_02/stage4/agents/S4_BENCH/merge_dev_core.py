#!/usr/bin/env python3
"""Validate a complete or UCR-only reduced DEV-core run without reading labels."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from prepare_dev_core import CORE_SCORE_KEYS, CPU_SCORE_KEYS, file_sha256, views_for_length


def merge(
    plan_path: Path,
    manifest_path: Path,
    gpu_output_dir: Path,
    campaign_dir: Path,
    output_path: Path,
    scope: str,
) -> dict:
    if scope not in {"all", "ucr"}:
        raise ValueError(f"unsupported dev_core scope {scope!r}")
    plan = json.loads(plan_path.read_text())
    if plan.get("schema") != "stage4-dev-core-plan-v1":
        raise ValueError("unexpected dev_core execution plan schema")
    if file_sha256(manifest_path) != plan["manifest_sha256"]:
        raise ValueError("DEV manifest hash differs from prepared core plan")
    frozen_path = Path(plan["frozen_plan"])
    frozen = json.loads(frozen_path.read_text())
    if file_sha256(frozen_path) != plan["frozen_plan_sha256"]:
        raise ValueError("frozen DEV plan hash differs from prepared core plan")
    phase = next(
        (item for item in frozen["phases"]
         if item.get("phase_id") == "ucr_and_tsb_eva"),
        None,
    )
    if phase is None:
        raise ValueError("frozen plan lacks the UCR + Eva phase")
    all_unique = [
        sid for shard in phase["shards"] for sid in shard["series_ids"]
    ]
    alias_ids = list(phase["raw_sha_alias_ids"])
    if scope == "ucr":
        scored_ids = [sid for sid in all_unique if sid.startswith("UCR2021::")]
        logical_ids = scored_ids
        expected_alias_ids = []
    else:
        scored_ids = all_unique
        logical_ids = all_unique + alias_ids
        expected_alias_ids = alias_ids
    if scope == "ucr" and len(scored_ids) != 250:
        raise ValueError(f"UCR scope has {len(scored_ids)} IDs rather than 250")
    if scope == "all" and (
        len(scored_ids) != 531 or len(alias_ids) != 69 or len(logical_ids) != 600
    ):
        raise ValueError("frozen UCR+Eva scope is not 531 unique + 69 aliases")

    source = pd.read_csv(
        manifest_path,
        usecols=["id", "dataset", "T", "source_file", "sha256", "z_sha256",
                 "ucr_archive_match", "ucr_match_type", "eva_member"],
    ).set_index("id", drop=False)
    if not set(logical_ids).issubset(source.index):
        raise ValueError("requested IDs are absent from the label-free DEV manifest")
    alias_set = set(expected_alias_ids)
    score_rows = []
    total_forwards = 0
    total_gpu_seconds = 0.0
    profile_counts = Counter()
    for sid in logical_ids:
        row = source.loc[sid]
        key = hashlib.sha256(sid.encode()).hexdigest()[:24]
        artifact = gpu_output_dir / key / "vit4ts.npz"
        if not artifact.is_file():
            raise FileNotFoundError(f"missing GPU artifact for {sid}")
        with np.load(artifact, allow_pickle=False) as archive:
            meta = json.loads(str(archive["meta_json"].item()))
            scores = {
                name: np.asarray(archive[name])
                for name in CORE_SCORE_KEYS if name in archive.files
            }
        missing = CORE_SCORE_KEYS.difference(scores)
        if missing:
            raise ValueError(f"{sid}: missing dev_core scores {sorted(missing)}")
        if any(
            value.shape != (int(row["T"]),) or not np.isfinite(value).all()
            for value in scores.values()
        ):
            raise ValueError(f"{sid}: invalid core score shape or nonfinite values")
        if (
            meta.get("id") != sid
            or meta.get("raw_sha256") != str(row["sha256"])
            or meta.get("z_sha256") != str(row["z_sha256"])
        ):
            raise ValueError(f"{sid}: GPU artifact provenance does not match input")
        profile = meta.get("arm_profile")
        if profile not in {"all_plus_rarity", "dev_core"}:
            raise ValueError(f"{sid}: unexpected GPU profile {profile!r}")
        if any(meta.get(name) is True for name in (
            "labels_read", "sealed_paths_read", "metrics_computed",
        )):
            raise ValueError(f"{sid}: GPU artifact is not label/metric-free")
        n = views_for_length(int(row["T"]))
        refs = np.asarray(meta["render_settings"]["reference_ids"], dtype=np.int64)
        expected_refs = (
            np.arange(n, dtype=np.int64)
            if n <= 1500
            else np.unique(np.linspace(0, n - 1, 1500, dtype=np.int64))
        )
        if not np.array_equal(refs, expected_refs):
            raise ValueError(f"{sid}: reference IDs differ from the frozen rule")
        is_alias = sid in alias_set
        if is_alias:
            allowed_sources = {
                item for item in str(row["ucr_archive_match"]).split("|") if item
            }
            alias = meta.get("score_alias", {})
            if (
                row["ucr_match_type"] != "raw_sha256"
                or alias.get("match_type") != "raw_sha256"
                or alias.get("source_id") not in allowed_sources
                or int(meta.get("forward_count", -1)) != 0
                or int(alias.get("alias_forward_count", -1)) != 0
            ):
                raise ValueError(f"{sid}: invalid raw-SHA alias provenance")
            forwards = 0
            gpu_seconds = 0.0
            status = "aliased"
        else:
            forwards = int(meta.get("forward_count", -1))
            gpu_seconds = float(meta.get("gpu_seconds", -1))
            if forwards != n or gpu_seconds < 0:
                raise ValueError(f"{sid}: invalid forward/time provenance")
            total_forwards += forwards
            total_gpu_seconds += gpu_seconds
            status = "ok"
        profile_counts[profile] += 1
        score_rows.append({
            "id": sid,
            "dataset": str(row["dataset"]),
            "status": status,
            "arm_profile": profile,
            "forward_count": forwards,
            "gpu_seconds": gpu_seconds,
            "path": str(artifact),
            "output_sha256": file_sha256(artifact),
            "source_id": meta.get("score_alias", {}).get("source_id"),
        })

    cpu_rows = []
    cpu_root = campaign_dir / "baselines"
    for sid in logical_ids:
        row = source.loc[sid]
        key = hashlib.sha256(sid.encode()).hexdigest()[:24]
        artifact = cpu_root / f"{key}.npz"
        if not artifact.is_file():
            raise FileNotFoundError(f"missing CPU baseline artifact for {sid}")
        with np.load(artifact, allow_pickle=False) as archive:
            meta = json.loads(str(archive["meta_json"].item()))
            scores = {
                name: np.asarray(archive[name])
                for name in CPU_SCORE_KEYS if name in archive.files
            }
        if set(scores) != CPU_SCORE_KEYS:
            raise ValueError(f"{sid}: missing requested CPU baseline methods")
        if (
            meta.get("id") != sid
            or meta.get("raw_sha256") != str(row["sha256"])
        ):
            raise ValueError(f"{sid}: CPU baseline provenance differs from input")
        if any(
            value.shape != (int(row["T"]),) or not np.isfinite(value).all()
            for value in scores.values()
        ):
            raise ValueError(f"{sid}: invalid CPU baseline scores")
        if any(meta.get(name) is True for name in (
            "labels_read", "sealed_paths_read", "metrics_computed",
        )):
            raise ValueError(f"{sid}: CPU baseline is not label/metric-free")
        cpu_rows.append({
            "id": sid,
            "path": str(artifact),
            "output_sha256": file_sha256(artifact),
            "methods": sorted(CPU_SCORE_KEYS),
            "reused": artifact.is_symlink()
                and not str(artifact.resolve()).startswith(str((campaign_dir / "cpu_workers").resolve())),
        })

    datasets = Counter(str(source.loc[sid, "dataset"]) for sid in logical_ids)
    expected_datasets = (
        {"UCR-Archive-2021": 250}
        if scope == "ucr"
        else {"UCR-Archive-2021": 250, "TSB-AD-U": 350}
    )
    if dict(datasets) != expected_datasets:
        raise ValueError(f"unexpected dataset counts for {scope}: {dict(datasets)}")
    result = {
        "schema": "stage4-dev-core-manifest-v1",
        "status": "complete",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": scope,
        "arm_profile": "dev_core",
        "logical_series_count": len(logical_ids),
        "unique_scored_series_count": len(scored_ids),
        "raw_sha_alias_count": len(expected_alias_ids),
        "dataset_series_counts": dict(datasets),
        "gpu_profile_counts": dict(profile_counts),
        "forward_count": total_forwards,
        "gpu_seconds": total_gpu_seconds,
        "gpu_score_keys": sorted(CORE_SCORE_KEYS),
        "cpu_score_keys": sorted(CPU_SCORE_KEYS),
        "cpu_baseline_series_count": len(cpu_rows),
        "cpu_baseline_reused_count": sum(row["reused"] for row in cpu_rows),
        "series": score_rows,
        "cpu_baselines": cpu_rows,
        "plan_sha256": file_sha256(plan_path),
        "manifest_sha256": file_sha256(manifest_path),
        "labels_read": False,
        "sealed_paths_read": False,
        "metrics_computed": False,
    }
    output_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--gpu-output-dir", type=Path, required=True)
    parser.add_argument("--campaign-dir", type=Path, required=True)
    parser.add_argument("--scope", choices=("all", "ucr"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = merge(
        args.plan.expanduser().resolve(strict=True),
        args.manifest.expanduser().resolve(strict=True),
        args.gpu_output_dir.expanduser().resolve(strict=True),
        args.campaign_dir.expanduser().resolve(strict=True),
        args.out.expanduser().resolve(),
        args.scope,
    )
    print(json.dumps({
        "status": result["status"],
        "scope": result["scope"],
        "logical_series": result["logical_series_count"],
        "unique_scored_series": result["unique_scored_series_count"],
        "raw_sha_aliases": result["raw_sha_alias_count"],
        "forwards": result["forward_count"],
        "gpu_seconds": result["gpu_seconds"],
        "cpu_baseline_series": result["cpu_baseline_series_count"],
        "labels_read": False,
        "metrics_computed": False,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
