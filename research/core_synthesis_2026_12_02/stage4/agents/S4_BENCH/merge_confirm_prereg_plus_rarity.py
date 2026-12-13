#!/usr/bin/env python3
"""Validate and combine the four label-free rarity confirmation shards."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parent))


def _read(path: Path) -> dict:
    return json.loads(path.read_text())


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def merge(dry_run_path: Path, plan_path: Path, out_dir: Path, output_path: Path) -> dict:
    dry = _read(dry_run_path)
    plan = _read(plan_path)
    if plan.get("arm_profile") != "prereg_plus_rarity":
        raise ValueError("execution plan is not for prereg_plus_rarity")
    if plan.get("dry_run_manifest_sha256") != _sha256(dry_run_path):
        raise ValueError("dry-run manifest changed after planning")
    if dry.get("total_series") != 131:
        raise ValueError("expected 131 executable confirmation series")

    expected_rows = {row["series_id"]: row for row in dry["series"]}
    if set(expected_rows) != {
        sid for shard in plan["gpu_shards"] for sid in shard["series_ids"]
    }:
        raise ValueError("GPU shard plan does not cover the dry-run IDs exactly")
    if set(expected_rows) != {
        sid for worker in plan["cpu_workers"] for sid in worker["series_ids"]
    }:
        raise ValueError("CPU worker plan does not cover the dry-run IDs exactly")

    # Read the shard manifests and require exactly one execution row per series.
    gpu_rows = {}
    shard_manifests = []
    for shard in plan["gpu_shards"]:
        shard_id = shard["shard_id"]
        path = out_dir / f"gpu_shard_{shard_id}" / "confirm_run_manifest.json"
        manifest = _read(path)
        shard_manifests.append(str(path))
        if manifest.get("vit4ts", {}).get("arm_profile") != "prereg_plus_rarity":
            raise ValueError(f"{path}: wrong arm profile")
        if manifest.get("weights_sha256") != dry.get("weights_sha256"):
            raise ValueError(f"{path}: weight hash differs from dry-run")
        for row in manifest.get("series", []):
            sid = row["series_id"]
            if sid in gpu_rows:
                raise ValueError(f"duplicate GPU result row: {sid}")
            gpu_rows[sid] = row
    if set(gpu_rows) != set(expected_rows):
        raise ValueError(
            f"GPU manifests cover {len(gpu_rows)}/{len(expected_rows)} IDs"
        )

    import s4_confirm_run as confirm

    if confirm.vit.RARITY_FRACTIONS != (0.05, 0.10, 0.30):
        raise ValueError("unexpected rarity fractions in runtime code")
    expected_score_keys = {
        f"score_{arm}" + ("" if readout == "LMP" else "_PONLY")
        for arm, readouts in confirm.PREREG_PLUS_RARITY_ARM_READOUTS.items()
        for readout in readouts
    }

    completed = []
    missing_gpu = []
    actual_forwards = 0
    gpu_seconds_sum = 0.0
    code_hashes = set()
    weights_hashes = set()
    input_hashes = {}
    for sid, item in expected_rows.items():
        key = hashlib.sha256(sid.encode()).hexdigest()[:24]
        candidates = sorted(
            out_dir.glob(f"gpu_shard_*/vit4ts/{key}/vit4ts.npz")
        )
        if len(candidates) != 1:
            missing_gpu.append(sid)
            continue
        artifact = candidates[0]
        row = gpu_rows[sid]
        try:
            with np.load(artifact, allow_pickle=False) as archive:
                meta = json.loads(str(archive["meta_json"].item()))
                score_keys = {
                    name for name in archive.files if name.startswith("score_")
                }
                if (
                    meta.get("id") != sid
                    or meta.get("raw_sha256") != item["raw_values_sha256_le_f64"]
                    or meta.get("input_file_sha256") != item["input_file_sha256"]
                    or meta.get("arm_profile") != "prereg_plus_rarity"
                    or meta.get("weights_sha256") != dry.get("weights_sha256")
                    or int(meta.get("forward_count", -1)) != int(item["n_views"])
                    or not expected_score_keys.issubset(score_keys)
                    or any(
                        np.asarray(archive[name]).shape != (int(item["length"]),)
                        or not np.isfinite(archive[name]).all()
                        for name in score_keys
                    )
                ):
                    raise ValueError("metadata, score keys, or score arrays invalid")
        except Exception as exc:
            raise RuntimeError(f"invalid GPU artifact {artifact}: {exc}") from exc
        result = row.get("vit4ts", {})
        if row.get("status") != "ok" or result.get("status") != "ok":
            raise RuntimeError(f"runner manifest reports a failed score for {sid}")
        n_forward = int(meta["forward_count"])
        gpu_seconds = float(meta["gpu_seconds"])
        if n_forward != int(item["n_views"]):
            raise ValueError(f"{sid}: forward count differs from dry-run")
        actual_forwards += n_forward
        gpu_seconds_sum += gpu_seconds
        code_hashes.add(str(meta.get("code_sha256")))
        weights_hashes.add(str(meta.get("weights_sha256")))
        input_hashes[sid] = {
            "raw_values_sha256_le_f64": item["raw_values_sha256_le_f64"],
            "input_file_sha256": item["input_file_sha256"],
            "input_npz_sha256": item.get("input_npz_sha256"),
        }
        completed.append({
            **item,
            "status": "ok",
            "vit4ts": {
                "status": "ok",
                "path": str(artifact),
                "output_sha256": _sha256(artifact),
                "n_forward": n_forward,
                "gpu_seconds": gpu_seconds,
                "code_sha256": meta.get("code_sha256"),
                "weights_sha256": meta.get("weights_sha256"),
                "arm_profile": meta.get("arm_profile"),
                "score_keys": sorted(score_keys),
            },
        })

    if missing_gpu:
        raise RuntimeError(f"GPU artifacts missing for {len(missing_gpu)} IDs: {missing_gpu[:5]}")
    if actual_forwards != int(dry["planned_image_forwards"]):
        raise ValueError(
            f"actual forwards {actual_forwards} != planned {dry['planned_image_forwards']}"
        )
    if len(code_hashes) != 1 or len(weights_hashes) != 1:
        raise ValueError(f"mixed runner/weight hashes: {code_hashes}, {weights_hashes}")

    cpu_rows = []
    missing_cpu = []
    cpu_code_hashes = set()
    cpu_worker_manifests = []
    cpu_worker_ids = set()
    cpu_failures = []
    for worker in plan["cpu_workers"]:
        worker_id = worker["worker_id"]
        path = out_dir / "cpu_workers" / f"worker_{worker_id}.json"
        run = _read(path)
        cpu_worker_manifests.append(str(path))
        cpu_worker_ids.update(row["id"] for row in run.get("series", []))
        if run.get("status") != "complete":
            raise RuntimeError(f"CPU worker is not complete: {path}")
        if run.get("labels_read") is not False or run.get("sealed_paths_read") is not False:
            raise ValueError(f"{path}: label/sealed provenance flags are unsafe")
        cpu_code_hashes.add(str(run.get("worker_code_sha256")))
    if cpu_worker_ids != set(expected_rows):
        raise ValueError(
            f"CPU worker manifests cover {len(cpu_worker_ids)}/{len(expected_rows)} IDs"
        )

    # Validate each final CPU artifact using the production worker's guard.
    import s4_confirm_cpu_worker as cpu_worker
    for sid, item in expected_rows.items():
        key = hashlib.sha256(sid.encode()).hexdigest()[:24]
        artifact = out_dir / "baselines" / f"{key}.npz"
        entry = type("BaselineItem", (), {
            "series_id": sid,
            "raw_sha256": item["raw_values_sha256_le_f64"],
            "length": int(item["length"]),
            "train_end": item.get("train_end"),
        })()
        try:
            valid = cpu_worker._validated_existing(artifact, entry)
        except RuntimeError as exc:
            missing_cpu.append(sid)
            cpu_rows.append({
                "id": sid, "status": "missing_or_invalid",
                "path": str(artifact), "error": str(exc),
            })
            continue
        if valid is None:
            missing_cpu.append(sid)
            cpu_rows.append({"id": sid, "status": "missing", "path": str(artifact)})
            continue
        with np.load(artifact, allow_pickle=False) as archive:
            meta = json.loads(str(archive["meta_json"].item()))
        cpu_code_hashes.add(str(meta.get("code_sha256")))
        failed = meta.get("failed", {})
        if failed:
            cpu_failures.append({"id": sid, "failed": failed})
        cpu_rows.append({
            "id": sid,
            "status": "ok",
            "path": str(artifact),
            "output_sha256": valid["output_sha256"],
            "method_count": valid["method_count"],
            "failed": failed,
            "code_sha256": meta.get("code_sha256"),
            "reused_symlink": artifact.is_symlink(),
        })
    if missing_cpu:
        raise RuntimeError(f"CPU artifacts missing/invalid for {len(missing_cpu)} IDs")

    counts = Counter(item["dataset"] for item in completed)
    forwards_by_dataset = Counter()
    seconds_by_dataset = defaultdict(float)
    for item in completed:
        forwards_by_dataset[item["dataset"]] += item["vit4ts"]["n_forward"]
        seconds_by_dataset[item["dataset"]] += item["vit4ts"]["gpu_seconds"]

    manifest = dict(dry)
    manifest.update({
        "schema": "stage4-confirm-prereg-plus-rarity-v1",
        "run_mode": "execute",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "execution_authorization": "owner_directed_pre_freeze",
        "output_paths": {
            "run_root": str(out_dir),
            "gpu_shards": [str(out_dir / f"gpu_shard_{s['shard_id']}") for s in plan["gpu_shards"]],
            "cpu_baselines": str(out_dir / "baselines"),
            "manifest": str(output_path),
            "consistency_check": str(out_dir / "prereg_consistency_check.json"),
        },
        "execution": {
            "status": "complete",
            "arm_profile": "prereg_plus_rarity",
            "dataset_series_counts": dict(counts),
            "gpu_scored_series": len(completed),
            "cpu_baseline_scored_series": len(cpu_rows),
            "actual_image_forwards": actual_forwards,
            "planned_image_forwards": int(dry["planned_image_forwards"]),
            "gpu_seconds_sum": gpu_seconds_sum,
            "gpu_forwards_by_dataset": dict(forwards_by_dataset),
            "gpu_seconds_by_dataset": dict(seconds_by_dataset),
            "cpu_method_failure_count": len(cpu_failures),
            "cpu_method_failures": cpu_failures,
            "cpu_baseline_reuse_count": int(plan["reused_cpu_baseline_count"]),
            "cpu_baseline_reuse_plan": str(plan_path),
            "input_sha256_by_series": input_hashes,
            "code_provenance": {
                "runner_bundle_sha256": sorted(code_hashes),
                "cpu_worker_sha256": sorted(cpu_code_hashes),
                "weights_sha256": sorted(weights_hashes),
                "orchestration_sha256": {
                    name: _sha256(Path(__file__).resolve().parent / name)
                    for name in (
                        "prepare_confirm_prereg_plus_rarity.py",
                        "launch_confirm_prereg_plus_rarity.sh",
                        "merge_confirm_prereg_plus_rarity.py",
                        "compare_confirm_prereg_plus_rarity.py",
                    )
                },
                "shard_manifests": shard_manifests,
                "cpu_worker_manifests": cpu_worker_manifests,
                "execution_plan_sha256": _sha256(plan_path),
            },
            "metrics_computed": False,
            "labels_read": False,
            "sealed_paths_read": False,
            "consistency_check_status": "pending",
        },
        "series": completed,
        "cpu_baselines": cpu_rows,
    })
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    temporary.replace(output_path)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    manifest = merge(
        args.dry_run.expanduser().resolve(strict=True),
        args.plan.expanduser().resolve(strict=True),
        args.out_dir.expanduser().resolve(strict=True),
        args.out.expanduser().resolve(),
    )
    print(json.dumps({
        "manifest": str(args.out),
        "status": manifest["execution"]["status"],
        "dataset_series_counts": manifest["execution"]["dataset_series_counts"],
        "forwards": manifest["execution"]["actual_image_forwards"],
        "gpu_seconds": manifest["execution"]["gpu_seconds_sum"],
        "metrics_computed": False,
        "labels_read": False,
        "sealed_paths_read": False,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
