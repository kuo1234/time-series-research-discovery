#!/usr/bin/env python3
"""Merge preserved and resumed label-free confirmation artifacts."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np


PREREG_SCORE_KEYS = {
    "score_ORIG", "score_ORIG_PONLY",
    "score_FIXED", "score_FIXED_PONLY",
    "score_AP_k3_ovl", "score_AP_k3_ovl_PONLY",
    "score_AP_k3_ovl_PCW", "score_AP_k3_ovl_PCW_PONLY",
    "score_AP_k3_ovl_W_PONLY", "score_AP_k3_ovl_PC_PONLY",
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def _paths_with_id(root: Path, sid: str, *, baseline: bool) -> list[Path]:
    key = hashlib.sha256(sid.encode()).hexdigest()[:24]
    if baseline:
        return sorted(root.glob(f"shard_*/baselines/{key}.npz")) + sorted(
            root.glob(f"cpu_workers/baselines/{key}.npz")
        )
    return sorted(root.glob(f"shard_*/vit4ts/{key}/vit4ts.npz")) + sorted(
        root.glob(f"gpu_shard_*/vit4ts/{key}/vit4ts.npz")
    )


def _valid_vit(path: Path, item: dict) -> tuple[dict, dict] | None:
    try:
        with np.load(path, allow_pickle=False) as archive:
            meta = json.loads(str(archive["meta_json"].item()))
            keys = {key for key in archive.files if key.startswith("score_")}
            if (
                meta.get("id") != item["series_id"]
                or meta.get("raw_sha256") != item["raw_values_sha256_le_f64"]
                or meta.get("input_file_sha256") != item["input_file_sha256"]
                or int(meta.get("forward_count", -1)) != int(item["n_views"])
                or meta.get("arm_profile") != "prereg"
                or not PREREG_SCORE_KEYS.issubset(keys)
                or any(not np.isfinite(archive[key]).all() for key in keys)
            ):
                return None
    except Exception:
        return None
    result = {
        "id": item["series_id"],
        "status": "ok",
        "path": str(path),
        "output_sha256": _sha256(path),
        "n_forward": int(meta["forward_count"]),
        "n_views": int(meta["forward_count"]),
        "gpu_seconds": float(meta["gpu_seconds"]),
        "cuda_peak_allocated_bytes": meta.get("cuda_peak_allocated_bytes"),
        "cuda_peak_reserved_bytes": meta.get("cuda_peak_reserved_bytes"),
        "approximation_error": meta.get("approximation_error"),
        "code_sha256": meta.get("code_sha256"),
        "weights_sha256": meta.get("weights_sha256"),
        "scoring_matmul": meta.get("scoring_matmul"),
        "recovered_from_artifact": True,
    }
    return result, meta


def _valid_baseline(path: Path, item: dict) -> tuple[dict, dict] | None:
    try:
        with np.load(path, allow_pickle=False) as archive:
            meta = json.loads(str(archive["meta_json"].item()))
            keys = {key for key in archive.files if key.startswith("score_")}
            if (
                meta.get("id") != item["series_id"]
                or meta.get("raw_sha256") != item["raw_values_sha256_le_f64"]
                or not keys
                or any(
                    np.asarray(archive[key]).shape != (int(item["length"]),)
                    or not np.isfinite(archive[key]).all()
                    for key in keys
                )
            ):
                return None
    except Exception:
        return None
    result = {
        "id": item["series_id"],
        "status": "ok",
        "path": str(path),
        "output_sha256": _sha256(path),
        "method_count": len(keys),
        "failed": meta.get("failed", {}),
        "code_sha256": meta.get("code_sha256"),
        "recovered_from_artifact": True,
    }
    return result, meta


def merge(
    dry_run_path: Path,
    preserved_root: Path,
    resumed_root: Path,
    output_path: Path,
) -> dict:
    dry_run = _read_json(dry_run_path)
    initial_manifests = sorted(preserved_root.glob("shard_*/confirm_run_manifest.json"))
    resumed_manifests = sorted(resumed_root.glob("gpu_shard_*/confirm_run_manifest.json"))
    cpu_manifests = sorted(resumed_root.glob("cpu_workers/worker_*.json"))
    initial = [_read_json(path) for path in initial_manifests]
    resumed = [_read_json(path) for path in resumed_manifests]
    cpu_runs = [_read_json(path) for path in cpu_manifests]

    initial_rows = {
        row["series_id"]: row
        for run in initial for row in run.get("series", [])
    }
    resumed_rows = {
        row["series_id"]: row
        for run in resumed for row in run.get("series", [])
    }
    cpu_rows = {
        row["id"]: row
        for run in cpu_runs for row in run.get("series", [])
    }

    series = []
    recovered_gpu_ids = []
    recovered_cpu_ids = []
    missing_gpu = []
    missing_cpu = []
    preserved_gpu_ids = []
    resumed_gpu_ids = []
    gpu_code_hashes = set()
    weight_hashes = set()
    cpu_code_hashes = set()
    for source in dry_run["series"]:
        item = dict(source)
        sid = item["series_id"]
        old_row = initial_rows.get(sid, {})
        new_row = resumed_rows.get(sid, {})
        candidates = []
        for row in (old_row, new_row):
            value = row.get("vit4ts", {})
            if value.get("path"):
                candidates.append(Path(value["path"]))
        candidates.extend(_paths_with_id(preserved_root, sid, baseline=False))
        candidates.extend(_paths_with_id(resumed_root, sid, baseline=False))
        vit_result = None
        vit_meta = None
        recovered_from_resumed = False
        for candidate in dict.fromkeys(candidates):
            if candidate.is_file():
                checked = _valid_vit(candidate, item)
                if checked is not None:
                    vit_result, vit_meta = checked
                    recovered_from_resumed = (
                        resumed_root in candidate.parents
                    )
                    break
        if vit_result is None:
            missing_gpu.append(sid)
        else:
            recovered_gpu_ids.append(sid)
            if recovered_from_resumed:
                resumed_gpu_ids.append(sid)
            else:
                preserved_gpu_ids.append(sid)
            gpu_code_hashes.add(str(vit_meta.get("code_sha256")))
            weight_hashes.add(str(vit_meta.get("weights_sha256")))
        item["vit4ts"] = vit_result or {
            "id": sid, "status": "missing",
            "error": "no valid prereg score artifact found in preserved/resumed outputs",
        }

        baseline_candidates = []
        for row in (old_row, new_row):
            value = row.get("cpu_baselines", {})
            if value.get("path"):
                baseline_candidates.append(Path(value["path"]))
        worker_row = cpu_rows.get(sid, {})
        if worker_row.get("path"):
            baseline_candidates.append(Path(worker_row["path"]))
        baseline_candidates.extend(_paths_with_id(preserved_root, sid, baseline=True))
        baseline_candidates.extend(_paths_with_id(resumed_root, sid, baseline=True))
        cpu_result = None
        cpu_meta = None
        for candidate in dict.fromkeys(baseline_candidates):
            if candidate.is_file():
                checked = _valid_baseline(candidate, item)
                if checked is not None:
                    cpu_result, cpu_meta = checked
                    break
        if cpu_result is None:
            missing_cpu.append(sid)
            if worker_row.get("status") == "failed":
                cpu_result = worker_row
            else:
                cpu_result = {
                    "id": sid, "status": "missing",
                    "error": "no valid CPU baseline artifact found",
                }
        else:
            recovered_cpu_ids.append(sid)
            cpu_code_hashes.add(str(cpu_meta.get("code_sha256")))
            recorded_cpu = old_row.get("cpu_baselines") or worker_row
            if recorded_cpu.get("cpu_seconds") is not None:
                cpu_result["cpu_seconds"] = float(recorded_cpu["cpu_seconds"])
        item["cpu_baselines"] = cpu_result
        item["status"] = (
            "ok" if vit_result is not None
            else "failed"
        )
        series.append(item)

    counts = Counter(item["dataset"] for item in series)
    total_forwards = sum(
        int(item.get("vit4ts", {}).get("n_forward", 0) or 0)
        for item in series
    )
    total_gpu_seconds = sum(
        float(item.get("vit4ts", {}).get("gpu_seconds", 0.0) or 0.0)
        for item in series
    )
    cpu_failures = [
        item["series_id"] for item in series
        if item.get("cpu_baselines", {}).get("status") != "ok"
        or item.get("cpu_baselines", {}).get("failed")
    ]
    manifest = dict(dry_run)
    manifest.update({
        "run_mode": "execute",
        "series": series,
        "output_paths": {
            "preserved_run": str(preserved_root),
            "resumed_run": str(resumed_root),
            "manifest": str(output_path),
        },
        "execution": {
            "status": (
                "complete" if not missing_gpu and not missing_cpu
                else "incomplete"
            ),
            "dataset_series_counts": dict(counts),
            "gpu_scored_series": len(recovered_gpu_ids),
            "gpu_missing_series": missing_gpu,
            "cpu_baseline_scored_series": len(recovered_cpu_ids),
            "cpu_baseline_missing_series": missing_cpu,
            "cpu_baseline_failure_count": len(cpu_failures),
            "cpu_baseline_failures": cpu_failures,
            "actual_image_forwards": total_forwards,
            "planned_image_forwards": int(dry_run["planned_image_forwards"]),
            "gpu_seconds_sum": total_gpu_seconds,
            "preserved_score_count": len(preserved_gpu_ids),
            "resumed_score_count": len(resumed_gpu_ids),
            "preserved_score_ids": preserved_gpu_ids,
            "resumed_score_ids": resumed_gpu_ids,
            "metrics_computed": False,
            "labels_read": False,
            "sealed_paths_read": False,
            "cumulative_forward_cap": dry_run.get("cumulative_forward_cap"),
            "forward_cap_authorization": dry_run.get(
                "forward_cap_authorization"
            ),
            "code_provenance": {
                "initial_code_bundles": sorted({
                    str(run.get("code_bundle_sha256")) for run in initial
                }),
                "resumed_code_bundles": sorted({
                    str(run.get("code_bundle_sha256")) for run in resumed
                }),
                "gpu_artifact_code_sha256": sorted(gpu_code_hashes),
                "cpu_artifact_code_sha256": sorted(cpu_code_hashes),
                "weights_sha256": sorted(weight_hashes),
                "initial_manifests": [str(path) for path in initial_manifests],
                "resumed_manifests": [str(path) for path in resumed_manifests],
                "cpu_worker_manifests": [str(path) for path in cpu_manifests],
            },
        },
    })
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n"
    )
    temporary.replace(output_path)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", type=Path, required=True)
    parser.add_argument("--preserved-root", type=Path, required=True)
    parser.add_argument("--resumed-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = merge(
        args.dry_run.expanduser().resolve(strict=True),
        args.preserved_root.expanduser().resolve(strict=True),
        args.resumed_root.expanduser().resolve(),
        args.out.expanduser().resolve(),
    )
    execution = result["execution"]
    print(json.dumps({
        "manifest": str(args.out),
        "status": execution["status"],
        "series": result["total_series"],
        "gpu_scored": execution["gpu_scored_series"],
        "cpu_scored": execution["cpu_baseline_scored_series"],
        "forwards": execution["actual_image_forwards"],
        "gpu_seconds": execution["gpu_seconds_sum"],
        "metrics_computed": False,
    }, sort_keys=True))
    if execution["status"] != "complete":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
