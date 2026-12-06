#!/usr/bin/env python3
"""Combine completed label-free confirmation shards into one run manifest."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def combine(shard_paths: list[Path], dry_run_path: Path, output_path: Path) -> dict:
    shards = [json.loads(path.read_text()) for path in shard_paths]
    if not shards:
        raise ValueError("at least one shard manifest is required")
    if any(shard.get("execution", {}).get("status") != "complete" for shard in shards):
        raise RuntimeError("cannot combine incomplete confirmation shards")
    dry_run = json.loads(dry_run_path.read_text())

    entries: dict[str, dict] = {}
    for shard in shards:
        for item in shard["series"]:
            sid = item["series_id"]
            if sid in entries:
                raise ValueError(f"duplicate series across shards: {sid}")
            entries[sid] = item
    expected = {item["series_id"] for item in dry_run["series"]}
    if set(entries) != expected:
        raise ValueError(
            f"shard coverage mismatch: missing={sorted(expected-set(entries))}, "
            f"extra={sorted(set(entries)-expected)}"
        )

    hashes = [shard["code_components_sha256"] for shard in shards]
    if any(value != hashes[0] for value in hashes[1:]):
        raise ValueError("confirmation shard code hashes differ")
    weights = {shard["weights_sha256"] for shard in shards}
    if len(weights) != 1:
        raise ValueError("confirmation shard checkpoint hashes differ")

    series = [entries[item["series_id"]] for item in dry_run["series"]]
    forward_count = sum(
        int(item.get("vit4ts", {}).get("n_forward", 0))
        for item in series
    )
    gpu_seconds = sum(
        float(item.get("vit4ts", {}).get("gpu_seconds", 0.0) or 0.0)
        for item in series
    )
    counts = Counter(item["dataset"] for item in series)
    baseline_failures = [
        {
            "series_id": item["series_id"],
            "status": item.get("cpu_baselines", {}).get("status"),
            "failed_methods": item.get("cpu_baselines", {}).get("failed", {}),
            "error": item.get("cpu_baselines", {}).get("error"),
        }
        for item in series
        if (
            item.get("cpu_baselines", {}).get("status") != "ok"
            or item.get("cpu_baselines", {}).get("failed")
        )
    ]
    manifest = dict(shards[0])
    manifest.update({
        "combined_shards": [str(path) for path in shard_paths],
        "series": series,
        "excluded_series": dry_run.get("excluded_series", []),
        "excluded_count": int(dry_run.get("excluded_count", 0)),
        "total_series": len(series),
        "planned_image_forwards": int(dry_run["planned_image_forwards"]),
        "output_paths": {
            "shards": [str(path.parent) for path in shard_paths],
            "manifest": str(output_path),
        },
        "execution": {
            "status": "complete",
            "shard_count": len(shards),
            "dataset_series_counts": dict(counts),
            "actual_image_forwards": forward_count,
            "gpu_seconds_sum": gpu_seconds,
            "cpu_baseline_failure_count": len(baseline_failures),
            "cpu_baseline_failures": baseline_failures,
            "metrics_computed": False,
            "labels_read": False,
            "sealed_paths_read": False,
            "scoring_blocks": [
                shard["execution"]["scoring_blocks"] for shard in shards
            ],
            "gpu_runtime_policies": [
                {
                    "name": shard["execution"].get("name"),
                    "memory_fraction": shard["execution"].get("memory_fraction"),
                    "host_available_gib": shard["execution"].get("host_available_gib"),
                    "total_gpu_processes_before_start": shard["execution"].get(
                        "total_gpu_processes_before_start"
                    ),
                }
                for shard in shards
            ],
        },
    })
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", type=Path, nargs="+", required=True)
    parser.add_argument("--dry-run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = combine(args.shard, args.dry_run, args.out)
    print(json.dumps({
        "manifest": str(args.out),
        "series": result["total_series"],
        "excluded": result["excluded_count"],
        "forwards": result["execution"]["actual_image_forwards"],
        "gpu_seconds": result["execution"]["gpu_seconds_sum"],
        "metrics_computed": False,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
