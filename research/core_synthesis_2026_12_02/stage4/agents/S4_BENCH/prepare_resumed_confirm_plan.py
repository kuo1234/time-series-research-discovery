#!/usr/bin/env python3
"""Partition only unfinished label-free confirmation work for a safe resume."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


def _read(path: Path) -> dict:
    return json.loads(path.read_text())


def _partition(rows: list[dict], count: int, weight, key: str) -> list[dict]:
    bins = [
        {key: f"{i:02d}", "series_ids": [], "estimated_weight": 0.0}
        for i in range(count)
    ]
    for row in sorted(
        rows,
        key=lambda item: (-weight(item), item["series_id"]),
    ):
        target = min(
            bins,
            key=lambda item: (
                item["estimated_weight"],
                len(item["series_ids"]),
                item[key],
            ),
        )
        target["series_ids"].append(row["series_id"])
        target["estimated_weight"] += weight(row)
    return bins


def prepare(
    snapshot_path: Path,
    dry_run_path: Path,
    output_root: Path,
    *,
    gpu_workers: int = 4,
    cpu_workers: int = 6,
    cpu_threads: int = 2,
    dev_forwards: int = 630_493,
    forward_cap: int = 1_200_000,
) -> dict:
    snapshot = _read(snapshot_path)
    dry_run = _read(dry_run_path)
    by_id = {row["series_id"]: row for row in dry_run["series"]}
    if len(by_id) != len(dry_run["series"]):
        raise ValueError("duplicate IDs in confirmation dry-run manifest")

    gpu_pending = [by_id[sid] for sid in snapshot["gpu_pending_ids"]]
    cpu_pending = [by_id[sid] for sid in snapshot["cpu_pending_ids"]]
    if len(gpu_pending) != snapshot["gpu_pending_count"]:
        raise ValueError("GPU pending count does not match migration snapshot")
    if len(cpu_pending) != snapshot["cpu_pending_count"]:
        raise ValueError("CPU pending count does not match migration snapshot")
    if gpu_workers < 1 or cpu_workers < 1 or not 1 <= cpu_threads <= 3:
        raise ValueError("invalid GPU/CPU worker or per-worker thread count")
    if cpu_workers * cpu_threads > 16:
        raise ValueError("CPU worker pool exceeds the 16-thread budget")

    gpu_bins = _partition(
        gpu_pending,
        gpu_workers,
        lambda row: int(row["n_views"]),
        "shard_id",
    )
    for item in gpu_bins:
        item["planned_forwards"] = int(item.pop("estimated_weight"))
        item["series_count"] = len(item["series_ids"])
    cpu_bins = _partition(
        cpu_pending,
        cpu_workers,
        lambda row: float(int(row["length"]) ** 1.5),
        "worker_id",
    )
    for item in cpu_bins:
        item["estimated_cost"] = item.pop("estimated_weight")
        item["series_count"] = len(item["series_ids"])

    ledger = Path.home() / "core2612/S4_LEDGER/stage4_ledger.jsonl"
    # Prefer an explicitly recorded total from the caller's migration snapshot
    # when available; otherwise calculate from the Stage 4 ledger.
    prior_forwards = int(snapshot.get("prior_s4_bench_ledger_forwards", 0))
    if not prior_forwards and ledger.is_file():
        for line in ledger.read_text().splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if (
                event.get("agent") == "S4_BENCH"
                and event.get("status") in {"ok", "failed"}
            ):
                prior_forwards += int(event.get("n_forward", 0))

    pending_forwards = sum(item["planned_forwards"] for item in gpu_bins)
    cumulative_bound = prior_forwards + pending_forwards + dev_forwards
    if cumulative_bound > forward_cap:
        raise ValueError(
            f"cumulative confirmation+DEV forwards {cumulative_bound} "
            f"exceed authorized cap {forward_cap}"
        )
    if output_root.exists():
        unexpected = [
            path.name for path in output_root.iterdir()
            if path.name not in {"gpu_ids", "cpu_ids"}
        ]
        if unexpected:
            raise FileExistsError(
                f"refusing to reuse nonempty resume output root: {unexpected}"
            )
    output_root.mkdir(parents=True, exist_ok=True)
    gpu_id_dir = output_root / "gpu_ids"
    cpu_id_dir = output_root / "cpu_ids"
    gpu_id_dir.mkdir(exist_ok=True)
    cpu_id_dir.mkdir(exist_ok=True)
    for item in gpu_bins:
        path = gpu_id_dir / f"shard_{item['shard_id']}.txt"
        path.write_text("\n".join(item["series_ids"]) + "\n")
    for item in cpu_bins:
        path = cpu_id_dir / f"worker_{item['worker_id']}.txt"
        path.write_text("\n".join(item["series_ids"]) + "\n")

    plan = {
        "schema": "stage4-confirm-resume-plan-v2",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "preserved_output_root": str(snapshot_path.parent),
        "dry_run_manifest": str(dry_run_path),
        "migration_snapshot": str(snapshot_path),
        "migration_snapshot_sha256": hashlib.sha256(
            snapshot_path.read_bytes()
        ).hexdigest(),
        "expected_series": snapshot["expected_series"],
        "preserved_gpu_complete": snapshot["gpu_complete_count"],
        "preserved_cpu_complete": snapshot["cpu_complete_count"],
        "gpu_pending_series": len(gpu_pending),
        "cpu_pending_series": len(cpu_pending),
        "gpu_shards": gpu_bins,
        "cpu_workers": cpu_bins,
        "gpu_pending_forwards": pending_forwards,
        "prior_s4_bench_ledger_forwards": prior_forwards,
        "planned_dev_forwards": dev_forwards,
        "cumulative_forward_upper_bound": cumulative_bound,
        "forward_cap": forward_cap,
        "gpu_runner_threads": {
            "OMP_NUM_THREADS": 1,
            "MKL_NUM_THREADS": 1,
            "OPENBLAS_NUM_THREADS": 1,
            "NUMBA_NUM_THREADS": 1,
        },
        "cpu_worker_count": cpu_workers,
        "cpu_worker_threads_each": cpu_threads,
        "cpu_worker_total_threads": cpu_workers * cpu_threads,
        "labels_read": False,
        "sealed_paths_read": False,
        "metrics_computed": False,
    }
    plan_path = output_root / "resume_plan.json"
    plan_path.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
    return plan


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--dry-run", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--gpu-workers", type=int, default=4)
    parser.add_argument("--cpu-workers", type=int, default=6)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--dev-forwards", type=int, default=630_493)
    parser.add_argument("--forward-cap", type=int, default=1_200_000)
    args = parser.parse_args()
    plan = prepare(
        args.snapshot.expanduser().resolve(strict=True),
        args.dry_run.expanduser().resolve(strict=True),
        args.out_dir.expanduser().resolve(),
        gpu_workers=args.gpu_workers,
        cpu_workers=args.cpu_workers,
        cpu_threads=args.cpu_threads,
        dev_forwards=args.dev_forwards,
        forward_cap=args.forward_cap,
    )
    print(json.dumps({
        "out_dir": str(args.out_dir),
        "gpu_shards": [
            {
                "id": item["shard_id"],
                "series": item["series_count"],
                "forwards": item["planned_forwards"],
            }
            for item in plan["gpu_shards"]
        ],
        "cpu_workers": [
            {"id": item["worker_id"], "series": item["series_count"]}
            for item in plan["cpu_workers"]
        ],
        "prior_forwards": plan["prior_s4_bench_ledger_forwards"],
        "cumulative_upper_bound": plan["cumulative_forward_upper_bound"],
        "forward_cap": plan["forward_cap"],
    }, sort_keys=True))


if __name__ == "__main__":
    main()
