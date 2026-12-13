#!/usr/bin/env python3
"""Plan the full rarity confirmation run and link validated old CPU outputs."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace


def _read(path: Path) -> dict:
    return json.loads(path.read_text())


def _partition(rows: list[dict], count: int, weight, name: str) -> list[dict]:
    bins = [
        {name: f"{i:02d}", "series_ids": [], "estimated_weight": 0.0}
        for i in range(count)
    ]
    for row in sorted(rows, key=lambda item: (-weight(item), item["series_id"])):
        target = min(
            bins,
            key=lambda item: (
                item["estimated_weight"], len(item["series_ids"]), item[name]
            ),
        )
        target["series_ids"].append(row["series_id"])
        target["estimated_weight"] += weight(row)
    for item in bins:
        item["series_count"] = len(item["series_ids"])
        item["estimated_weight"] = int(item["estimated_weight"])
    return bins


def prepare(
    dry_run_path: Path,
    output_root: Path,
    old_roots: list[Path],
    worker_code_dir: Path,
    *,
    gpu_workers: int = 4,
    cpu_workers: int = 6,
    cpu_threads: int = 2,
) -> dict:
    sys.path.insert(0, str(worker_code_dir.resolve()))
    import s4_confirm_cpu_worker as cpu_worker

    dry_run = _read(dry_run_path)
    if dry_run.get("run_mode") != "dry-run":
        raise ValueError("input manifest must be a dry-run manifest")
    if dry_run.get("vit4ts", {}).get("arm_profile") != "prereg_plus_rarity":
        raise ValueError("dry-run must use --arms prereg_plus_rarity")
    rows = list(dry_run["series"])
    if len(rows) != 131:
        raise ValueError(f"expected all 131 executable series, found {len(rows)}")
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["dataset"]] = counts.get(row["dataset"], 0) + 1
    if counts != {"Confirm-INCART": 75, "Confirm-MCM": 56}:
        raise ValueError(f"unexpected confirmation dataset counts: {counts}")

    if gpu_workers != 4 or cpu_workers < 1 or not 1 <= cpu_threads <= 3:
        raise ValueError("this run requires exactly four GPU shards and valid CPU limits")
    if cpu_workers * cpu_threads > 16:
        raise ValueError("CPU worker pool exceeds the 16-thread limit")

    output_root.mkdir(parents=True, exist_ok=True)
    allowed_existing = {"preflight", "confirm_dry_run_manifest.json"}
    unexpected = sorted(path.name for path in output_root.iterdir()
                        if path.name not in allowed_existing)
    if unexpected:
        raise FileExistsError(
            f"refusing to reuse nonempty output root: {unexpected}"
        )

    gpu_bins = _partition(rows, gpu_workers, lambda row: int(row["n_views"]), "shard_id")
    cpu_bins = _partition(
        rows, cpu_workers, lambda row: int(row["length"]) ** 1.5, "worker_id"
    )
    gpu_ids = output_root / "gpu_ids"
    cpu_ids = output_root / "cpu_ids"
    baseline_dir = output_root / "baselines"
    for directory in (gpu_ids, cpu_ids, baseline_dir):
        directory.mkdir(parents=True, exist_ok=True)

    for item in gpu_bins:
        (gpu_ids / f"shard_{item['shard_id']}.txt").write_text(
            "\n".join(item["series_ids"]) + "\n"
        )
    for item in cpu_bins:
        (cpu_ids / f"worker_{item['worker_id']}.txt").write_text(
            "\n".join(item["series_ids"]) + "\n"
        )

    series_by_id = {row["series_id"]: row for row in rows}
    reused: dict[str, dict] = {}
    rejected: list[dict] = []
    for row in rows:
        sid = row["series_id"]
        key = hashlib.sha256(sid.encode()).hexdigest()[:24]
        item = SimpleNamespace(
            series_id=sid,
            raw_sha256=row["raw_values_sha256_le_f64"],
            length=int(row["length"]),
            train_end=row.get("train_end"),
        )
        candidates = [
            root / relative
            for root in old_roots
            for relative in (
                Path("cpu_workers/baselines") / f"{key}.npz",
                Path("baselines") / f"{key}.npz",
            )
        ]
        # Also support the original sharded baseline layout.
        candidates.extend(
            sorted(
                candidate
                for root in old_roots
                for candidate in root.glob(f"shard_*/baselines/{key}.npz")
            )
        )
        chosen = None
        for candidate in dict.fromkeys(candidates):
            if not candidate.is_file():
                continue
            try:
                validation = cpu_worker._validated_existing(candidate, item)
            except RuntimeError as exc:
                rejected.append({"id": sid, "path": str(candidate), "error": str(exc)})
                continue
            if validation is not None:
                chosen = (candidate.resolve(), validation)
                break
        if chosen is None:
            continue
        source, validation = chosen
        target = baseline_dir / f"{key}.npz"
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"unexpected baseline destination exists: {target}")
        target.symlink_to(source)
        reused[sid] = {
            "path": str(target),
            "source_path": str(source),
            "output_sha256": validation["output_sha256"],
            "method_count": validation["method_count"],
            "failed": validation.get("failed", {}),
        }

    forwards = sum(int(row["n_views"]) for row in rows)
    plan = {
        "schema": "stage4-confirm-prereg-plus-rarity-plan-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dry_run_manifest": str(dry_run_path),
        "dry_run_manifest_sha256": hashlib.sha256(dry_run_path.read_bytes()).hexdigest(),
        "output_root": str(output_root),
        "arm_profile": "prereg_plus_rarity",
        "gpu_workers": gpu_workers,
        "gpu_shards": gpu_bins,
        "cpu_workers": cpu_bins,
        "cpu_worker_threads_each": cpu_threads,
        "cpu_worker_total_threads": cpu_workers * cpu_threads,
        "series_count": len(rows),
        "dataset_series_counts": counts,
        "planned_image_forwards": forwards,
        "old_baseline_roots": [str(root) for root in old_roots],
        "reused_cpu_baseline_count": len(reused),
        "reused_cpu_baselines": reused,
        "missing_cpu_baseline_ids": sorted(set(series_by_id) - set(reused)),
        "rejected_old_cpu_artifacts": rejected,
        "metrics_computed": False,
        "labels_read": False,
        "sealed_paths_read": False,
    }
    plan_path = output_root / "confirm_execution_plan.json"
    plan_path.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
    return plan


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--code-dir", type=Path, required=True)
    parser.add_argument("--old-root", type=Path, action="append", required=True)
    args = parser.parse_args()
    plan = prepare(
        args.dry_run.expanduser().resolve(strict=True),
        args.out_dir.expanduser().resolve(),
        [path.expanduser().resolve(strict=True) for path in args.old_root],
        args.code_dir.expanduser().resolve(strict=True),
    )
    print(json.dumps({
        "out_dir": str(args.out_dir),
        "series": plan["series_count"],
        "dataset_series_counts": plan["dataset_series_counts"],
        "planned_image_forwards": plan["planned_image_forwards"],
        "gpu_shards": [
            {"id": item["shard_id"], "series": item["series_count"],
             "forwards": item["estimated_weight"]}
            for item in plan["gpu_shards"]
        ],
        "cpu_workers": [
            {"id": item["worker_id"], "series": item["series_count"]}
            for item in plan["cpu_workers"]
        ],
        "reused_cpu_baselines": plan["reused_cpu_baseline_count"],
        "missing_cpu_baselines": len(plan["missing_cpu_baseline_ids"]),
        "metrics_computed": False,
        "labels_read": False,
        "sealed_paths_read": False,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
