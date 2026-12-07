#!/usr/bin/env python3
"""Prepare the two-phase, four-shard label-free full DEV rarity run."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


EXPECTED_PHASES = (
    ("ucr_and_tsb_eva", 531, 560_805, 69),
    ("remaining_tsb_non_eva", 369, 69_688, 151),
)


def prepare(plan_path: Path, manifest_path: Path, output_root: Path) -> dict:
    plan = json.loads(plan_path.read_text())
    if plan.get("generated_label_free") is not True:
        raise ValueError("DEV execution plan is not marked label-free")
    if hashlib.sha256(manifest_path.read_bytes()).hexdigest() != plan["manifest_sha256"]:
        raise ValueError("DEV manifest SHA-256 differs from the frozen execution plan")
    phases = plan.get("phases", [])
    if len(phases) != 2:
        raise ValueError(f"expected the two frozen DEV phases, found {len(phases)}")

    all_scored: list[str] = []
    all_aliases: list[str] = []
    phase_summaries = []
    for phase, (expected_id, expected_unique, expected_forwards, expected_aliases) in zip(
        phases, EXPECTED_PHASES, strict=True
    ):
        if phase.get("phase_id") != expected_id:
            raise ValueError(f"unexpected phase order/name: {phase.get('phase_id')}")
        shards = phase.get("shards", [])
        if len(shards) != 4:
            raise ValueError(f"{expected_id}: expected four shards")
        shard_ids = []
        for shard_index, shard in enumerate(shards):
            if shard.get("shard_id") != f"{shard_index:02d}":
                raise ValueError(f"{expected_id}: shard IDs must be 00-03")
            ids = list(shard.get("series_ids", []))
            if not ids or shard.get("series_count") != len(ids):
                raise ValueError(f"{expected_id}/{shard_index:02d}: empty or invalid shard")
            if shard.get("planned_forwards") < 0:
                raise ValueError(f"{expected_id}/{shard_index:02d}: negative forward count")
            shard_ids.extend(ids)
        if len(shard_ids) != expected_unique or len(set(shard_ids)) != expected_unique:
            raise ValueError(f"{expected_id}: unique-scoring IDs are incomplete or duplicated")
        if sum(int(s["planned_forwards"]) for s in shards) != expected_forwards:
            raise ValueError(f"{expected_id}: shard forwards differ from frozen plan")
        aliases = list(phase.get("raw_sha_alias_ids", []))
        if len(aliases) != expected_aliases or len(set(aliases)) != expected_aliases:
            raise ValueError(f"{expected_id}: expected raw-SHA alias count changed")
        if set(aliases) & set(shard_ids):
            raise ValueError(f"{expected_id}: alias ID also appears in scored IDs")
        exact_ids = list(phase.get("exact_reference_quantification_ids", []))
        if expected_id == "ucr_and_tsb_eva":
            if len(exact_ids) != 5 or len(set(exact_ids)) != 5:
                raise ValueError("first DEV phase must retain its five exact-reference IDs")
            if not set(exact_ids).issubset(set(shards[0]["series_ids"])):
                raise ValueError("exact-reference IDs must be assigned to shard 00")
        elif exact_ids:
            raise ValueError(f"{expected_id}: unexpected exact-reference IDs")
        all_scored.extend(shard_ids)
        all_aliases.extend(aliases)
        phase_summaries.append({
            "phase_id": expected_id,
            "unique_scored_series": expected_unique,
            "planned_image_forwards": expected_forwards,
            "raw_sha_aliases": expected_aliases,
            "exact_reference_quantification_ids": exact_ids,
            "shards": [
                {
                    "shard_id": shard["shard_id"],
                    "series_count": shard["series_count"],
                    "planned_forwards": shard["planned_forwards"],
                    "quantify_approx": bool(shard.get("quantify_approx", False)),
                }
                for shard in shards
            ],
        })
    if len(all_scored) != 900 or len(set(all_scored)) != 900:
        raise ValueError("the two phases must contain 900 distinct scoring IDs")
    if len(all_aliases) != 220 or len(set(all_aliases)) != 220:
        raise ValueError("the two phases must contain 220 distinct raw-SHA aliases")
    if set(all_scored) & set(all_aliases):
        raise ValueError("raw-SHA alias IDs overlap the scored series")
    if sum(phase["planned_image_forwards"] for phase in phase_summaries) != 630_493:
        raise ValueError("full DEV forward count differs from the frozen plan")
    manifest_ids = set(
        pd.read_csv(manifest_path, usecols=["id"])["id"].astype(str)
    )
    if manifest_ids != set(all_scored + all_aliases):
        raise ValueError("DEV manifest IDs differ from the frozen scoring/alias plan")

    output_root.mkdir(parents=True, exist_ok=True)
    allowed = {"preflight"}
    unexpected = sorted(item.name for item in output_root.iterdir()
                        if item.name not in allowed)
    if unexpected:
        raise FileExistsError(f"refusing nonempty DEV output root: {unexpected}")
    for phase, summary in zip(phases, phase_summaries, strict=True):
        phase_dir = output_root / "ids" / phase["phase_id"]
        phase_dir.mkdir(parents=True, exist_ok=True)
        for shard, shard_summary in zip(phase["shards"], summary["shards"], strict=True):
            (phase_dir / f"shard_{shard['shard_id']}.txt").write_text(
                "\n".join(shard["series_ids"]) + "\n"
            )
        if summary["exact_reference_quantification_ids"]:
            (phase_dir / "exact_reference_quantification_ids.txt").write_text(
                "\n".join(summary["exact_reference_quantification_ids"]) + "\n"
            )

    execution_plan = {
        "schema": "stage4-dev-full-plus-rarity-plan-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_plan": str(plan_path),
        "source_plan_sha256": hashlib.sha256(plan_path.read_bytes()).hexdigest(),
        "manifest_path": str(manifest_path),
        "manifest_sha256": plan["manifest_sha256"],
        "output_root": str(output_root),
        "arm_profile": "all_plus_rarity",
        "logical_series_count": 1_120,
        "unique_scoring_series_count": 900,
        "raw_sha_alias_count": 220,
        "planned_image_forwards": 630_493,
        "phase_summaries": phase_summaries,
        "labels_read": False,
        "sealed_paths_read": False,
        "metrics_computed": False,
    }
    path = output_root / "dev_full_execution_plan.json"
    path.write_text(json.dumps(execution_plan, indent=2, sort_keys=True) + "\n")
    return execution_plan


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    result = prepare(
        args.plan.expanduser().resolve(strict=True),
        args.manifest.expanduser().resolve(strict=True),
        args.out_dir.expanduser().resolve(),
    )
    print(json.dumps({
        "out_dir": str(args.out_dir),
        "arm_profile": result["arm_profile"],
        "logical_series": result["logical_series_count"],
        "unique_scoring_series": result["unique_scoring_series_count"],
        "raw_sha_aliases": result["raw_sha_alias_count"],
        "planned_image_forwards": result["planned_image_forwards"],
        "phases": result["phase_summaries"],
        "labels_read": False,
        "sealed_paths_read": False,
        "metrics_computed": False,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
