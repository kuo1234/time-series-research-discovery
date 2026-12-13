#!/usr/bin/env python3
"""Validate the complete label-free DEV run with proportional rarity arms."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


RARITY_KEYS = {
    f"score_AP_x{x}_ovl{suffix}{readout}"
    for x in ("05", "10", "30")
    for suffix in ("", "_PCW")
    for readout in ("", "_PONLY")
}
FULL_DEV_KEYS = {
    "score_ORIG", "score_FIXED", "score_PONLY",
    "score_AP_k1_ovl", "score_AP_k1_ovl_PONLY",
    "score_AP_k1_ovl_PC", "score_AP_k1_ovl_PC_PONLY",
    "score_AP_k3_ovl", "score_AP_k3_ovl_PONLY",
    "score_AP_k3_ovl_PC", "score_AP_k3_ovl_PC_PONLY",
    "score_AP_k3_ovl_PCW", "score_AP_k3_ovl_PCW_PONLY",
    "score_AP_k3_ovl_W", "score_AP_k3_ovl_W_PONLY",
    "score_AP_k3_ovl_NW", "score_AP_k3_ovl_NW_PONLY",
    "score_AP_k3_ovl_NWP", "score_AP_k3_ovl_NWP_PONLY",
}
EXPECTED_WEIGHTS_SHA256 = (
    "8fb26589b9a8bab2e7a683d280e48df89b8e742f3a82132707282620b36facba"
)


def _read(path: Path) -> dict:
    return json.loads(path.read_text())


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def merge(
    plan_path: Path,
    output_root: Path,
    output_path: Path,
    manifest_path: Path,
    code_dir: Path,
    phase_ids: set[str] | None = None,
) -> dict:
    plan = _read(plan_path)
    source_plan_path = Path(plan["source_plan"])
    source_plan = _read(source_plan_path)
    if _sha256(source_plan_path) != plan["source_plan_sha256"]:
        raise ValueError("frozen DEV plan SHA-256 differs from prepared plan")
    if _sha256(manifest_path) != plan["manifest_sha256"]:
        raise ValueError("DEV manifest SHA-256 differs from prepared plan")
    if _sha256(manifest_path) != source_plan["manifest_sha256"]:
        raise ValueError("DEV manifest SHA-256 differs from frozen source plan")
    if Path(plan["output_root"]).resolve() != output_root.resolve():
        raise ValueError("prepared plan output root differs from requested output root")
    manifest_frame = pd.read_csv(
        manifest_path,
        usecols=[
            "id", "dataset", "T", "source_file", "sha256", "z_sha256",
            "ucr_archive_match", "ucr_match_type",
        ],
    )
    manifest_rows = manifest_frame.set_index("id").to_dict("index")
    source_phases = source_plan["phases"]
    if phase_ids is None:
        selected_phases = source_phases
    else:
        selected_phases = [
            phase for phase in source_phases if phase["phase_id"] in phase_ids
        ]
        found_phase_ids = {phase["phase_id"] for phase in selected_phases}
        if found_phase_ids != phase_ids:
            raise ValueError(
                f"unknown DEV phase IDs: {sorted(phase_ids - found_phase_ids)}"
            )
    expected_scored = [
        sid
        for phase in selected_phases
        for shard in phase["shards"]
        for sid in shard["series_ids"]
    ]
    expected_aliases = [
        sid for phase in selected_phases
        for sid in phase["raw_sha_alias_ids"]
    ]
    expected_exact_ids = list(
        sid for phase in selected_phases
        for sid in phase.get("exact_reference_quantification_ids", [])
    )
    expected_all = expected_scored + expected_aliases
    if (
        len(expected_scored) != len(set(expected_scored))
        or len(expected_aliases) != len(set(expected_aliases))
        or set(expected_scored) & set(expected_aliases)
    ):
        raise ValueError("selected DEV phases contain duplicate unique/alias IDs")
    expected_forward_count = sum(
        int(phase["planned_forwards"]) for phase in selected_phases
    )
    expected_logical_counts = Counter()
    expected_scored_counts = Counter()
    expected_alias_counts = Counter()
    for phase in selected_phases:
        expected_logical_counts.update(phase["dataset_counts"])
        expected_scored_counts.update(phase["unique_scored_counts"])
        expected_alias_counts.update(phase["raw_sha_alias_counts"])
    full_plan_selected = {phase["phase_id"] for phase in selected_phases} == {
        phase["phase_id"] for phase in source_phases
    }
    if full_plan_selected and (
        len(expected_scored) != 900 or len(expected_aliases) != 220
    ):
        raise ValueError("frozen DEV plan does not describe 900 unique + 220 alias IDs")

    run_manifests = sorted((output_root / "vit4ts").glob("run_*.json"))
    run_rows = {}
    code_hashes = set()
    dependency_hash_sets = []
    weights_hashes = set()
    exact_ids_seen = []
    for path in run_manifests:
        run = _read(path)
        if any(
            run.get(key) is not False
            for key in ("labels_read", "sealed_paths_read", "metrics_computed")
        ):
            raise ValueError(f"{path}: run does not attest label/metric-free execution")
        code_hashes.add(str(run.get("code_sha256")))
        dependency_hash_sets.append(run.get("code_dependencies_sha256", {}))
        weights_hashes.add(str(run.get("weights_sha256")))
        exact_ids_seen.extend(run.get("approx_quantified_ids", []))
        for row in run.get("results", []):
            sid = row.get("id")
            if sid not in expected_scored:
                continue
            previous = run_rows.get(sid)
            if previous is None:
                run_rows[sid] = row
                continue
            previous_reused = previous.get("status") == "skipped_existing"
            current_reused = row.get("status") == "skipped_existing"
            if current_reused:
                continue
            if previous_reused:
                run_rows[sid] = row
            else:
                raise ValueError(f"duplicate non-resume run result ID: {sid}")
    if set(run_rows) != set(expected_scored):
        raise ValueError(
            f"run manifests cover {len(run_rows)}/{len(expected_scored)} unique IDs"
        )
    if len(code_hashes) != 1 or len(weights_hashes) != 1:
        raise ValueError(f"mixed code/weight hashes: {code_hashes}, {weights_hashes}")
    exact_ids_in_scope = set(exact_ids_seen).intersection(expected_scored)
    if exact_ids_in_scope != set(expected_exact_ids):
        raise ValueError(
            "exact-reference quantification IDs differ from the frozen DEV plan"
        )
    if next(iter(weights_hashes)) != EXPECTED_WEIGHTS_SHA256:
        raise ValueError(f"unexpected DEV checkpoint SHA-256: {weights_hashes}")
    expected_runner_sha = _sha256(code_dir / "s4_vit4ts.py")
    if next(iter(code_hashes)) != expected_runner_sha:
        raise ValueError(
            "run code SHA-256 does not match the deployed s4_vit4ts.py"
        )
    orchestration_hashes = {
        name: _sha256(code_dir / name)
        for name in (
            "s4_alias_duplicates.py",
            "prepare_dev_full_plus_rarity.py",
            "launch_dev_full_plus_rarity.sh",
            "merge_dev_full_plus_rarity.py",
        )
    }
    dependency_hashes = {
        "s4_nuisance.py": _sha256(code_dir / "s4_nuisance.py"),
    }
    if any(deps != dependency_hashes for deps in dependency_hash_sets):
        raise ValueError("run code dependency hashes differ from deployed dependencies")
    bundle_components = {
        "s4_vit4ts.py": expected_runner_sha,
        **dependency_hashes,
        **orchestration_hashes,
    }
    bundle_sha256 = hashlib.sha256(
        json.dumps(bundle_components, sort_keys=True).encode()
    ).hexdigest()

    series = []
    forwards = 0
    gpu_seconds = 0.0
    dataset_logical = Counter()
    dataset_scored = Counter()
    dataset_aliases = Counter()
    input_hashes = {}
    artifact_code_hashes = Counter()
    expected_alias_set = set(expected_aliases)
    for sid in expected_all:
        key = hashlib.sha256(sid.encode()).hexdigest()[:24]
        artifact = output_root / "vit4ts" / key / "vit4ts.npz"
        if not artifact.is_file():
            raise FileNotFoundError(f"missing DEV score artifact: {sid}")
        with np.load(artifact, allow_pickle=False) as archive:
            meta = json.loads(str(archive["meta_json"].item()))
            score_keys = {
                name for name in archive.files if name.startswith("score_")
            }
            missing_scores = (RARITY_KEYS | FULL_DEV_KEYS).difference(score_keys)
            if missing_scores:
                raise ValueError(
                    f"{sid}: required full-DEV/rarity scores are missing "
                    f"{sorted(missing_scores)}"
                )
            score_arrays = {name: np.asarray(archive[name]) for name in score_keys}
            if any(not np.isfinite(value).all() for value in score_arrays.values()):
                raise ValueError(f"{sid}: nonfinite score array")
        if meta.get("id") != sid or meta.get("arm_profile") != "all_plus_rarity":
            raise ValueError(f"{sid}: score artifact ID/profile mismatch")
        artifact_code_sha = str(meta.get("code_sha256", "unknown"))
        artifact_code_hashes[artifact_code_sha] += 1
        source_row = manifest_rows.get(sid)
        if source_row is None:
            raise ValueError(f"{sid}: ID is absent from the label-free DEV manifest")
        expected_raw_sha = source_row.get("sha256", "")
        expected_z_sha = source_row.get("z_sha256", "")
        if (
            meta.get("raw_sha256") != expected_raw_sha
            or meta.get("z_sha256") != expected_z_sha
        ):
            raise ValueError(f"{sid}: input SHA-256 differs from DEV manifest")
        expected_length = int(source_row["T"])
        if any(value.shape != (expected_length,) for value in score_arrays.values()):
            raise ValueError(f"{sid}: score vector shape differs from input length")
        has_exact_reference_scores = {
            "score_AP_k3_ovl_EXACT_REFERENCE",
            "score_AP_k3_ovl_EXACT_REFERENCE_PONLY",
        }.issubset(score_keys)
        if has_exact_reference_scores != (sid in set(expected_exact_ids)):
            raise ValueError(f"{sid}: unexpected exact-reference score outputs")
        is_alias = sid in expected_alias_set
        if is_alias:
            alias = meta.get("score_alias", {})
            allowed_sources = set(
                source_id for source_id in source_row.get("ucr_archive_match", "").split("|")
                if source_id
            )
            if (
                alias.get("match_type") != "raw_sha256"
                or alias.get("source_id") not in allowed_sources
                or int(meta.get("forward_count", -1)) != 0
                or int(alias.get("alias_forward_count", -1)) != 0
            ):
                raise ValueError(f"{sid}: invalid raw-SHA alias provenance")
            dataset_aliases["UCR-Archive-2021" if sid.startswith("UCR2021::")
                            else "TSB-AD-U"] += 1
            row = {
                "id": sid, "status": "aliased", "forward_count": 0,
                "gpu_seconds": 0.0, "source_id": alias.get("source_id"),
                "path": str(artifact), "output_sha256": _sha256(artifact),
            }
        else:
            run_row = run_rows.get(sid, {})
            if (
                run_row.get("status") not in {"ok", "skipped_existing"}
                or meta.get("status") == "failed"
            ):
                raise ValueError(f"{sid}: unique DEV scoring did not complete")
            count = int(meta.get("forward_count", -1))
            elapsed = float(meta.get("gpu_seconds", -1))
            expected_count = max(0, (expected_length - 240) // 60 + 1)
            if count != expected_count or count < 1 or elapsed < 0:
                raise ValueError(f"{sid}: invalid forward/time provenance")
            forwards += count
            gpu_seconds += elapsed
            dataset_scored["UCR-Archive-2021" if sid.startswith("UCR2021::")
                            else "TSB-AD-U"] += 1
            row = {
                "id": sid, "status": "ok", "forward_count": count,
                "gpu_seconds": elapsed, "path": str(artifact),
                "output_sha256": _sha256(artifact),
            }
        dataset = "UCR-Archive-2021" if sid.startswith("UCR2021::") else "TSB-AD-U"
        dataset_logical[dataset] += 1
        input_hashes[sid] = {
            "raw_values_sha256": meta.get("raw_sha256"),
            "normalized_values_sha256": meta.get("z_sha256"),
            "input_file_sha256": meta.get("input_file_sha256"),
            "source_file": source_row.get("source_file"),
            "artifact_code_sha256": artifact_code_sha,
        }
        row["dataset"] = dataset
        row["raw_sha256"] = meta.get("raw_sha256")
        row["input_file_sha256"] = meta.get("input_file_sha256")
        series.append(row)

    if forwards != expected_forward_count:
        raise ValueError(
            f"actual DEV forwards {forwards} != planned {expected_forward_count}"
        )
    if dataset_logical != expected_logical_counts:
        raise ValueError(f"unexpected logical DEV counts: {dict(dataset_logical)}")
    if dataset_scored != expected_scored_counts:
        raise ValueError(f"unexpected unique scoring counts: {dict(dataset_scored)}")
    if dataset_aliases != expected_alias_counts:
        raise ValueError(f"unexpected DEV alias counts: {dict(dataset_aliases)}")

    manifest = {
        "schema": "stage4-dev-full-plus-rarity-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "arm_profile": "all_plus_rarity",
        "code_sha256": next(iter(code_hashes)),
        "weights_sha256": next(iter(weights_hashes)),
        "manifest_sha256": source_plan["manifest_sha256"],
        "code_provenance": {
            "runner_sha256": expected_runner_sha,
            "artifact_runner_sha256_counts": dict(artifact_code_hashes),
            "dependency_sha256": dependency_hashes,
            "bundle_sha256": bundle_sha256,
            "bundle_components_sha256": bundle_components,
            "orchestration_sha256": orchestration_hashes,
        },
        "exact_reference_quantified_ids": expected_exact_ids,
        "output_root": str(output_root),
        "run_manifests": [str(path) for path in run_manifests],
        "execution": {
            "status": "complete" if full_plan_selected else "phase_complete",
            "dataset_logical_counts": dict(dataset_logical),
            "unique_scored_series": len(expected_scored),
            "raw_sha_aliased_series": len(expected_aliases),
            "dataset_unique_scored_counts": dict(dataset_scored),
            "dataset_alias_counts": dict(dataset_aliases),
            "actual_image_forwards": forwards,
            "planned_image_forwards": expected_forward_count,
            "completed_phase_ids": [phase["phase_id"] for phase in selected_phases],
            "artifact_runner_sha256_counts": dict(artifact_code_hashes),
            "gpu_seconds_sum": gpu_seconds,
            "input_sha256_by_series": input_hashes,
            "labels_read": False,
            "sealed_paths_read": False,
            "metrics_computed": False,
        },
        "series": series,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    temporary.replace(output_path)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--code-dir", type=Path, required=True)
    parser.add_argument(
        "--phase", action="append", dest="phases",
        help="validate only these frozen phase IDs (repeatable); default is all phases",
    )
    args = parser.parse_args()
    result = merge(
        args.plan.expanduser().resolve(strict=True),
        args.out_dir.expanduser().resolve(strict=True),
        args.out.expanduser().resolve(),
        args.manifest.expanduser().resolve(strict=True),
        args.code_dir.expanduser().resolve(strict=True),
        phase_ids=set(args.phases) if args.phases else None,
    )
    print(json.dumps({
        "manifest": str(args.out),
        "status": result["execution"]["status"],
        "dataset_counts": result["execution"]["dataset_logical_counts"],
        "unique_scored": result["execution"]["unique_scored_series"],
        "aliases": result["execution"]["raw_sha_aliased_series"],
        "forwards": result["execution"]["actual_image_forwards"],
        "gpu_seconds": result["execution"]["gpu_seconds_sum"],
        "metrics_computed": False,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
