#!/usr/bin/env python3
"""Freeze a label-free reduced DEV core run and validate reusable outputs."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


CORE_SCORE_KEYS = {
    "score_FIXED",
    "score_FIXED_PONLY",
    "score_AP_k3_ovl_PONLY",
    "score_AP_x30_ovl_PONLY",
    "score_AP_k3_ovl_PCW_PONLY",
    "score_AP_x30_ovl_PCW_PONLY",
}
CPU_SCORE_KEYS = {
    "score_MatrixProfile",
    "score_Sub_PCA",
    "score_discord_multiscale",
    "score_NUM_knn1_m4",
}
EXPECTED_WEIGHTS_SHA256 = (
    "8fb26589b9a8bab2e7a683d280e48df89b8e742f3a82132707282620b36facba"
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def views_for_length(length: int) -> int:
    return max(0, (int(length) - 240) // 60 + 1)


def _partition(ids: list[str], frame: pd.DataFrame, workers: int, kind: str):
    bins = [
        {"worker_id": f"{index:02d}", "ids": [], "estimated_work": 0}
        for index in range(workers)
    ]
    if kind == "gpu":
        weight = lambda sid: views_for_length(int(frame.at[sid, "T"])) * min(
            views_for_length(int(frame.at[sid, "T"])), 1500
        )
    else:
        weight = lambda sid: int(frame.at[sid, "T"]) ** 1.5
    for sid in sorted(ids, key=lambda item: (-weight(item), item)):
        target = min(
            bins,
            key=lambda item: (
                item["estimated_work"], len(item["ids"]), item["worker_id"]
            ),
        )
        target["ids"].append(sid)
        target["estimated_work"] += int(weight(sid))
    for item in bins:
        item["series_count"] = len(item["ids"])
    return bins


def _validate_gpu_artifact(path: Path, sid: str, row) -> dict | None:
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(str(archive["meta_json"].item()))
        if meta.get("id") != sid:
            raise ValueError(f"GPU artifact ID mismatch at {path}")
        if meta.get("raw_sha256") != str(row["sha256"]):
            raise ValueError(f"{sid}: GPU artifact raw SHA differs from manifest")
        if meta.get("z_sha256") != str(row["z_sha256"]):
            raise ValueError(f"{sid}: GPU artifact normalized SHA differs from manifest")
        if meta.get("arm_profile") not in {"all_plus_rarity", "dev_core"}:
            raise ValueError(
                f"{sid}: refusing to reuse incomplete GPU arm profile "
                f"{meta.get('arm_profile')!r}"
            )
        missing = CORE_SCORE_KEYS.difference(archive.files)
        if missing:
            raise ValueError(f"{sid}: GPU artifact lacks core scores {sorted(missing)}")
        for name in CORE_SCORE_KEYS:
            score = np.asarray(archive[name])
            if score.shape != (int(row["T"]),) or not np.isfinite(score).all():
                raise ValueError(f"{sid}: invalid GPU score array {name}")
        if any(meta.get(name) is True for name in (
            "labels_read", "sealed_paths_read", "metrics_computed",
        )):
            raise ValueError(f"{sid}: GPU artifact is not label/metric-free")
    return {
        "id": sid,
        "path": str(path.resolve()),
        "output_sha256": file_sha256(path),
        "arm_profile": meta["arm_profile"],
        "forward_count": int(meta.get("forward_count", 0)),
        "gpu_seconds": float(meta.get("gpu_seconds", 0.0)),
    }


def _validate_cpu_artifact(path: Path, sid: str, row) -> dict | None:
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(str(archive["meta_json"].item()))
        if meta.get("id") != sid or meta.get("raw_sha256") != str(row["sha256"]):
            raise ValueError(f"{sid}: existing CPU baseline provenance mismatch at {path}")
        missing = CPU_SCORE_KEYS.difference(archive.files)
        if missing:
            return None
        for name in CPU_SCORE_KEYS:
            score = np.asarray(archive[name])
            if score.shape != (int(row["T"]),) or not np.isfinite(score).all():
                raise ValueError(f"{sid}: invalid CPU score array {name}")
        if meta.get("labels_read") is True or meta.get("sealed_paths_read") is True:
            raise ValueError(f"{sid}: existing baseline has unsafe input provenance")
    return {
        "id": sid,
        "source_path": str(path.resolve()),
        "output_sha256": file_sha256(path),
        "method_count": len(CPU_SCORE_KEYS),
    }


def _write_ids(directory: Path, bins: list[dict]) -> list[dict]:
    directory.mkdir(parents=True, exist_ok=True)
    result = []
    for item in bins:
        path = directory / f"worker_{item['worker_id']}.txt"
        path.write_text("\n".join(item["ids"]) + ("\n" if item["ids"] else ""))
        result.append({
            "worker_id": item["worker_id"],
            "ids_file": str(path),
            "series_count": item["series_count"],
            "estimated_work": item["estimated_work"],
        })
    return result


def prepare(
    frozen_plan_path: Path,
    manifest_path: Path,
    gpu_output_dir: Path,
    campaign_dir: Path,
    baseline_roots: list[Path],
    *,
    gpu_workers: int = 4,
    cpu_workers: int = 6,
) -> dict:
    if gpu_workers != 4 or cpu_workers < 1:
        raise ValueError("dev_core requires four GPU workers and at least one CPU worker")
    frozen = json.loads(frozen_plan_path.read_text())
    if frozen.get("generated_label_free") is not True:
        raise ValueError("frozen plan is not marked label-free")
    if hashlib.sha256(manifest_path.read_bytes()).hexdigest() != frozen["manifest_sha256"]:
        raise ValueError("DEV manifest hash differs from the frozen plan")
    phases = frozen.get("phases", [])
    phase = next((p for p in phases if p.get("phase_id") == "ucr_and_tsb_eva"), None)
    if phase is None:
        raise ValueError("frozen plan lacks the UCR + Eva phase")
    gpu_ids = sorted(
        sid for shard in phase["shards"] for sid in shard["series_ids"]
    )
    alias_ids = sorted(phase["raw_sha_alias_ids"])
    all_ids = sorted(set(gpu_ids) | set(alias_ids))
    if len(gpu_ids) != 531 or len(alias_ids) != 69 or len(all_ids) != 600:
        raise ValueError(
            f"expected 531 unique scores + 69 aliases, found "
            f"{len(gpu_ids)} + {len(alias_ids)}"
        )

    frame = pd.read_csv(
        manifest_path,
        usecols=[
            "id", "dataset", "T", "sha256", "z_sha256", "source_file",
            "eva_member", "ucr_archive_match", "ucr_match_type",
        ],
    ).set_index("id", drop=False)
    if not set(all_ids).issubset(frame.index):
        raise ValueError("frozen UCR/Eva IDs do not match the label-free manifest")
    if sum(sid.startswith("UCR2021::") for sid in all_ids) != 250:
        raise ValueError("expected all 250 UCR Archive IDs")
    if sum(
        frame.at[sid, "dataset"] == "TSB-AD-U"
        and bool(frame.at[sid, "eva_member"])
        for sid in all_ids
    ) != 350:
        raise ValueError("expected all 350 TSB-AD-U Eva IDs")
    for sid in alias_ids:
        row = frame.loc[sid]
        if (
            row["ucr_match_type"] != "raw_sha256"
            or not str(row["ucr_archive_match"])
        ):
            raise ValueError(f"{sid}: frozen alias is not a label-free raw-SHA match")

    campaign_dir.mkdir(parents=True, exist_ok=True)
    existing = list(campaign_dir.iterdir())
    if existing:
        raise FileExistsError(f"refusing nonempty dev_core campaign directory: {existing}")
    baseline_dir = campaign_dir / "baselines"
    baseline_dir.mkdir()

    completed_gpu = {}
    for sid in gpu_ids:
        key = hashlib.sha256(sid.encode()).hexdigest()[:24]
        artifact = gpu_output_dir / key / "vit4ts.npz"
        row = frame.loc[sid]
        valid = _validate_gpu_artifact(artifact, sid, row)
        if valid is not None:
            completed_gpu[sid] = valid
    missing_gpu = sorted(set(gpu_ids) - set(completed_gpu))
    if any(
        (gpu_output_dir / hashlib.sha256(sid.encode()).hexdigest()[:24]
         / "vit4ts.npz").exists()
        for sid in missing_gpu
    ):
        raise ValueError("found an invalid existing GPU artifact; refusing overwrite")

    cpu_complete = {}
    for sid in all_ids:
        key = hashlib.sha256(sid.encode()).hexdigest()[:24]
        row = frame.loc[sid]
        candidates = []
        for root in baseline_roots:
            if root.name == "baselines":
                candidates.append(root / f"{key}.npz")
            candidates.extend(sorted(root.glob(f"**/baselines/{key}.npz")))
        for candidate in dict.fromkeys(candidates):
            if not candidate.is_file():
                continue
            valid = _validate_cpu_artifact(candidate, sid, row)
            if valid is None:
                continue
            target = baseline_dir / f"{key}.npz"
            target.symlink_to(candidate.resolve())
            cpu_complete[sid] = valid
            break
    missing_cpu = sorted(set(all_ids) - set(cpu_complete))
    gpu_ucr = sorted(sid for sid in missing_gpu if sid.startswith("UCR2021::"))
    gpu_eva = sorted(sid for sid in missing_gpu if sid.startswith("TSBADU::"))
    cpu_ucr = sorted(sid for sid in missing_cpu if sid.startswith("UCR2021::"))
    cpu_eva = sorted(sid for sid in missing_cpu if sid.startswith("TSBADU::"))

    gpu_all_bins = _partition(missing_gpu, frame, gpu_workers, "gpu")
    gpu_ucr_bins = _partition(gpu_ucr, frame, gpu_workers, "gpu")
    gpu_eva_bins = _partition(gpu_eva, frame, gpu_workers, "gpu")
    cpu_all_bins = _partition(missing_cpu, frame, cpu_workers, "cpu")
    cpu_ucr_bins = _partition(cpu_ucr, frame, cpu_workers, "cpu")
    cpu_eva_bins = _partition(cpu_eva, frame, cpu_workers, "cpu")

    gpu_plan = {
        "all": {
            "ucr_ids": gpu_ucr,
            "eva_ids": gpu_eva,
            "all_ids": missing_gpu,
            "all_shards": _write_ids(campaign_dir / "gpu" / "all", gpu_all_bins),
            "ucr_shards": _write_ids(campaign_dir / "gpu" / "ucr", gpu_ucr_bins),
            "eva_shards": _write_ids(campaign_dir / "gpu" / "eva", gpu_eva_bins),
        },
    }
    cpu_plan = {
        "all": {
            "ucr_ids": cpu_ucr,
            "eva_ids": cpu_eva,
            "all_ids": missing_cpu,
            "all_workers": _write_ids(campaign_dir / "cpu" / "all", cpu_all_bins),
            "ucr_workers": _write_ids(campaign_dir / "cpu" / "ucr", cpu_ucr_bins),
            "eva_workers": _write_ids(campaign_dir / "cpu" / "eva", cpu_eva_bins),
        },
    }
    total_forwards = sum(views_for_length(int(frame.at[sid, "T"])) for sid in missing_gpu)
    ucr_forwards = sum(views_for_length(int(frame.at[sid, "T"])) for sid in gpu_ucr)
    plan = {
        "schema": "stage4-dev-core-plan-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "frozen_plan": str(frozen_plan_path),
        "frozen_plan_sha256": file_sha256(frozen_plan_path),
        "manifest": str(manifest_path),
        "manifest_sha256": frozen["manifest_sha256"],
        "gpu_output_dir": str(gpu_output_dir),
        "campaign_dir": str(campaign_dir),
        "gpu_workers": gpu_workers,
        "cpu_workers": cpu_workers,
        "arm_profile": "dev_core",
        "expected_logical_series": 600,
        "expected_unique_gpu_series": 531,
        "expected_raw_sha_aliases": 69,
        "expected_score_keys": sorted(CORE_SCORE_KEYS),
        "reused_gpu_artifacts": sorted(completed_gpu.values(), key=lambda x: x["id"]),
        "reused_gpu_count": len(completed_gpu),
        "missing_gpu_ids": missing_gpu,
        "missing_gpu_count": len(missing_gpu),
        "missing_gpu_forwards": total_forwards,
        "missing_ucr_gpu_forwards": ucr_forwards,
        "gpu_shards_all": gpu_all_bins,
        "gpu_shards_ucr": gpu_ucr_bins,
        "gpu_shards_eva": gpu_eva_bins,
        "cpu_score_keys": sorted(CPU_SCORE_KEYS),
        "reused_cpu_artifacts": sorted(cpu_complete.values(), key=lambda x: x["id"]),
        "reused_cpu_count": len(cpu_complete),
        "missing_cpu_ids": missing_cpu,
        "missing_cpu_count": len(missing_cpu),
        "cpu_shards_all": cpu_all_bins,
        "cpu_shards_ucr": cpu_ucr_bins,
        "cpu_shards_eva": cpu_eva_bins,
        "gpu_files": gpu_plan,
        "cpu_files": cpu_plan,
        "weights_sha256": EXPECTED_WEIGHTS_SHA256,
        "labels_read": False,
        "sealed_paths_read": False,
        "metrics_computed": False,
    }
    (campaign_dir / "dev_core_execution_plan.json").write_text(
        json.dumps(plan, indent=2, sort_keys=True) + "\n"
    )
    return plan


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen-plan", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--gpu-output-dir", type=Path, required=True)
    parser.add_argument("--campaign-dir", type=Path, required=True)
    parser.add_argument("--baseline-root", type=Path, action="append", default=[])
    args = parser.parse_args()
    result = prepare(
        args.frozen_plan.expanduser().resolve(strict=True),
        args.manifest.expanduser().resolve(strict=True),
        args.gpu_output_dir.expanduser().resolve(strict=True),
        args.campaign_dir.expanduser().resolve(),
        [path.expanduser().resolve(strict=True) for path in args.baseline_root],
    )
    print(json.dumps({
        "campaign_dir": str(args.campaign_dir),
        "logical_series": result["expected_logical_series"],
        "unique_gpu_series": result["expected_unique_gpu_series"],
        "raw_sha_aliases": result["expected_raw_sha_aliases"],
        "reused_gpu": result["reused_gpu_count"],
        "missing_gpu": result["missing_gpu_count"],
        "missing_gpu_forwards": result["missing_gpu_forwards"],
        "missing_ucr_gpu_forwards": result["missing_ucr_gpu_forwards"],
        "reused_cpu": result["reused_cpu_count"],
        "missing_cpu": result["missing_cpu_count"],
        "labels_read": False,
        "sealed_paths_read": False,
        "metrics_computed": False,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
