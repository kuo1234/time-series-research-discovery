#!/usr/bin/env python3
"""End-to-end S7-A3 B0-only parity from stored float32 point scores."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

import s7_p1 as s7
import encode_s7_tokens as s7_encoder
from encode_s7_stream import validate_pilot_stream_summary
from s7_streaming_scores import load_score_store, source_tree_sha256
from encode_s7_tokens import (
    acquire_shared_gpu_slot,
    arm_slot_deadline,
    append_jsonl,
    assert_runtime_gate,
    free_available_bytes,
    free_available_gib,
    release_shared_gpu_slot,
    reserve_disk_space,
    SlotDeadlineExceeded,
    update_slot_reservation,
    utc_now,
)

PARITY_QUERY_CHUNK = 256
PARITY_FINALIZE_RESERVE_SECONDS = 600
PARITY_RAM_RESERVE_BYTES = 1 << 30
PARITY_INTERPOLATION_BATCH = 128


def parity_query_chunk_size(query_batch: int) -> int:
    """Choose bounded checkpoint chunks whose starts match S4 query groups."""
    query_batch = int(query_batch)
    if query_batch < 1:
        raise ValueError("query_batch must be positive")
    return max(
        query_batch,
        (PARITY_QUERY_CHUNK // query_batch) * query_batch,
    )


def validate_official_reference_table(
    records: list[dict],
    excluded: list[str],
    official: pd.DataFrame,
) -> tuple[set[str], dict[str, object]]:
    """Validate the complete 600-ID S4 table against the 589-ID cohort."""
    expected_ids = {str(row["id"]) for row in records}
    excluded_ids = {str(sid) for sid in excluded}
    expected_all_ids = expected_ids | excluded_ids
    official = official[official["method"].eq("PCW_x30")].copy()
    official_by_id = official.set_index("id")["VUS-PR"].to_dict()
    if (
        len(expected_ids) != 589
        or len(excluded_ids) != 11
        or len(expected_all_ids) != 600
        or len(official_by_id) != len(official)
        or official["id"].astype(str).duplicated().any()
        or set(map(str, official_by_id)) != expected_all_ids
    ):
        raise ValueError("S4_BENCH PCW_x30 table must cover the full 600-ID cohort")
    return expected_ids, {str(sid): value for sid, value in official_by_id.items()}


class ResourceGateDeferred(RuntimeError):
    """A transient runtime, host-resource, or disk preflight blocked this slot."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def official_image_hash(
    vit_dir: Path,
    sid: str,
    *,
    manifest_row: dict,
    artifact_manifest_sha256: str,
    verify_output_sha256: bool = False,
) -> tuple[str, str, str, str, str, dict]:
    path = s7_encoder.s4_artifact_path(vit_dir, manifest_row)
    if verify_output_sha256:
        actual_sha256 = sha256_file(path)
        if actual_sha256 != str(manifest_row["output_sha256"]).lower():
            raise ValueError(
                f"{sid}: S4_BENCH artifact SHA-256 differs from manifest"
            )
    with np.load(path, allow_pickle=False) as archive:
        if "meta_json" not in archive.files:
            raise ValueError(f"{sid}: S4_BENCH artifact lacks meta_json")
        if "score_AP_x30_ovl_PCW_PONLY" not in archive.files:
            raise ValueError(
                f"{sid}: manifest artifact lacks the B0 PCW x30 P-only score"
            )
        meta = json.loads(str(archive["meta_json"].item()))
    if meta.get("id") != sid:
        raise ValueError(f"{sid}: S4_BENCH meta ID mismatch")
    image_sha = meta.get("render_settings", {}).get("image_sha256")
    code_sha = meta.get("code_sha256")
    upstream_commit = meta.get("upstream_commit")
    weights_sha = meta.get("weights_sha256")
    if not all((image_sha, code_sha, upstream_commit, weights_sha)):
        raise ValueError(f"{sid}: S4_BENCH artifact lacks encoder provenance")
    if str(meta.get("arm_profile")) != str(manifest_row["arm_profile"]):
        raise ValueError(f"{sid}: manifest/artifact profile mismatch")
    meta["_s7_artifact_manifest_sha256"] = artifact_manifest_sha256
    meta["_s7_artifact_sha256"] = str(manifest_row["output_sha256"]).lower()
    meta["_s7_manifest_status"] = str(manifest_row["status"])
    meta["_s7_manifest_profile"] = str(manifest_row["arm_profile"])
    meta["_s7_source_id"] = manifest_row.get("source_id")
    return (
        str(image_sha).lower(),
        str(path),
        str(code_sha).lower(),
        str(upstream_commit),
        str(weights_sha).lower(),
        meta,
    )


def valid_progress_row(
    item: dict,
    sid: str,
    score_meta: dict,
    input_sha256: dict,
    tolerance: float,
) -> bool:
    checkpointing = score_meta.get("visual_checkpointing", {})
    try:
        query_chunk_views = int(checkpointing["query_chunk_views"])
        query_batch = int(checkpointing["query_batch"])
        alignment_multiple = int(
            checkpointing["query_chunk_alignment_multiple"]
        )
    except (KeyError, TypeError, ValueError):
        return False
    status = str(item.get("metric_status", ""))
    valid_metric_status = (
        status == "ok" and not item.get("both_undefined")
    ) or (
        status == "undefined_no_positive_events"
        and item.get("both_undefined") is True
    )
    try:
        difference = float(item["absolute_difference"])
        official_value = float(item["official_S4_BENCH_PCW_x30_VUS-PR"])
        recomputed_value = float(item["recomputed_S7_B0_VUS-PR"])
    except (KeyError, TypeError, ValueError):
        return False
    both_undefined = item.get("both_undefined") is True
    if both_undefined:
        both_values_undefined = (
            not np.isfinite(official_value)
            and not np.isfinite(recomputed_value)
            and difference == 0.0
        )
    else:
        both_values_undefined = False
    row_identity_valid = bool(
        item.get("record_type") == "per_series"
        and str(item.get("id", "")) == sid
        and item.get("input_sha256") == input_sha256
        and item.get("token_sha256") == score_meta.get("token_sha256")
        and item.get("image_sha256") == score_meta.get("image_sha256")
        and item.get("query_chunk_views") == query_chunk_views
        and item.get("s4_query_batch") == query_batch
        and item.get("query_chunk_alignment_multiple") == alignment_multiple
        and item.get("query_chunk_aligned") is True
        and query_batch > 0
        and query_chunk_views >= query_batch
        and query_chunk_views % query_batch == 0
    )
    valid_comparison = bool(
        valid_metric_status
        and (
            both_values_undefined
            or (
                not both_undefined
                and np.isfinite(official_value)
                and np.isfinite(recomputed_value)
                and np.isfinite(difference)
                and difference >= 0.0
                and difference == abs(official_value - recomputed_value)
            )
        )
    )
    if not row_identity_valid or not valid_comparison:
        return False
    if item.get("status") == "ok":
        return bool(both_values_undefined or difference <= tolerance)
    if item.get("status") == "failed":
        return bool(not both_values_undefined and difference > tolerance)
    return False


def _failure_marker(progress_jsonl: Path, input_sha256: dict) -> Path:
    key = hashlib.sha256(
        json.dumps(input_sha256, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return Path(progress_jsonl).parent / f"parity_failure_{key}.json"


def fail_if_parity_failed(progress_jsonl: Path, input_sha256: dict) -> None:
    marker = _failure_marker(progress_jsonl, input_sha256)
    if marker.is_file():
        try:
            details = marker.read_text()
        except OSError:
            details = "failure marker exists but could not be read"
        raise RuntimeError(
            f"a concurrent S7 B0 parity shard already failed: {details}"
        )


def write_failure_marker(
    progress_jsonl: Path, input_sha256: dict, details: dict
) -> None:
    marker = _failure_marker(progress_jsonl, input_sha256)
    marker.parent.mkdir(parents=True, exist_ok=True)
    staged = marker.with_name(f"{marker.name}.{os.getpid()}.tmp")
    staged.write_text(json.dumps(details, sort_keys=True, default=str) + "\n")
    os.replace(staged, marker)


def _check_locked(
    *,
    manifest: Path,
    s4_artifact_manifest: Path,
    groups: Path,
    lineage: Path,
    data_dir: Path,
    s4_vit_dir: Path,
    s7_cache_dir: Path,
    official_table: Path,
    harness_dir: Path,
    metrics_dir: Path,
    lab_path: Path,
    hydra_repo: Path,
    scratch_dir: Path,
    progress_jsonl: Path,
    ledger: Path,
    central_ledger: Path,
    slot: int,
    shard: int | None,
    max_runtime_seconds: int,
    tolerance: float = 1e-6,
    pilot_only: bool = False,
    pilot_parity_summary: Path | None = None,
    lock_dir: Path,
    run_id: str,
    slot_started: float,
    deadline: float,
) -> dict:
    """Compare only stored B0 point scores to the official S4 metric."""
    import torch

    if not torch.cuda.is_available():
        raise ResourceGateDeferred("S7 B0 parity requires the authorized CUDA host")
    if not 60 <= max_runtime_seconds <= 3540:
        raise ValueError("max_runtime_seconds must be in [60,3540]")
    if not 0.0 < tolerance <= 1e-6:
        raise ValueError("parity tolerance must be in (0, 1e-6]")
    sys.path.insert(0, str(harness_dir.resolve()))
    import s4_vit4ts

    runtime_gate = assert_runtime_gate(s4_vit4ts=s4_vit4ts)
    torch.cuda.set_per_process_memory_fraction(s7_encoder.MEMORY_FRACTION)
    records, excluded = s7.build_cohort_metadata(manifest, groups, lineage)
    records = sorted(records, key=lambda row: str(row["id"]))
    if len(records) != 589 or len(excluded) != 11:
        raise ValueError("S7-A3 parity requires exactly 589 eligible and 11 excluded IDs")

    official = pd.read_csv(
        official_table, usecols=["id", "method", "VUS-PR"], dtype={"id": str}
    )
    manifest_frame = pd.read_csv(manifest, dtype={"id": str})
    metric_manifest = manifest_frame.set_index("id")
    expected_ids, official_by_id = validate_official_reference_table(
        records, excluded, official
    )
    if not expected_ids.issubset(official_by_id):
        raise ValueError("S4_BENCH PCW_x30 table misses eligible parity IDs")
    input_sha256 = s7_encoder.parity_input_sha256(
        manifest=manifest,
        s4_artifact_manifest=s4_artifact_manifest,
        groups=groups,
        lineage=lineage,
        official_table=official_table,
        harness_dir=harness_dir,
        metrics_dir=metrics_dir,
        lab_path=lab_path,
        hydra_repo=hydra_repo,
    )
    s4_manifest = s7_encoder.load_s4_artifact_manifest(s4_artifact_manifest)
    if expected_ids - set(s4_manifest["rows_by_id"]):
        raise ValueError("pinned S4_BENCH manifest misses eligible parity IDs")
    package_versions = s7_encoder.package_versions()
    code_dependencies = {"s4_nuisance.py": input_sha256["s4_nuisance"]}
    current_s4_code_sha = input_sha256["s4_vit4ts"]
    current_lab_sha = s7_encoder.file_sha256(lab_path)
    current_hydra_sha = source_tree_sha256(hydra_repo)
    current_stream_encoder_sha = s7_encoder.file_sha256(
        Path(__file__).with_name("encode_s7_stream.py")
    )
    current_stream_scores_sha = s7_encoder.file_sha256(
        Path(__file__).with_name("s7_streaming_scores.py")
    )
    current_s7_module_sha = s7_encoder.file_sha256(
        Path(__file__).with_name("s7_p1.py")
    )
    lengths_by_id = {
        sid: int(metric_manifest.loc[sid, "T"]) for sid in expected_ids
    }
    pilot_ids = set(
        s7_encoder.deterministic_pilot_ids(records, lengths_by_id)
    )
    assigned_ids = {
        str(row["id"])
        for row in s7_encoder.records_for_slot(
            records,
            slot,
            shard=shard,
            pilot_ids=pilot_ids if pilot_only else None,
        )
    }
    score_validation_ids = pilot_ids if pilot_only else expected_ids
    current_score_meta = {}
    artifact_meta_by_id = {}
    shared_provenance = set()
    for sid in sorted(expected_ids):
        manifest_row = s4_manifest["rows_by_id"][sid]
        (
            image_sha, _artifact, code_sha, commit, weight_sha, s4_meta,
        ) = official_image_hash(
            s4_vit_dir,
            sid,
            manifest_row=manifest_row,
            artifact_manifest_sha256=s4_manifest["sha256"],
            verify_output_sha256=sid in assigned_ids,
        )
        scoring_blocks = s7_encoder.validate_s4_artifact_metadata(
            {"id": sid, "series_length": lengths_by_id[sid]},
            s4_meta,
            image_sha=image_sha,
            artifact_profile=str(manifest_row["arm_profile"]),
            expected_package_versions=package_versions,
            expected_code_dependencies=code_dependencies,
        )
        artifact_meta_by_id[sid] = s4_meta
        if sid not in score_validation_ids:
            continue
        expected_provenance = {
            "encode_s7_stream_sha256": current_stream_encoder_sha,
            "s7_p1_sha256": current_s7_module_sha,
            "s7_encode_helpers_sha256": s7_encoder.file_sha256(
                Path(__file__).with_name("encode_s7_tokens.py")
            ),
            "s7_streaming_scores_sha256": current_stream_scores_sha,
            "lab_period_source_sha256": current_lab_sha,
            "hydra_source_sha256": current_hydra_sha,
            "manifest_sha256": s7_encoder.file_sha256(manifest),
            "groups_sha256": s7_encoder.file_sha256(groups),
            "lineage_sha256": s7_encoder.file_sha256(lineage),
            "s4_artifact_manifest_sha256": s4_manifest["sha256"],
            "s4_artifact_sha256": str(manifest_row["output_sha256"]).lower(),
            "s4_arm_profile": str(manifest_row["arm_profile"]),
            "s4_bench_code_sha256": code_sha,
            "s4_bench_code_dependencies_sha256":
                s4_meta.get("code_dependencies_sha256"),
            "s4_vit4ts_sha256": current_s4_code_sha,
            "raw_series_sha256": str(metric_manifest.loc[sid, "sha256"]),
            "upstream_commit": commit[:7],
            "weights_sha256": weight_sha,
            "package_versions": package_versions,
            "s4_scoring_blocks": scoring_blocks,
            "memory_fraction": s7_encoder.MEMORY_FRACTION,
        }
        score_meta, _b0 = load_score_store(
            s7_cache_dir,
            sid,
            expected_image_sha256=image_sha,
            verify_all_scores=False,
        )
        if score_meta.get("provenance") != expected_provenance:
            raise ValueError(f"{sid}: streamed score provenance is stale")
        checkpointing = score_meta.get("visual_checkpointing", {})
        query_batch = int(scoring_blocks["query_batch"])
        query_chunk_views = int(checkpointing.get("query_chunk_views", 0))
        if (
            score_meta.get("raw_series_sha256")
            != str(metric_manifest.loc[sid, "sha256"])
            or score_meta.get("s4_artifact_manifest_sha256")
            != s4_manifest["sha256"]
            or score_meta.get("s4_artifact_sha256")
            != str(manifest_row["output_sha256"]).lower()
            or score_meta.get("s4_arm_profile")
            != str(manifest_row["arm_profile"])
            or score_meta.get("s4_bench_code_sha256") != code_sha
            or score_meta.get("s4_scoring_blocks") != scoring_blocks
            or score_meta.get("memory_fraction")
            != s7_encoder.MEMORY_FRACTION
            or checkpointing.get("schema") != "s7-visual-query-chunk-v2"
            or int(checkpointing.get("query_batch", -1)) != query_batch
            or query_chunk_views < query_batch
            or query_chunk_views % query_batch != 0
            or checkpointing.get("query_chunk_aligned") is not True
            or int(checkpointing.get(
                "query_chunk_alignment_multiple", -1
            )) != query_chunk_views // query_batch
        ):
            raise ValueError(
                f"{sid}: streamed score/S4 provenance or query-chunk "
                "alignment mismatch"
            )
        current_score_meta[sid] = score_meta
        shared_provenance.add((
            score_meta.get("provenance", {}).get("encode_s7_stream_sha256"),
            score_meta.get("provenance", {}).get("s7_streaming_scores_sha256"),
            commit[:7],
            weight_sha,
            json.dumps(package_versions, sort_keys=True),
        ))
    if len(shared_provenance) > 1:
        raise ValueError("streaming encoder provenance changed within parity cohort")

    if not pilot_only:
        if pilot_parity_summary is None:
            raise ValueError("full parity mode requires --pilot-parity-summary")
        validate_pilot_stream_summary(
            pilot_parity_summary,
            pilot_ids=pilot_ids,
            expected_input_sha256=input_sha256,
            score_meta_by_id=current_score_meta,
            tolerance=tolerance,
        )

    metric_by_id = {
        sid: metric_manifest.loc[sid].to_dict()
        for sid in metric_manifest.index.astype(str)
    }
    expected_b0_score_sha256 = {
        sid: current_score_meta[sid]["point_scores"]["B0"][
            "point_score_sha256"
        ]
        for sid in current_score_meta
    }
    score_metric = s7.official_metric_fn(
        data_dir,
        metric_by_id,
        expected_b0_score_sha256=expected_b0_score_sha256,
        harness_dir=metrics_dir,
        metric_scope="b0_parity",
        method_name="S7_B0_endpoint_parity",
    )

    progress_by_id = {}
    if progress_jsonl.is_file():
        for line in progress_jsonl.read_text().splitlines():
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            sid = str(item.get("id", "")) if isinstance(item, dict) else ""
            meta = current_score_meta.get(sid)
            if (
                meta is not None
                and valid_progress_row(item, sid, meta, input_sha256, tolerance)
            ):
                progress_by_id[sid] = item

    assigned_records = s7_encoder.records_for_slot(
        records,
        slot,
        shard=shard,
        pilot_ids=pilot_ids if pilot_only else None,
    )
    started = slot_started
    score_wall_seconds = 0.0
    active_sid = None
    slot_pause_reason = None
    initial_disk_gate = reserve_disk_space(
        central_ledger=central_ledger,
        lock_dir=lock_dir,
        run_id=run_id,
        cache_dir=s7_cache_dir,
        scratch_dir=scratch_dir,
        required_cache_bytes=0,
        scratch_reserve_bytes=0,
    )
    try:
        for cohort_row in assigned_records:
            if pilot_only:
                fail_if_parity_failed(progress_jsonl, input_sha256)
            sid = str(cohort_row["id"])
            active_sid = sid
            if sid in progress_by_id:
                continue
            if time.monotonic() + PARITY_FINALIZE_RESERVE_SECONDS >= deadline:
                break
            meta = current_score_meta[sid]
            started_row = {
                "agent": "S7_P1_B0_PARITY",
                "record_type": "per_series_started",
                "run_id": run_id,
                "host": "kuo",
                "slot": slot,
                "id": sid,
                "status": "started",
                "token_sha256": meta["token_sha256"],
                "image_sha256": meta["image_sha256"],
                "input_sha256": input_sha256,
                "recorded_utc": utc_now(),
            }
            append_jsonl(ledger, started_row)
            append_jsonl(central_ledger, started_row)
            try:
                assert_runtime_gate(current_pid=os.getpid(), s4_vit4ts=s4_vit4ts)
            except RuntimeError as exc:
                raise ResourceGateDeferred(
                    f"{sid}: runtime gate deferred parity: {exc}"
                ) from exc
            if free_available_gib() < 20 or free_available_bytes() < (
                20 * (1 << 30) + PARITY_RAM_RESERVE_BYTES
            ):
                raise ResourceGateDeferred(f"{sid}: parity RAM gate failed")
            disk_gate = reserve_disk_space(
                central_ledger=central_ledger,
                lock_dir=lock_dir,
                run_id=run_id,
                cache_dir=s7_cache_dir,
                scratch_dir=scratch_dir,
                required_cache_bytes=0,
                scratch_reserve_bytes=0,
            )
            score_started = time.perf_counter()
            score_meta, b0_points = load_score_store(
                s7_cache_dir,
                sid,
                expected_image_sha256=meta["image_sha256"],
                expected_token_sha256=meta["token_sha256"],
                verify_all_scores=False,
            )
            metric = score_metric(sid, b0_points, arm="B0")
            actual = float(metric.get("VUS-PR", np.nan))
            expected = float(official_by_id[sid])
            actual_undefined = not np.isfinite(actual)
            expected_undefined = not np.isfinite(expected)
            metric_status = str(metric.get("metric_status", ""))
            valid_status = (
                metric_status == "ok" and not actual_undefined
            ) or (
                metric_status == "undefined_no_positive_events"
                and actual_undefined
            )
            if actual_undefined != expected_undefined or not valid_status:
                difference = float("inf")
            elif actual_undefined:
                difference = 0.0
            else:
                difference = abs(actual - expected)
            elapsed = time.perf_counter() - score_started
            score_wall_seconds += elapsed
            result_row = {
                "record_type": "per_series",
                "run_id": run_id,
                "host": "kuo",
                "slot": slot,
                "status": (
                    "ok" if valid_status and difference <= tolerance else "failed"
                ),
                "id": sid,
                "official_S4_BENCH_PCW_x30_VUS-PR": expected,
                "recomputed_S7_B0_VUS-PR": actual,
                "absolute_difference": difference,
                "both_undefined": bool(actual_undefined and expected_undefined),
                "metric_status": metric_status,
                "metric_arm": "B0",
                "token_sha256": meta["token_sha256"],
                "image_sha256": meta["image_sha256"],
                "b0_point_score_sha256": meta["point_scores"]["B0"][
                    "point_score_sha256"
                ],
                "b0_grid_sha256": meta["grid_sha256_by_variant_and_scale"][
                    "B0@pcw_k1"
                ],
                "input_sha256": input_sha256,
                "s4_bench_image_sha256": meta["image_sha256"],
                "s4_artifact_manifest_sha256": s4_manifest["sha256"],
                "s4_artifact_sha256": meta["s4_artifact_sha256"],
                "s4_arm_profile": meta["s4_arm_profile"],
                "s4_bench_code_sha256": meta["s4_bench_code_sha256"],
                "score_wall_seconds": elapsed,
                "query_chunk_views": int(
                    meta["visual_checkpointing"]["query_chunk_views"]
                ),
                "s4_query_batch": int(
                    meta["visual_checkpointing"]["query_batch"]
                ),
                "query_chunk_alignment_multiple": int(
                    meta["visual_checkpointing"][
                        "query_chunk_alignment_multiple"
                    ]
                ),
                "query_chunk_aligned": True,
                "disk_gate": disk_gate,
                "recorded_utc": utc_now(),
            }
            append_jsonl(progress_jsonl, result_row)
            append_jsonl(ledger, result_row)
            append_jsonl(central_ledger, {
                **result_row, "agent": "S7_P1_B0_PARITY",
            })
            progress_by_id[sid] = result_row
            if result_row["status"] != "ok":
                if pilot_only:
                    write_failure_marker(
                        progress_jsonl,
                        input_sha256,
                        {
                            "id": sid,
                            "status": result_row["status"],
                            "absolute_difference": difference,
                            "metric_status": metric_status,
                            "run_id": run_id,
                            "recorded_utc": utc_now(),
                        },
                    )
                    raise RuntimeError(
                        f"{sid}: B0 endpoint parity failed; stopping immediately"
                    )
            del b0_points

        if progress_jsonl.is_file():
            for line in progress_jsonl.read_text().splitlines():
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                sid = str(item.get("id", "")) if isinstance(item, dict) else ""
                meta = current_score_meta.get(sid)
                if meta is not None and valid_progress_row(
                    item, sid, meta, input_sha256, tolerance
                ):
                    progress_by_id[sid] = item
        rows = [
            progress_by_id[sid]
            for sid in (str(row["id"]) for row in records)
            if sid in progress_by_id
        ]
    except (SlotDeadlineExceeded, ResourceGateDeferred) as exc:
        slot_pause_reason = repr(exc)
        timeout_row = {
            "agent": "S7_P1_B0_PARITY",
            "record_type": (
                "slot_paused_deadline"
                if isinstance(exc, SlotDeadlineExceeded)
                else "slot_paused_resource"
            ),
            "run_id": run_id,
            "host": "kuo",
            "slot": slot,
            "id": active_sid,
            "status": "paused",
            "input_sha256": input_sha256,
            "error": slot_pause_reason,
            "recorded_utc": utc_now(),
        }
        append_jsonl(ledger, timeout_row)
        append_jsonl(central_ledger, timeout_row)
        rows = [
            progress_by_id[sid]
            for sid in (str(row["id"]) for row in records)
            if sid in progress_by_id
        ]
    except Exception as exc:
        write_failure_marker(
            progress_jsonl,
            input_sha256,
            {
                "id": active_sid,
                "status": "failed",
                "error": repr(exc),
                "run_id": run_id,
                "recorded_utc": utc_now(),
            },
        )
        failure_row = {
            "agent": "S7_P1_B0_PARITY",
            "record_type": "per_series_failure",
            "run_id": run_id,
            "host": "kuo",
            "slot": slot,
            "id": active_sid,
            "status": "failed",
            "input_sha256": input_sha256,
            "error": repr(exc),
            "traceback": traceback.format_exc(),
            "recorded_utc": utc_now(),
        }
        append_jsonl(ledger, failure_row)
        append_jsonl(central_ledger, failure_row)
        raise

    diffs = np.asarray([
        row["absolute_difference"]
        for row in rows
        if not row["both_undefined"] or row.get("status") != "ok"
    ], dtype=np.float64)
    failed = [
        row for row in rows
        if row.get("status") != "ok"
        or (
            not row["both_undefined"]
            and (
                not np.isfinite(row["absolute_difference"])
                or row["absolute_difference"] > tolerance
            )
        )
    ]
    return {
        "status": (
            "pilot" if pilot_only and len(rows) == len(pilot_ids) and not failed
            else "paused" if len(rows) != len(records)
            else "passed" if not failed else "failed"
        ),
        "scope": "589 lineage-eligible S7 IDs; B0 parity only",
        "method": "S7-A3 streamed B0 float32 point scores -> official VUS-PR",
        "official_metric": "stage4/harness/s4_metrics.py::evaluate_one VUS-PR whole_series",
        "tolerance": float(tolerance),
        "n_compared_ids": len(rows),
        "n_lineage_excluded_ids": len(excluded),
        "n_defined": int(sum(not row["both_undefined"] for row in rows)),
        "n_undefined_both": int(sum(row["both_undefined"] for row in rows)),
        "max_absolute_difference": float(diffs.max()) if len(diffs) else 0.0,
        "mean_absolute_difference": float(diffs.mean()) if len(diffs) else 0.0,
        "n_over_tolerance": int(sum(
            row.get("metric_status") == "ok"
            and row.get("status") == "failed"
            and not row["both_undefined"]
            and row["absolute_difference"] > tolerance
            for row in rows
        )),
        "n_metric_errors": int(sum(
            row.get("metric_status") not in {
                "ok", "undefined_no_positive_events"
            }
            for row in rows
        )),
        "failed_ids": [row["id"] for row in failed],
        "score_wall_seconds": float(score_wall_seconds),
        "cumulative_score_wall_seconds": float(sum(
            float(row.get("score_wall_seconds", 0.0)) for row in rows
        )),
        "total_wall_seconds": float(time.perf_counter() - started),
        "device": torch.cuda.get_device_name(0),
        "memory_fraction": s7_encoder.MEMORY_FRACTION,
        "query_chunk_alignment_by_id": {
            str(row["id"]): {
                "query_chunk_views": int(row["query_chunk_views"]),
                "s4_query_batch": int(row["s4_query_batch"]),
                "alignment_multiple": int(
                    row["query_chunk_alignment_multiple"]
                ),
                "aligned": bool(row["query_chunk_aligned"]),
            }
            for row in rows
        },
        "runtime_gate": runtime_gate,
        "host": "kuo",
        "slot": slot,
        "n_pending_ids": (
            len(pilot_ids) - len(rows) if pilot_only else len(records) - len(rows)
        ),
        "pilot_only": bool(pilot_only),
        "pilot_ids": sorted(pilot_ids),
        "initial_disk_gate": initial_disk_gate,
        "slot_pause_reason": slot_pause_reason,
        "input_sha256": input_sha256,
        "s4_artifact_manifest_sha256": s4_manifest["sha256"],
        "s4_artifact_profile_counts": s4_manifest["profile_counts"],
        "per_series_B0_only": rows,
    }

def check(
    *,
    manifest: Path,
    s4_artifact_manifest: Path | None = None,
    groups: Path,
    lineage: Path,
    data_dir: Path,
    s4_vit_dir: Path,
    s7_cache_dir: Path,
    official_table: Path,
    harness_dir: Path,
    metrics_dir: Path,
    lab_path: Path | None = None,
    hydra_repo: Path | None = None,
    scratch_dir: Path,
    progress_jsonl: Path,
    ledger: Path,
    central_ledger: Path,
    slot: int,
    shard: int | None = None,
    max_runtime_seconds: int,
    tolerance: float = 1e-6,
    pilot_only: bool = False,
    pilot_parity_summary: Path | None = None,
) -> dict:
    """Hold the canonical slot for all preflight, scoring, and finalization."""
    try:
        s7_encoder.assert_kuo_host()
    except RuntimeError as exc:
        raise ResourceGateDeferred(str(exc)) from exc
    if not 60 <= max_runtime_seconds <= 3540:
        raise ValueError("max_runtime_seconds must be in [60,3540]")
    if not 0.0 < tolerance <= 1e-6:
        raise ValueError("parity tolerance must be in (0, 1e-6]")
    central_ledger = s7_encoder.validate_central_ledger(central_ledger)
    if not pilot_only and pilot_parity_summary is None:
        raise ValueError("full parity mode requires --pilot-parity-summary")
    if lab_path is None or hydra_repo is None:
        raise ValueError("streamed parity requires --lab-path and --hydra-repo")
    lab_path = Path(lab_path).expanduser().resolve(strict=True)
    hydra_repo = Path(hydra_repo).expanduser().resolve(strict=True)
    if s4_artifact_manifest is None:
        s4_artifact_manifest = s7_encoder.default_s4_artifact_manifest_path(
            s4_vit_dir
        )
    s4_artifact_manifest = Path(s4_artifact_manifest).expanduser().resolve(
        strict=True
    )
    run_id = f"{int(time.time())}-slot{slot}-{os.getpid()}"
    lock_dir = acquire_shared_gpu_slot(
        central_ledger,
        slot,
        agent="S7_P1_B0_PARITY",
        run_id=run_id,
        max_runtime_seconds=max_runtime_seconds,
        memory_fraction=s7_encoder.MEMORY_FRACTION,
    )
    slot_started = time.monotonic()
    deadline = slot_started + max_runtime_seconds
    restore_deadline = arm_slot_deadline(deadline)
    try:
        start_row = {
            "agent": "S7_P1_B0_PARITY",
            "record_type": "slot_started",
            "run_id": run_id,
            "host": "kuo",
            "slot": slot,
            "pid": os.getpid(),
            "started_utc": utc_now(),
            "max_runtime_seconds": max_runtime_seconds,
            "pilot_only": bool(pilot_only),
        }
        append_jsonl(ledger, start_row)
        append_jsonl(central_ledger, start_row)
        return _check_locked(
            manifest=manifest,
            s4_artifact_manifest=s4_artifact_manifest,
            groups=groups,
            lineage=lineage,
            data_dir=data_dir,
            s4_vit_dir=s4_vit_dir,
            s7_cache_dir=s7_cache_dir,
            official_table=official_table,
            harness_dir=harness_dir,
            metrics_dir=metrics_dir,
            lab_path=lab_path,
            hydra_repo=hydra_repo,
            scratch_dir=scratch_dir,
            progress_jsonl=progress_jsonl,
            ledger=ledger,
            central_ledger=central_ledger,
            slot=slot,
            shard=shard,
            max_runtime_seconds=max_runtime_seconds,
            tolerance=tolerance,
            pilot_only=pilot_only,
            pilot_parity_summary=pilot_parity_summary,
            lock_dir=lock_dir,
            run_id=run_id,
            slot_started=slot_started,
            deadline=deadline,
        )
    finally:
        try:
            if Path(scratch_dir).exists():
                update_slot_reservation(
                    lock_dir,
                    run_id=run_id,
                    scratch_reserve_bytes=0,
                    scratch_device=int(os.stat(scratch_dir).st_dev),
                )
        except (OSError, RuntimeError, ValueError, KeyError):
            pass
        release_shared_gpu_slot(lock_dir, run_id=run_id)
        restore_deadline()


def _record_path(data_dir: Path, sid: str) -> Path:
    key = hashlib.sha256(sid.encode("utf-8")).hexdigest()[:24]
    path = data_dir / f"{key}.npz"
    return path if path.is_file() else data_dir / key / "series.npz"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--groups", type=Path, required=True)
    parser.add_argument("--lineage", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--s4-vit-dir", type=Path, required=True)
    parser.add_argument("--s4-artifact-manifest", type=Path)
    parser.add_argument(
        "--score-dir", "--s7-cache-dir", dest="s7_cache_dir",
        type=Path, required=True,
    )
    parser.add_argument("--official-table", type=Path, required=True)
    parser.add_argument("--harness-dir", type=Path, required=True)
    parser.add_argument("--metrics-dir", type=Path, required=True)
    parser.add_argument("--lab-path", type=Path, required=True)
    parser.add_argument("--hydra-repo", type=Path, required=True)
    parser.add_argument("--scratch-dir", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-csv", type=Path, required=True)
    parser.add_argument("--progress-jsonl", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--central-ledger", type=Path, required=True)
    parser.add_argument("--pilot-parity-summary", type=Path)
    parser.add_argument("--slot", type=int, choices=range(6), required=True)
    parser.add_argument(
        "--shard",
        type=int,
        choices=range(6),
        help="full-cohort work shard; defaults to --slot",
    )
    parser.add_argument("--max-runtime-seconds", type=int, default=3300)
    parser.add_argument(
        "--pilot-only",
        action="store_true",
        help="run only the preregistered deterministic five-ID parity pilot",
    )
    args = parser.parse_args()
    try:
        s7_encoder.assert_kuo_host()
        args.central_ledger = s7_encoder.validate_central_ledger(
            args.central_ledger
        )
    except (RuntimeError, FileNotFoundError, ValueError) as exc:
        print(json.dumps({
            "status": "failed_preflight",
            "host": s7_encoder.socket.gethostname(),
            "error": repr(exc),
        }, sort_keys=True))
        return 1
    if not args.pilot_only and args.pilot_parity_summary is None:
        parser.error("full mode requires --pilot-parity-summary")
    for name in (
        "manifest", "groups", "lineage", "data_dir", "s4_vit_dir",
        "official_table", "harness_dir", "metrics_dir", "lab_path",
        "hydra_repo",
    ):
        setattr(args, name, getattr(args, name).expanduser().resolve(strict=True))
    if args.s4_artifact_manifest is None:
        args.s4_artifact_manifest = (
            s7_encoder.default_s4_artifact_manifest_path(args.s4_vit_dir)
        )
    args.s4_artifact_manifest = args.s4_artifact_manifest.expanduser().resolve(
        strict=True
    )
    for name in (
        "s7_cache_dir", "scratch_dir", "out_json", "out_csv",
        "progress_jsonl", "ledger",
    ):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    if args.pilot_parity_summary is not None:
        args.pilot_parity_summary = args.pilot_parity_summary.expanduser()
    args.scratch_dir.mkdir(parents=True, exist_ok=True)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    try:
        result = check(
            manifest=args.manifest,
            groups=args.groups,
            lineage=args.lineage,
            data_dir=args.data_dir,
            s4_vit_dir=args.s4_vit_dir,
            s4_artifact_manifest=args.s4_artifact_manifest,
            s7_cache_dir=args.s7_cache_dir,
            official_table=args.official_table,
            harness_dir=args.harness_dir,
            metrics_dir=args.metrics_dir,
            lab_path=args.lab_path,
            hydra_repo=args.hydra_repo,
            scratch_dir=args.scratch_dir,
            progress_jsonl=args.progress_jsonl,
            ledger=args.ledger,
            central_ledger=args.central_ledger,
            slot=args.slot,
            shard=args.shard,
            max_runtime_seconds=args.max_runtime_seconds,
            pilot_only=args.pilot_only,
            pilot_parity_summary=args.pilot_parity_summary,
        )
    except Exception as exc:
        failure_status = (
            "paused"
            if isinstance(exc, (SlotDeadlineExceeded, ResourceGateDeferred))
            else "failed"
        )
        failure = {
            "status": failure_status,
            "scope": "589 lineage-eligible S7 pool IDs",
            "error": repr(exc),
            "host": s7_encoder.socket.gethostname(),
            "slot": args.slot,
            "input_sha256": s7_encoder.parity_input_sha256(
                manifest=args.manifest,
                s4_artifact_manifest=args.s4_artifact_manifest,
                groups=args.groups,
                lineage=args.lineage,
                official_table=args.official_table,
                harness_dir=args.harness_dir,
                metrics_dir=args.metrics_dir,
                lab_path=args.lab_path,
                hydra_repo=args.hydra_repo,
            ),
            "recorded_utc": utc_now(),
        }
        args.out_json.write_text(
            json.dumps(failure, indent=2, sort_keys=True, allow_nan=True) + "\n"
        )
        failed_summary = {
            "agent": "S7_P1_B0_PARITY",
            "record_type": "slot_summary",
            "host": "kuo",
            "slot": args.slot,
            "status": failure_status,
            "error": repr(exc),
            "recorded_utc": utc_now(),
        }
        append_jsonl(args.ledger, failed_summary)
        append_jsonl(args.central_ledger, failed_summary)
        print(json.dumps(failure, sort_keys=True, allow_nan=True))
        return 2 if failure_status == "paused" else 1
    args.out_json.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=True) + "\n"
    )
    pd.DataFrame(result.pop("per_series_B0_only")).to_csv(
        args.out_csv, index=False
    )
    summary_row = {
        "agent": "S7_P1_B0_PARITY",
        "record_type": "slot_summary",
        "host": "kuo",
        "slot": args.slot,
        "status": result["status"],
        "n_compared_ids": result["n_compared_ids"],
        "n_pending_ids": result["n_pending_ids"],
        "max_absolute_difference": result["max_absolute_difference"],
        "n_over_tolerance": result["n_over_tolerance"],
        "total_wall_seconds": result["total_wall_seconds"],
        "recorded_utc": utc_now(),
    }
    append_jsonl(args.ledger, summary_row)
    append_jsonl(args.central_ledger, summary_row)
    print(json.dumps(
        {key: value for key, value in result.items()},
        sort_keys=True, allow_nan=True,
    ))
    return (
        0 if result["status"] in {"passed", "pilot"}
        else 2 if result["status"] == "paused"
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
