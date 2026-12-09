#!/usr/bin/env python3
"""End-to-end S7 B0-only parity: tokens through official whole-series VUS-PR."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

import s7_p1 as s7
import encode_s7_tokens as s7_encoder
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
    token_cache_upper_bound,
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
    token_meta: dict,
    input_sha256: dict,
    tolerance: float,
) -> bool:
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
    return bool(
        item.get("record_type") == "per_series"
        and str(item.get("id", "")) == sid
        and item.get("status") == "ok"
        and item.get("input_sha256") == input_sha256
        and item.get("token_sha256") == token_meta.get("token_sha256")
        and item.get("image_sha256") == token_meta.get("image_sha256")
        and valid_metric_status
        and (
            both_values_undefined
            or (
                not both_undefined
                and np.isfinite(official_value)
                and np.isfinite(recomputed_value)
                and np.isfinite(difference)
                and difference >= 0.0
                and difference == abs(official_value - recomputed_value)
                and difference <= tolerance
            )
        )
    )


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
    scratch_dir: Path,
    progress_jsonl: Path,
    ledger: Path,
    central_ledger: Path,
    slot: int,
    max_runtime_seconds: int,
    tolerance: float = 1e-6,
    pilot_only: bool = False,
    pilot_parity_summary: Path | None = None,
    lock_dir: Path,
    run_id: str,
    slot_started: float,
    deadline: float,
) -> dict:
    import torch

    if not torch.cuda.is_available():
        raise ResourceGateDeferred("S7 B0 endpoint parity requires CUDA")
    if not 60 <= max_runtime_seconds <= 3540:
        raise ValueError("max_runtime_seconds must be in [60,3540]")
    if not 0.0 < tolerance <= 1e-6:
        raise ValueError("parity tolerance must be in (0, 1e-6]")
    sys.path.insert(0, str(harness_dir.resolve()))
    import s4_vit4ts

    try:
        runtime_gate = assert_runtime_gate(s4_vit4ts=s4_vit4ts)
    except RuntimeError as exc:
        raise ResourceGateDeferred(
            f"initial runtime gate blocked parity: {exc}"
        ) from exc
    torch.cuda.set_per_process_memory_fraction(0.08)
    torch.backends.cuda.matmul.allow_tf32 = False
    records, excluded = s7.build_cohort_metadata(manifest, groups, lineage)
    records = sorted(records, key=lambda row: str(row["id"]))
    if len(records) != 589 or len(excluded) != 11:
        raise ValueError(
            "S7-A1 parity requires exactly 589 eligible and 11 excluded IDs"
        )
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
    )
    current_s4_code_sha = input_sha256["s4_vit4ts"]
    provenance = set()
    current_token_meta = {}
    s4_artifact_meta_by_id = {}
    s4_manifest = s7_encoder.load_s4_artifact_manifest(
        s4_artifact_manifest
    )
    if expected_ids - set(s4_manifest["rows_by_id"]):
        raise ValueError("pinned S4_BENCH manifest misses eligible parity IDs")
    runtime_package_versions = s7_encoder.package_versions()
    runtime_code_dependencies = {
        "s4_nuisance.py": input_sha256["s4_nuisance"],
    }
    current_s7_module_shas = {
        "s7_p1_sha256": input_sha256["s7_p1"],
        "token_cache_format_sha256": input_sha256["token_cache_format"],
    }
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
            pilot_ids=pilot_ids if pilot_only else None,
        )
    }
    token_validation_ids = pilot_ids if pilot_only else expected_ids
    record_by_id = {str(row["id"]): row for row in records}
    for sid in sorted(expected_ids):
        artifact_manifest_row = s4_manifest["rows_by_id"].get(sid)
        if artifact_manifest_row is None:
            raise ValueError(f"{sid}: missing from pinned S4_BENCH manifest")
        (
            image_sha, _artifact, code_sha, commit, weight_sha, s4_meta,
        ) = official_image_hash(
            s4_vit_dir,
            sid,
            manifest_row=artifact_manifest_row,
            artifact_manifest_sha256=s4_manifest["sha256"],
            verify_output_sha256=sid in assigned_ids,
        )
        scoring_blocks = s7_encoder.validate_s4_artifact_metadata(
            {"id": sid, "series_length": lengths_by_id[sid]},
            s4_meta,
            image_sha=image_sha,
            artifact_profile=str(artifact_manifest_row["arm_profile"]),
            expected_package_versions=runtime_package_versions,
            expected_code_dependencies=runtime_code_dependencies,
        )
        render = s4_meta["render_settings"]
        s4_artifact_meta_by_id[sid] = s4_meta
        if sid not in token_validation_ids:
            continue
        token_path = s7.stage7_token_path(s7_cache_dir, sid)
        meta_path = token_path.with_name("meta.json")
        if not token_path.is_file() or not meta_path.is_file():
            raise FileNotFoundError(f"{sid}: incomplete Stage 7 token cache")
        meta = json.loads(meta_path.read_text())
        if (
            meta.get("id") != sid
            or meta.get("token_source")
            != "S4_BENCH.s4_vit4ts.encode_image.layer12.P"
            or meta.get("image_sha256") != image_sha
            or meta.get("s4_bench_image_sha256") != image_sha
            or meta.get("s4_bench_code_sha256") != code_sha
            or meta.get("s4_bench_code_dependencies_sha256")
            != s4_meta.get("code_dependencies_sha256")
            or meta.get("s4_artifact_manifest_sha256")
            != s4_manifest["sha256"]
            or meta.get("s4_artifact_sha256")
            != s4_meta["_s7_artifact_sha256"]
            or meta.get("s4_arm_profile")
            != artifact_manifest_row["arm_profile"]
            or meta.get("s4_manifest_status")
            != artifact_manifest_row["status"]
            or meta.get("s4_source_id")
            != artifact_manifest_row.get("source_id")
            or meta.get("s4_vit4ts_sha256") != current_s4_code_sha
            or meta.get("s4_bench_upstream_commit") != commit
            or meta.get("s4_bench_weights_sha256") != weight_sha
        ):
            raise ValueError(f"{sid}: token/S4_BENCH provenance mismatch")
        encoder_sha = meta.get("s7_encode_script_sha256")
        token_package_versions = meta.get("package_versions")
        if (
            not isinstance(encoder_sha, str)
            or len(encoder_sha) != 64
            or int(meta.get("encode_batch_size", -1)) != 32
            or float(meta.get("memory_fraction", -1.0)) != 0.08
            or not isinstance(token_package_versions, dict)
            or token_package_versions != runtime_package_versions
            or meta.get("s4_package_versions") != s4_meta.get("package_versions")
            or meta.get("s4_scoring_blocks") != scoring_blocks
            or any(
                meta.get(key) != value
                for key, value in current_s7_module_shas.items()
            )
            or meta.get("s7_encode_script_sha256")
            != input_sha256["s7_encoder"]
        ):
            raise ValueError(f"{sid}: incomplete Stage 7 encoder provenance")
        if (
            str(record_by_id[sid]["dataset"])
            == "UCR-Archive-2021"
            and lengths_by_id[sid] <= 30_000
        ):
            diagnostic = meta.get("s4_saved_token12_diagnostic", {})
            if (
                diagnostic.get("status") != "compared"
                or float(
                    diagnostic.get("fraction_equal_after_fp16_rounding", -1.0)
                ) != 1.0
            ):
                raise ValueError(
                    f"{sid}: saved S4_BENCH token12 equivalence diagnostic failed"
                )
        provenance.add((
            commit,
            weight_sha,
            encoder_sha,
            int(meta["encode_batch_size"]),
            json.dumps(token_package_versions, sort_keys=True),
        ))
        current_token_meta[sid] = meta

    if not pilot_only:
        if pilot_parity_summary is None:
            raise ValueError(
                "full parity mode requires --pilot-parity-summary"
            )
        s7_encoder.validate_pilot_parity_summary(
            pilot_parity_summary,
            pilot_ids=pilot_ids,
            expected_input_sha256=input_sha256,
            token_meta_by_id={
                sid: current_token_meta[sid] for sid in pilot_ids
            },
            tolerance=tolerance,
        )
    if len(provenance) != 1:
        raise ValueError("S7 token encoder provenance is not uniform across cohort")
    metric_by_id = {
        sid: metric_manifest.loc[sid].to_dict()
        for sid in metric_manifest.index.astype(str)
    }
    # The scoring/readout implementation is the exact S4_BENCH snapshot;
    # the shared official metrics module lives in stage4/harness.
    score_metric = s7.official_metric_fn(
        data_dir, metric_by_id, harness_dir=metrics_dir,
        method_name="S7_B0_endpoint_parity",
    )

    progress_by_id = {}
    if progress_jsonl.is_file():
        try:
            progress_lines = progress_jsonl.read_text().splitlines()
        except OSError:
            progress_lines = []
        for line in progress_lines:
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if (
                not isinstance(item, dict)
                or item.get("record_type") != "per_series"
                or not item.get("id")
            ):
                continue
            sid = str(item["id"])
            if sid not in current_token_meta:
                continue
            meta = current_token_meta[sid]
            if valid_progress_row(item, sid, meta, input_sha256, tolerance):
                progress_by_id[sid] = item

    assigned_records = s7_encoder.records_for_slot(
        records,
        slot,
        pilot_ids=pilot_ids if pilot_only else None,
    )
    run_started_utc = utc_now()
    try:
        s7_cache_dir.mkdir(parents=True, exist_ok=True)
        max_slot_scratch = max(
            (
                (
                    len(s4_artifact_meta_by_id[str(row["id"])]
                        ["render_settings"]["view_starts"])
                    * 225 * 896 * 4 * 3
                )
                + (
                    len(s4_artifact_meta_by_id[str(row["id"])]
                        ["render_settings"]["view_starts"])
                    * 225 * 4
                )
                for row in assigned_records
            ),
            default=0,
        )
        try:
            initial_disk_gate = reserve_disk_space(
                central_ledger=central_ledger,
                lock_dir=lock_dir,
                run_id=run_id,
                cache_dir=s7_cache_dir,
                scratch_dir=scratch_dir,
                required_cache_bytes=0,
                scratch_reserve_bytes=max_slot_scratch,
            )
        except RuntimeError as exc:
            raise ResourceGateDeferred(
                f"initial disk gate blocked parity: {exc}"
            ) from exc
        try:
            runtime_gate = assert_runtime_gate(
                current_pid=os.getpid(), s4_vit4ts=s4_vit4ts
            )
        except RuntimeError as exc:
            raise ResourceGateDeferred(
                f"initial locked runtime gate blocked parity: {exc}"
            ) from exc
    except Exception:
        raise
    started = slot_started
    finalize_reserve_seconds = min(
        PARITY_FINALIZE_RESERVE_SECONDS,
        max(30, max_runtime_seconds // 4),
    )
    score_wall_seconds = 0.0
    active_sid = None
    slot_pause_reason = None
    try:
        for cohort_row in assigned_records:
            fail_if_parity_failed(progress_jsonl, input_sha256)
            sid = str(cohort_row["id"])
            active_sid = sid
            if sid in progress_by_id:
                continue
            if time.monotonic() + finalize_reserve_seconds >= deadline:
                break
            started_row = {
                "agent": "S7_P1_B0_PARITY",
                "record_type": "per_series_started",
                "run_id": run_id,
                "host": "kuo",
                "slot": slot,
                "id": sid,
                "status": "started",
                "token_sha256": current_token_meta[sid]["token_sha256"],
                "image_sha256": current_token_meta[sid]["image_sha256"],
                "input_sha256": input_sha256,
                "started_utc": utc_now(),
            }
            append_jsonl(ledger, started_row)
            append_jsonl(central_ledger, started_row)
            try:
                runtime_gate = assert_runtime_gate(
                    current_pid=os.getpid(), s4_vit4ts=s4_vit4ts
                )
            except RuntimeError as exc:
                raise ResourceGateDeferred(
                    f"{sid}: runtime gate deferred parity: {exc}"
                ) from exc
            available_bytes = free_available_bytes()
            minimum_memory_bytes = (
                20 * (1 << 30) + PARITY_RAM_RESERVE_BYTES
            )
            if (
                free_available_gib() < 20
                or available_bytes < minimum_memory_bytes
            ):
                raise ResourceGateDeferred(
                    f"{sid}: RAM footprint gate failed "
                    f"(available={available_bytes}, "
                    f"required={minimum_memory_bytes})"
                )
            artifact_meta = s4_artifact_meta_by_id[sid]
            n_views_expected = len(
                artifact_meta["render_settings"]["view_starts"]
            )
            token_bytes = n_views_expected * 225 * 896 * 4
            grid_bytes = n_views_expected * 225 * 4
            try:
                series_disk_gate = reserve_disk_space(
                    central_ledger=central_ledger,
                    lock_dir=lock_dir,
                    run_id=run_id,
                    cache_dir=s7_cache_dir,
                    scratch_dir=scratch_dir,
                    required_cache_bytes=0,
                    scratch_reserve_bytes=3 * token_bytes + grid_bytes,
                )
            except RuntimeError as exc:
                deferred = {
                    "agent": "S7_P1_B0_PARITY",
                    "record_type": "resource_deferred",
                    "run_id": run_id,
                    "host": "kuo",
                    "slot": slot,
                    "id": sid,
                    "status": "paused",
                    "error": repr(exc),
                    "recorded_utc": utc_now(),
                }
                append_jsonl(ledger, deferred)
                append_jsonl(central_ledger, deferred)
                raise ResourceGateDeferred(
                    f"{sid}: disk gate deferred parity: {exc}"
                ) from exc
            checkpoint = (
                scratch_dir / "b0_parity"
                / hashlib.sha256(sid.encode()).hexdigest()[:24]
            )
            checkpoint.mkdir(parents=True, exist_ok=True)
            decoded_path = checkpoint / "decoded_tokens.npy"
            tokens, starts, token_meta = s7.load_stage7_token(
                s7_cache_dir, sid, scratch_path=decoded_path
            )
            (
                expected_image_sha, s4_artifact, _code_sha, _commit,
                _weight_sha, artifact_meta,
            ) = official_image_hash(
                s4_vit_dir,
                sid,
                manifest_row=s4_manifest["rows_by_id"][sid],
                artifact_manifest_sha256=s4_manifest["sha256"],
            )
            if token_meta.get("image_sha256") != expected_image_sha:
                raise RuntimeError(
                    f"{sid}: Stage 7 token image SHA-256 differs from S4_BENCH meta"
                )
            source = metric_manifest.loc[sid]
            record = s4_vit4ts.load_series(
                _record_path(data_dir, sid),
                include_all=False,
                metadata={
                    "source_dataset": cohort_row["dataset"],
                    "source_file": source["source_file"],
                },
            )
            if str(record["id"].item()) != sid:
                raise ValueError(f"{sid}: S4 data record ID mismatch")
            raw_sha = str(record["sha256"].item())
            if (
                token_meta.get("raw_series_sha256") != raw_sha
                or str(source["sha256"]) != raw_sha
            ):
                raise ValueError(f"{sid}: token cache raw-series SHA-256 mismatch")
            x = np.asarray(record["x"], dtype=np.float64)
            expected_starts = np.arange(
                0, len(x) - 240 + 1, 60, dtype=np.int64
            )
            if not np.array_equal(starts, expected_starts):
                raise ValueError(
                    f"{sid}: token view starts differ from the S4 render contract"
                )

            pcw_path = checkpoint / "pcw_tokens.npy"
            pcw_meta_path = checkpoint / "pcw_meta.json"
            scoring_blocks = artifact_meta["scoring_blocks"]
            query_batch = int(scoring_blocks["query_batch"])
            ref_batch = int(scoring_blocks["reference_batch"])
            query_chunk_size = parity_query_chunk_size(query_batch)
            pcw_meta_expected = {
                "id": sid,
                "token_sha256": token_meta["token_sha256"],
                "raw_series_sha256": token_meta["raw_series_sha256"],
                "shape": [len(starts), 225, 896],
                "input_sha256": input_sha256,
                "pcw_batch_views": 8,
                "shrinkage": float(s7.PCW_SHRINKAGE),
            }
            valid_pcw = False
            if pcw_path.is_file() and pcw_meta_path.is_file():
                try:
                    pcw_meta = json.loads(pcw_meta_path.read_text())
                    valid_pcw = all(
                        pcw_meta.get(key) == value
                        for key, value in pcw_meta_expected.items()
                    ) and (
                        pcw_meta.get("pcw_file_sha256")
                        == sha256_file(pcw_path)
                    )
                except (OSError, ValueError, TypeError, json.JSONDecodeError):
                    valid_pcw = False
            score_started = time.perf_counter()
            if valid_pcw:
                pcw_tokens = np.load(pcw_path, mmap_mode="r", allow_pickle=False)
            else:
                pcw_path.unlink(missing_ok=True)
                shutil.rmtree(checkpoint / "pcw_fit", ignore_errors=True)
                pcw_tokens = s7.fit_pcw_official(
                    tokens,
                    harness_dir=harness_dir,
                    scratch_dir=checkpoint / "pcw_fit",
                )
                pcw_tokens.flush()
                fit_tmp = checkpoint / "pcw_fit" / "pcw_tokens.npy"
                if fit_tmp != pcw_path:
                    os.replace(fit_tmp, pcw_path)
                centered = checkpoint / "pcw_fit" / "position_centered.npy"
                if centered.exists():
                    centered.unlink()
                pcw_meta = {
                    **pcw_meta_expected,
                    "pcw_file_sha256": sha256_file(pcw_path),
                }
                pcw_tmp = pcw_meta_path.with_name(
                    f"pcw_meta.{os.getpid()}.tmp"
                )
                pcw_tmp.write_text(
                    json.dumps(pcw_meta, sort_keys=True) + "\n"
                )
                os.replace(pcw_tmp, pcw_meta_path)
                pcw_tokens = np.load(pcw_path, mmap_mode="r", allow_pickle=False)
            if (
                pcw_tokens.shape != (len(starts), 225, 896)
                or pcw_tokens.dtype != np.float32
            ):
                raise ValueError(f"{sid}: invalid cached PCW token array")
            del tokens
            decoded_path.unlink(missing_ok=True)

            grid_path = checkpoint / "patch_grid.npy"
            grid_meta_path = checkpoint / "grid_progress.json"
            refs = s7.reference_ids(len(starts))
            grid_meta_expected = {
                "id": sid,
                "token_sha256": token_meta["token_sha256"],
                "input_sha256": input_sha256,
                "scheme": "B0",
                "query_batch": query_batch,
                "reference_batch": ref_batch,
                "reference_ids_sha256": hashlib.sha256(
                    np.ascontiguousarray(refs).view(np.uint8)
                ).hexdigest(),
                "query_chunk_size": query_chunk_size,
                "x_fraction": 0.30,
                "overlap_gap": 240,
            }
            if grid_path.is_file() and grid_meta_path.is_file():
                try:
                    grid_meta = json.loads(grid_meta_path.read_text())
                    next_query = int(grid_meta["next_query"])
                    if (
                        any(
                            grid_meta.get(key) != value
                            for key, value in grid_meta_expected.items()
                        )
                        or not 0 <= next_query <= len(starts)
                    ):
                        raise ValueError("stale patch-grid progress")
                    grid_map = np.lib.format.open_memmap(grid_path, mode="r+")
                    if grid_map.shape != (len(starts), 225):
                        raise ValueError("patch-grid checkpoint shape mismatch")
                    chunks = grid_meta.get("completed_chunk_sha256")
                    expected_chunks = [
                        (start, min(start + query_chunk_size, next_query))
                        for start in range(0, next_query, query_chunk_size)
                    ]
                    if not isinstance(chunks, list) or len(chunks) != len(
                        expected_chunks
                    ):
                        raise ValueError("patch-grid checkpoint hashes are missing")
                    for item, (start, stop) in zip(chunks, expected_chunks):
                        actual_sha = hashlib.sha256(
                            np.ascontiguousarray(grid_map[start:stop])
                            .view(np.uint8)
                        ).hexdigest()
                        if (
                            item != {
                                "start": start,
                                "stop": stop,
                                "sha256": actual_sha,
                            }
                        ):
                            raise ValueError("patch-grid checkpoint hash mismatch")
                except (OSError, KeyError, ValueError, TypeError, json.JSONDecodeError):
                    grid_path.unlink(missing_ok=True)
                    grid_meta_path.unlink(missing_ok=True)
                    next_query = 0
                    grid_map = np.lib.format.open_memmap(
                        grid_path, mode="w+", dtype=np.float32,
                        shape=(len(starts), 225),
                    )
            else:
                next_query = 0
                grid_map = np.lib.format.open_memmap(
                    grid_path, mode="w+", dtype=np.float32,
                    shape=(len(starts), 225),
                )
            completed_chunk_sha = (
                list(grid_meta.get("completed_chunk_sha256", []))
                if next_query > 0 and grid_meta_path.is_file() else []
            )
            while next_query < len(starts):
                fail_if_parity_failed(progress_jsonl, input_sha256)
                active_query = next_query
                if (
                    time.monotonic() + finalize_reserve_seconds >= deadline
                ):
                    grid_map.flush()
                    grid_tmp = grid_meta_path.with_name(
                        f"grid_progress.{os.getpid()}.tmp"
                    )
                    grid_tmp.write_text(json.dumps({
                        **grid_meta_expected,
                        "next_query": next_query,
                        "completed_chunk_sha256": completed_chunk_sha,
                    }, sort_keys=True) + "\n")
                    os.replace(grid_tmp, grid_meta_path)
                    break
                stop_query = min(
                    next_query + query_chunk_size, len(starts)
                )
                batch_grid = s7.score_patch_grid(
                    pcw_tokens,
                    starts,
                    refs,
                    scheme="B0",
                    device="cuda",
                    x_fraction=0.30,
                    query_start=next_query,
                    query_stop=stop_query,
                    query_batch=query_batch,
                    ref_batch=ref_batch,
                )
                grid_map[next_query:stop_query] = batch_grid
                completed_chunk_sha.append({
                    "start": next_query,
                    "stop": stop_query,
                    "sha256": hashlib.sha256(
                        np.ascontiguousarray(batch_grid).view(np.uint8)
                    ).hexdigest(),
                })
                del batch_grid
                torch.cuda.synchronize()
                next_query = stop_query
                grid_map.flush()
                grid_tmp = grid_meta_path.with_name(
                    f"grid_progress.{os.getpid()}.tmp"
                )
                grid_tmp.write_text(json.dumps({
                    **grid_meta_expected,
                    "next_query": next_query,
                    "completed_chunk_sha256": completed_chunk_sha,
                }, sort_keys=True) + "\n")
                os.replace(grid_tmp, grid_meta_path)
            if (
                next_query < len(starts)
                or time.monotonic() + finalize_reserve_seconds >= deadline
            ):
                ledger_row = {
                    "agent": "S7_P1_B0_PARITY",
                    "record_type": "per_series_progress",
                    "run_id": run_id,
                    "host": "kuo",
                    "slot": slot,
                    "id": sid,
                    "status": "paused_partial",
                    "next_query": next_query,
                    "pause_reason": (
                        "incomplete_patch_grid"
                        if next_query < len(starts)
                        else "slot_budget_before_official_metric"
                    ),
                    "n_views": len(starts),
                    "token_sha256": token_meta["token_sha256"],
                    "input_sha256": input_sha256,
                    "recorded_utc": utc_now(),
                }
                append_jsonl(ledger, ledger_row)
                append_jsonl(central_ledger, ledger_row)
                break

            torch.cuda.synchronize()
            point_scores = s7.patch_grids_to_official_points(
                grid_map,
                starts,
                len(x),
                harness_dir,
                device="cuda",
                interpolation_batch=PARITY_INTERPOLATION_BATCH,
            )
            if len(point_scores) != len(x) or not np.isfinite(point_scores).all():
                raise RuntimeError(f"{sid}: invalid S7 B0 point scores")
            metric = score_metric(sid, point_scores)
            actual = float(metric.get("VUS-PR", np.nan))
            expected = float(official_by_id[sid])
            actual_undefined = not np.isfinite(actual)
            expected_undefined = not np.isfinite(expected)
            metric_status = str(metric.get("metric_status", ""))
            valid_metric_status = (
                metric_status == "ok" and not actual_undefined
            ) or (
                metric_status == "undefined_no_positive_events"
                and actual_undefined
            )
            if actual_undefined != expected_undefined or not valid_metric_status:
                difference = float("inf")
            elif actual_undefined:
                difference = 0.0
            else:
                difference = abs(actual - expected)
            elapsed_score = time.perf_counter() - score_started
            score_wall_seconds += elapsed_score
            result_row = {
                "record_type": "per_series",
                "run_id": run_id,
                "host": "kuo",
                "slot": slot,
                "status": (
                    "ok" if valid_metric_status
                    and difference <= tolerance else "failed"
                ),
                "id": sid,
                "official_S4_BENCH_PCW_x30_VUS-PR": expected,
                "recomputed_S7_B0_VUS-PR": actual,
                "absolute_difference": difference,
                "both_undefined": bool(actual_undefined and expected_undefined),
                "metric_status": metric_status,
                "token_sha256": token_meta["token_sha256"],
                "image_sha256": token_meta["image_sha256"],
                "input_sha256": input_sha256,
                "s4_bench_image_sha256": expected_image_sha,
                "s4_bench_artifact": s4_artifact,
                "s4_artifact_manifest_sha256":
                    s4_manifest["sha256"],
                "s4_artifact_sha256":
                    artifact_meta["_s7_artifact_sha256"],
                "s4_arm_profile":
                    artifact_meta["_s7_manifest_profile"],
                "s4_bench_code_sha256": artifact_meta["code_sha256"],
                "s4_manifest_status":
                    s4_manifest["rows_by_id"][sid]["status"],
                "s4_source_id":
                    s4_manifest["rows_by_id"][sid].get("source_id"),
                "score_wall_seconds": elapsed_score,
                "disk_gate": series_disk_gate,
                "ram_available_bytes_at_start": available_bytes,
                "ram_reserve_bytes": PARITY_RAM_RESERVE_BYTES,
                "scoring_blocks": scoring_blocks,
                "recorded_utc": utc_now(),
            }
            append_jsonl(progress_jsonl, result_row)
            append_jsonl(ledger, result_row)
            append_jsonl(central_ledger, {
                **result_row,
                "agent": "S7_P1_B0_PARITY",
            })
            progress_by_id[sid] = result_row
            if result_row["status"] != "ok":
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
                    f"{sid}: endpoint parity failed; stopping without "
                    "tolerance changes or cohort exclusions"
                )
            del point_scores, grid_map, pcw_tokens, record, x
            shutil.rmtree(checkpoint, ignore_errors=True)

        # Merge rows written by other canonical slots while this shard ran.
        if progress_jsonl.is_file():
            for line in progress_jsonl.read_text().splitlines():
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if (
                    not isinstance(item, dict)
                    or item.get("record_type") != "per_series"
                    or str(item.get("id", "")) not in current_token_meta
                ):
                    continue
                sid = str(item["id"])
                meta = current_token_meta[sid]
                if valid_progress_row(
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
            "next_query": locals().get("active_query"),
            "input_sha256": input_sha256,
            "error": repr(exc),
            "traceback": traceback.format_exc(),
            "recorded_utc": utc_now(),
        }
        append_jsonl(ledger, failure_row)
        append_jsonl(central_ledger, failure_row)
        summary_failure = {
            "agent": "S7_P1_B0_PARITY",
            "record_type": "slot_summary",
            "run_id": run_id,
            "host": "kuo",
            "slot": slot,
            "status": "failed",
            "error": repr(exc),
            "total_wall_seconds": time.perf_counter() - started,
            "recorded_utc": utc_now(),
        }
        append_jsonl(ledger, summary_failure)
        append_jsonl(central_ledger, summary_failure)
        raise
    diffs = np.asarray([
        row["absolute_difference"]
        for row in rows
        if not row["both_undefined"] or row.get("status") != "ok"
    ], dtype=np.float64)
    n_metric_errors = sum(row.get("status") != "ok" for row in rows)
    n_over_tolerance = sum(
        row.get("status") == "ok"
        and not row["both_undefined"]
        and (
            not np.isfinite(row["absolute_difference"])
            or row["absolute_difference"] > tolerance
        )
        for row in rows
    )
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
            "pilot"
            if pilot_only and len(rows) == len(pilot_ids) and not failed
            else "paused" if len(rows) != len(records)
            else "passed" if not failed else "failed"
        ),
        "scope": "589 lineage-eligible S7 pool IDs; 11 excluded IDs are not selected/evaluated",
        "method": "S7 B0: float32 tokens -> streaming PCW -> CUDA distance -> S4 float32 x30 -> official readout -> official VUS-PR",
        "official_metric": "stage4/harness/s4_metrics.py::evaluate_one VUS-PR whole_series",
        "tolerance": float(tolerance),
        "n_compared_ids": len(rows),
        "n_lineage_excluded_ids": len(excluded),
        "n_defined": int(sum(not row["both_undefined"] for row in rows)),
        "n_undefined_both": int(sum(row["both_undefined"] for row in rows)),
        "max_absolute_difference": float(diffs.max()) if len(diffs) else 0.0,
        "mean_absolute_difference": float(diffs.mean()) if len(diffs) else 0.0,
        "n_over_tolerance": int(n_over_tolerance),
        "n_metric_errors": int(n_metric_errors),
        "failed_ids": [row["id"] for row in failed],
        "score_wall_seconds": float(score_wall_seconds),
        "cumulative_score_wall_seconds": float(sum(
            float(row.get("score_wall_seconds", 0.0)) for row in rows
        )),
        "total_wall_seconds": float(time.perf_counter() - started),
        "device": torch.cuda.get_device_name(0),
        "memory_fraction": 0.08,
        "runtime_gate": runtime_gate,
        "host": "kuo",
        "slot": slot,
        "n_pending_ids": (
            len(pilot_ids) - len(rows)
            if pilot_only else len(records) - len(rows)
        ),
        "pilot_only": bool(pilot_only),
        "pilot_ids": sorted(pilot_ids),
        "runtime_gate": runtime_gate,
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
    scratch_dir: Path,
    progress_jsonl: Path,
    ledger: Path,
    central_ledger: Path,
    slot: int,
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
            scratch_dir=scratch_dir,
            progress_jsonl=progress_jsonl,
            ledger=ledger,
            central_ledger=central_ledger,
            slot=slot,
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
    parser.add_argument("--s7-cache-dir", type=Path, required=True)
    parser.add_argument("--official-table", type=Path, required=True)
    parser.add_argument("--harness-dir", type=Path, required=True)
    parser.add_argument("--metrics-dir", type=Path, required=True)
    parser.add_argument("--scratch-dir", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-csv", type=Path, required=True)
    parser.add_argument("--progress-jsonl", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--central-ledger", type=Path, required=True)
    parser.add_argument("--pilot-parity-summary", type=Path)
    parser.add_argument("--slot", type=int, choices=range(6), required=True)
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
        "official_table", "harness_dir", "metrics_dir",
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
            scratch_dir=args.scratch_dir,
            progress_jsonl=args.progress_jsonl,
            ledger=args.ledger,
            central_ledger=args.central_ledger,
            slot=args.slot,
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
