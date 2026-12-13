#!/usr/bin/env python3
"""P-REAL label-diagnostic audit of OOF query-patch neighbor contamination."""
from __future__ import annotations

import gc
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
HOME = Path.home()
P5_ROOT = HOME / "core2612/S5_P5"
P5_RESULTS = P5_ROOT / "results"
P5_EVAL_ROOT = P5_RESULTS / "development_evaluation"
P5_OUTPUT = P5_RESULTS / "probes/p_real"
AGGREGATION_RECOVERY_RECEIPT = P5_OUTPUT / "aggregation_recovery.json"
PRE_RECOVERY_MANIFEST = P5_OUTPUT / "run_manifest_before_aggregation_recovery.json"
P1_STORE = HOME / "core2612/S5_P1/store"
LINEAGE_SHA256 = "50bbd140ba2d78fdf6f34a89aa5343cdaefd14ef71ea477c3cde5d2321973142"
SENTINEL = "/nonexistent/p5_development_encoder_forbidden.pt"

for path in (
    HERE,
    HOME / "core2612/S5_P4/code",
    HOME / "core2612/S4_MAIN/lab_remote/code",
    HOME / "core2612/S5_P2/code",
    HOME / "core2612/S5_P3/code",
):
    if str(path) not in __import__("sys").path:
        __import__("sys").path.insert(0, str(path))

import lab  # noqa: E402
from p5_parity import sequence_tokens  # noqa: E402
from p5_development import (  # noqa: E402
    EXPECTED_LINEAGE_SHA256,
    RR_ROOT,
    append_gpu_ledger,
    host_available_gib,
    load_pool,
    require_gpu,
    sha256_file,
    write_json,
)
from p5_real_analysis import (  # noqa: E402
    PROXIES,
    event_intervals,
    patch_neighbor_contamination,
    summarize_p_real,
)
from rr_features import (  # noqa: E402
    PATCH_COUNT,
    REFERENCE_LIMIT,
    TOKEN_DIM,
    WINDOW,
    geometry_tokens,
    reference_pool_indices,
)


def _normalize_reference_tokens(reference_tokens: np.ndarray) -> torch.Tensor:
    references = np.asarray(reference_tokens, dtype=np.float32)
    if references.ndim != 3 or references.shape[1:] != (PATCH_COUNT, TOKEN_DIM):
        raise ValueError("P-REAL reference tokens must have shape [refs,225,896]")
    if not np.isfinite(references).all():
        raise ValueError("P-REAL reference tokens must be finite")
    return F.normalize(
        torch.from_numpy(np.ascontiguousarray(references)).cuda(), dim=-1
    ).reshape(-1, TOKEN_DIM)


def _patch_reference_distances(
    query_tokens: np.ndarray,
    reference_tokens: np.ndarray,
    normalized_references: torch.Tensor,
) -> np.ndarray:
    """Best-patch cosine distance from selected query patches to each ref."""
    query = np.asarray(query_tokens, dtype=np.float32)
    references = np.asarray(reference_tokens)
    if query.ndim != 2 or query.shape[1] != TOKEN_DIM:
        raise ValueError("P-REAL query patch tokens must have shape [patches,896]")
    if references.ndim != 3 or references.shape[1:] != (PATCH_COUNT, TOKEN_DIM):
        raise ValueError("P-REAL reference tokens must have shape [refs,225,896]")
    if normalized_references.shape != (
        len(references) * PATCH_COUNT,
        TOKEN_DIM,
    ):
        raise ValueError("P-REAL normalized reference tensor has an invalid shape")
    if not np.isfinite(query).all():
        raise ValueError("P-REAL query tokens must be finite")
    q = F.normalize(torch.from_numpy(np.ascontiguousarray(query)).cuda(), dim=-1)
    distances = []
    # Keep temporary similarity tensors below a few hundred MiB even if an
    # anomalous query contributes every temporal column in a window.
    for begin in range(0, len(q), 32):
        similarities = q[begin : begin + 32] @ normalized_references.T
        best = similarities.reshape(
            min(32, len(q) - begin), len(references), PATCH_COUNT
        ).amax(dim=-1)
        distances.append((0.5 * (1.0 - best)).clamp(0.0, 1.0).cpu().numpy())
        del similarities, best
    result = np.concatenate(distances, axis=0).astype(np.float32)
    if result.shape != (len(query), len(references)):
        raise RuntimeError("P-REAL distance matrix shape mismatch")
    return result


def _label_free_tokens(
    series: str, crop: bool, n_windows: int
) -> tuple[np.ndarray, np.ndarray, str]:
    """Load the same cache-only layer-12 features used by the RR pipeline."""
    values, starts, tokens = sequence_tokens(series, bool(crop), lab)
    if tokens.shape != (n_windows, PATCH_COUNT, TOKEN_DIM):
        raise RuntimeError(f"{series}: P-REAL token cache has an unexpected shape")
    token_sha256 = hashlib.sha256(
        np.ascontiguousarray(tokens, dtype=np.float32).view(np.uint8)
    ).hexdigest()
    return tokens, starts.astype(np.int32), token_sha256


def _real_code_fingerprint() -> str:
    paths = (
        Path(__file__),
        HERE / "p5_real_analysis.py",
        HERE / "rr_features.py",
        HERE / "p5_development.py",
        HERE / "p5_parity.py",
    )
    inventory = {
        str(path): sha256_file(path)
        for path in paths
    }
    return hashlib.sha256(
        json.dumps(inventory, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _real_chunk_inventory(chunk_root: Path) -> list[dict]:
    return [
        {"path": str(path), "sha256": sha256_file(path)}
        for path in sorted(chunk_root.glob("*.json"))
    ]


def _validate_aggregation_recovery(
    *,
    manifest_path: Path,
    chunk_root: Path,
    current_code_sha256: str,
    da_sha256: str,
    common_series_sha256: str,
    expected_series: set[str],
) -> tuple[dict, dict, str]:
    if not AGGREGATION_RECOVERY_RECEIPT.is_file():
        raise RuntimeError("P-REAL code changed without an aggregation recovery receipt")
    recovery = json.loads(AGGREGATION_RECOVERY_RECEIPT.read_text())
    manifest_for_hash = (
        PRE_RECOVERY_MANIFEST if PRE_RECOVERY_MANIFEST.is_file() else manifest_path
    )
    original_manifest_sha256 = sha256_file(manifest_for_hash)
    if (
        recovery.get("status") != "PASS_P_REAL_AGGREGATION_RECOVERY"
        or recovery.get("lineage_manifest_sha256") != LINEAGE_SHA256
        or recovery.get("d_a_evaluation_sha256") != da_sha256
        or recovery.get("common_series_sha256") != common_series_sha256
        or recovery.get("original_run_manifest_sha256")
        != original_manifest_sha256
        or recovery.get("new_code_sha256") != current_code_sha256
    ):
        raise RuntimeError("P-REAL aggregation recovery receipt failed provenance checks")
    original_manifest = json.loads(manifest_for_hash.read_text())
    old_chunk_code_sha256 = str(recovery.get("series_chunk_code_sha256", ""))
    if (
        original_manifest.get("status") != "P_REAL_RUN_IN_PROGRESS"
        or original_manifest.get("code_sha256") != old_chunk_code_sha256
        or original_manifest.get("lineage_manifest_sha256") != LINEAGE_SHA256
        or original_manifest.get("d_a_evaluation_sha256") != da_sha256
        or original_manifest.get("common_series_sha256") != common_series_sha256
    ):
        raise RuntimeError("P-REAL original run manifest differs from recovery receipt")
    inventory = _real_chunk_inventory(chunk_root)
    if (
        len(inventory) != len(expected_series)
        or inventory != recovery.get("series_chunks")
    ):
        raise RuntimeError("P-REAL aggregation recovery chunk inventory changed")
    chunk_series = set()
    group_strata: dict[str, set[str]] = {}
    for item in inventory:
        chunk = json.loads(Path(item["path"]).read_text())
        if (
            chunk.get("status") != "PASS_PREAL_SERIES"
            or chunk.get("code_sha256") != old_chunk_code_sha256
            or chunk.get("lineage_manifest_sha256") != LINEAGE_SHA256
            or chunk.get("d_a_evaluation_sha256") != da_sha256
        ):
            raise RuntimeError(f"Invalid pre-recovery P-REAL series chunk: {item['path']}")
        chunk_series.add(str(chunk.get("series")))
        group_strata.setdefault(str(chunk.get("group")), set()).add(
            str(chunk.get("stratum"))
        )
    if chunk_series != expected_series:
        raise RuntimeError("P-REAL recovery chunks do not cover the frozen D-A series")
    spanning = [
        {"group": group, "strata": sorted(strata)}
        for group, strata in sorted(group_strata.items())
        if len(strata) > 1
    ]
    if recovery.get("groups_spanning_multiple_strata") != spanning:
        raise RuntimeError("P-REAL cross-stratum group inventory changed")
    failed_log = Path(str(recovery.get("failed_attempt_log_path", "")))
    if (
        not failed_log.is_file()
        or sha256_file(failed_log) != recovery.get("failed_attempt_log_sha256")
    ):
        raise RuntimeError("P-REAL failed-attempt log is missing or changed")
    if not PRE_RECOVERY_MANIFEST.exists():
        PRE_RECOVERY_MANIFEST.write_bytes(manifest_path.read_bytes())
    elif sha256_file(PRE_RECOVERY_MANIFEST) != original_manifest_sha256:
        raise RuntimeError("P-REAL pre-recovery manifest backup changed")
    return recovery, original_manifest, old_chunk_code_sha256


def _real_chunk_path(series: str) -> Path:
    key = hashlib.sha256(series.encode("utf-8")).hexdigest()[:24]
    return P5_OUTPUT / "series_chunks" / f"{key}.json"


def _load_real_series_chunk(
    path: Path,
    *,
    series: str,
    group: str,
    stratum: str,
    code_sha256: str,
    da_sha256: str,
    rr_sha256: str,
    token_sha256: str,
    labels_sha256: str,
) -> dict:
    chunk = json.loads(path.read_text())
    expected = {
        "status": "PASS_PREAL_SERIES",
        "series": series,
        "group": group,
        "stratum": stratum,
        "lineage_manifest_sha256": LINEAGE_SHA256,
        "code_sha256": code_sha256,
        "d_a_evaluation_sha256": da_sha256,
        "rr_artifact_sha256": rr_sha256,
        "token_sha256": token_sha256,
        "labels_sha256": labels_sha256,
    }
    if any(chunk.get(key) != value for key, value in expected.items()):
        raise RuntimeError(f"P-REAL series resume provenance mismatch: {path}")
    patch_path_value = chunk.get("patch_rows_path")
    patch_count = chunk.get("patch_observation_count")
    if not isinstance(patch_count, int) or patch_count < 0:
        raise RuntimeError(f"P-REAL series chunk has an invalid row count: {path}")
    if patch_count:
        patch_path = _real_chunk_path(series).with_suffix(".csv")
        if (
            patch_path_value != str(patch_path)
            or not patch_path.is_file()
            or sha256_file(patch_path) != chunk.get("patch_rows_sha256")
        ):
            raise RuntimeError(f"P-REAL series patch chunk failed validation: {path}")
    elif patch_path_value is not None or chunk.get("patch_rows_sha256") is not None:
        raise RuntimeError(f"P-REAL empty series chunk unexpectedly has patch rows: {path}")
    if not isinstance(chunk.get("sequence_audit"), dict):
        raise RuntimeError(f"P-REAL series chunk is missing its audit row: {path}")
    if chunk.get("series_summary") is not None and not isinstance(
        chunk["series_summary"], dict
    ):
        raise RuntimeError(f"P-REAL series chunk summary is malformed: {path}")
    return chunk


def _recover_completed_p_real(summary_path: Path) -> dict:
    report = json.loads(summary_path.read_text())
    manifest_path = Path(str(report.get("run_manifest_path", "")))
    code_sha256 = _real_code_fingerprint()
    if (
        report.get("status") != "PASS_P_REAL_ANALYSIS"
        or report.get("lineage_manifest_sha256") != LINEAGE_SHA256
        or report.get("s1_expert_input_fix") is not True
        or report.get("run_code_sha256") != code_sha256
        or not manifest_path.is_file()
    ):
        raise RuntimeError("Existing P-REAL summary cannot be safely resumed")
    manifest = json.loads(manifest_path.read_text())
    if (
        manifest.get("status")
        not in ("P_REAL_RUN_IN_PROGRESS", "PASS_P_REAL_RUN_COMPLETED")
        or manifest.get("lineage_manifest_sha256") != LINEAGE_SHA256
        or manifest.get("code_sha256") != code_sha256
        or manifest.get("d_a_evaluation_sha256")
        != report.get("d_a_evaluation_sha256")
        or manifest.get("common_series_sha256")
        != report.get("d_a_common_valid_series_sha256")
    ):
        raise RuntimeError("Existing P-REAL run manifest cannot be safely resumed")
    chunk_root = P5_OUTPUT / "series_chunks"
    chunk_inventory = _real_chunk_inventory(chunk_root)
    if (
        len(chunk_inventory) != report.get("series_chunk_count")
        or hashlib.sha256(
            json.dumps(
                chunk_inventory, sort_keys=True, separators=(",", ":")
            ).encode()
        ).hexdigest()
        != report.get("series_chunk_inventory_sha256")
    ):
        raise RuntimeError("Existing P-REAL series chunk inventory changed")
    chunk_code_sha256 = str(report.get("series_chunk_code_sha256", code_sha256))
    recovery = report.get("aggregation_recovery")
    if recovery is None:
        if (
            chunk_code_sha256 != code_sha256
            or manifest.get("series_chunk_code_sha256", code_sha256)
            != code_sha256
        ):
            raise RuntimeError("P-REAL normal run has inconsistent series code provenance")
    else:
        receipt_path = Path(str(recovery.get("receipt_path", "")))
        backup_path = Path(
            str(recovery.get("original_manifest_backup_path", ""))
        )
        if (
            receipt_path != AGGREGATION_RECOVERY_RECEIPT
            or backup_path != PRE_RECOVERY_MANIFEST
            or not receipt_path.is_file()
            or not backup_path.is_file()
            or sha256_file(receipt_path) != recovery.get("receipt_sha256")
            or sha256_file(backup_path)
            != recovery.get("original_manifest_backup_sha256")
            or manifest.get("series_chunk_code_sha256") != chunk_code_sha256
            or manifest.get("aggregation_recovery_plan_sha256")
            != recovery.get("receipt_sha256")
        ):
            raise RuntimeError("P-REAL aggregation-recovery provenance is stale")
        plan = json.loads(receipt_path.read_text())
        if (
            plan.get("status") != "PASS_P_REAL_AGGREGATION_RECOVERY"
            or plan.get("new_code_sha256") != code_sha256
            or plan.get("series_chunk_code_sha256") != chunk_code_sha256
            or plan.get("series_chunks") != chunk_inventory
            or plan.get("original_run_manifest_sha256")
            != sha256_file(backup_path)
        ):
            raise RuntimeError("P-REAL aggregation-recovery receipt failed validation")
        failed_log = Path(str(plan.get("failed_attempt_log_path", "")))
        if (
            not failed_log.is_file()
            or sha256_file(failed_log) != plan.get("failed_attempt_log_sha256")
        ):
            raise RuntimeError("P-REAL failed-attempt log is missing or changed")
        for item in chunk_inventory:
            chunk = json.loads(Path(item["path"]).read_text())
            if chunk.get("code_sha256") != chunk_code_sha256:
                raise RuntimeError(
                    f"P-REAL chunk code provenance mismatch: {item['path']}"
                )
    output_artifacts = report.get("run_output_artifacts", {})
    if not output_artifacts:
        raise RuntimeError("Existing P-REAL summary lacks its output inventory")
    for item in output_artifacts.values():
        path = Path(item["path"])
        if not path.is_file() or sha256_file(path) != item["sha256"]:
            raise RuntimeError(f"Existing P-REAL output changed: {path}")
    summary_sha256 = sha256_file(summary_path)
    if (
        manifest.get("status") == "PASS_P_REAL_RUN_COMPLETED"
        and manifest.get("summary_sha256") != summary_sha256
    ):
        raise RuntimeError("P-REAL completed manifest has a stale summary hash")
    manifest.update(
        {
            "status": "PASS_P_REAL_RUN_COMPLETED",
            "series_chunk_count": len(chunk_inventory),
            "series_chunk_inventory_sha256": report[
                "series_chunk_inventory_sha256"
            ],
            "output_artifacts": output_artifacts,
            "summary_path": str(summary_path),
            "summary_sha256": summary_sha256,
            "finished_utc": manifest.get("finished_utc")
            or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
    )
    write_json(manifest_path, manifest)
    return report


def run_p_real() -> dict:
    if os.environ.get("S4LAB_WEIGHTS") != SENTINEL:
        raise RuntimeError("P-REAL must fail closed on any encoder cache miss")
    summary_path = P5_RESULTS / "p_real_evaluation.json"
    if summary_path.exists():
        return _recover_completed_p_real(summary_path)
    gpu = require_gpu()
    receipt_path = P5_RESULTS / "d_a_evaluation.json"
    metrics_path = P5_EVAL_ROOT / "d_a_per_series_metrics.csv"
    common_series_path = P5_EVAL_ROOT / "d_a_common_valid_series.csv"
    if (
        not receipt_path.is_file()
        or not metrics_path.is_file()
        or not common_series_path.is_file()
    ):
        raise RuntimeError("P-REAL requires the completed D-A OOF evaluation")
    da_receipt = json.loads(receipt_path.read_text())
    if (
        da_receipt.get("status") != "PASS_DA_DEVELOPMENT_EVALUATION"
        or da_receipt.get("lineage_manifest_sha256") != LINEAGE_SHA256
        or da_receipt.get("s1_expert_input_fix") is not True
    ):
        raise RuntimeError("P-REAL D-A receipt failed frozen-lineage validation")
    if (
        da_receipt.get("oof_common_valid_series_sha256")
        != sha256_file(common_series_path)
        or da_receipt.get("per_series_metrics_sha256") != sha256_file(metrics_path)
    ):
        raise RuntimeError("P-REAL D-A artifact hashes do not match the receipt")
    common = pd.read_csv(common_series_path, usecols=["series"]).series.astype(str)
    metric_series = pd.read_csv(metrics_path, usecols=["series"]).series.astype(str)
    if (
        common.duplicated().any()
        or metric_series.duplicated().any()
        or len(common) < 1
        or set(common) != set(metric_series)
    ):
        raise RuntimeError("P-REAL D-A common-valid series list is malformed")
    if int(da_receipt.get("n_oof_common_valid_series", -1)) != len(common):
        raise RuntimeError("P-REAL common-valid series list does not match D-A receipt")
    common_names = set(common)

    pool, pool_audit = load_pool()
    if pool_audit["lineage_exclusion"]["manifest_sha256"] != LINEAGE_SHA256:
        raise RuntimeError("P-REAL pool lineage receipt does not match")
    index = pool[pool.series.astype(str).isin(common_names)].copy()
    if set(index.series.astype(str)) != common_names:
        raise RuntimeError("P-REAL OOF set is not contained in frozen DEV pool")
    da_sha256 = sha256_file(receipt_path)
    common_series_sha256 = sha256_file(common_series_path)
    code_sha256 = _real_code_fingerprint()
    P5_OUTPUT.mkdir(parents=True, exist_ok=True)
    chunk_root = P5_OUTPUT / "series_chunks"
    manifest_path = P5_OUTPUT / "run_manifest.json"
    recovery_plan = None
    chunk_code_sha256 = code_sha256
    if manifest_path.is_file():
        run_manifest = json.loads(manifest_path.read_text())
        if (
            run_manifest.get("status") != "P_REAL_RUN_IN_PROGRESS"
            or run_manifest.get("lineage_manifest_sha256") != LINEAGE_SHA256
            or run_manifest.get("d_a_evaluation_sha256") != da_sha256
            or run_manifest.get("common_series_sha256") != common_series_sha256
        ):
            raise RuntimeError("P-REAL resume manifest does not match this code/scope")
        if (
            run_manifest.get("code_sha256") != code_sha256
            or run_manifest.get("aggregation_recovery_plan_sha256")
        ):
            (
                recovery_plan,
                _original_manifest,
                chunk_code_sha256,
            ) = _validate_aggregation_recovery(
                manifest_path=manifest_path,
                chunk_root=chunk_root,
                current_code_sha256=code_sha256,
                da_sha256=da_sha256,
                common_series_sha256=common_series_sha256,
                expected_series=common_names,
            )
            recovery_sha256 = sha256_file(AGGREGATION_RECOVERY_RECEIPT)
            if run_manifest.get("aggregation_recovery_plan_sha256"):
                if (
                    run_manifest.get("aggregation_recovery_plan_sha256")
                    != recovery_sha256
                    or run_manifest.get("series_chunk_code_sha256")
                    != chunk_code_sha256
                ):
                    raise RuntimeError("P-REAL run manifest recovery receipt changed")
            else:
                run_manifest.update(
                    {
                        "code_sha256": code_sha256,
                        "series_chunk_code_sha256": chunk_code_sha256,
                        "aggregation_recovery_plan_sha256": recovery_sha256,
                    }
                )
                write_json(manifest_path, run_manifest)
        else:
            chunk_code_sha256 = str(
                run_manifest.get("series_chunk_code_sha256", code_sha256)
            )
    else:
        if any(P5_OUTPUT.iterdir()):
            raise RuntimeError(
                "P-REAL artifacts exist without a matching resumable run manifest"
            )
        chunk_root.mkdir(parents=True, exist_ok=True)
        run_manifest = {
            "status": "P_REAL_RUN_IN_PROGRESS",
            "lineage_manifest_sha256": LINEAGE_SHA256,
            "d_a_evaluation_sha256": da_sha256,
            "common_series_sha256": common_series_sha256,
            "code_sha256": code_sha256,
            "series_chunk_code_sha256": code_sha256,
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        write_json(manifest_path, run_manifest)
    chunk_root.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    event_start = torch.cuda.Event(enable_timing=True)
    event_end = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize(0)
    event_start.record()
    patch_path = P5_OUTPUT / "p_real_anomalous_query_patches.csv"
    patch_observation_count = 0
    series_summaries = []
    sequence_audit = []
    patch_chunk_paths = []
    from rr_features import feature_names

    proxy_indices = {name: feature_names().index(name) for name in PROXIES}
    for row in index.sort_values("series", kind="stable").itertuples(index=False):
        series = str(row.series)
        rr_path = RR_ROOT / f"{series}.npz"
        with np.load(rr_path, allow_pickle=False) as saved:
            if str(saved["lineage_sha256"].item()) != LINEAGE_SHA256:
                raise RuntimeError(f"{series}: P-REAL RR lineage hash mismatch")
            saved_token_sha256 = str(saved["token_sha256"].item())
            rr_features = np.asarray(saved["features"], dtype=np.float32)
            rr_valid = np.asarray(saved["valid"], dtype=bool)
            rr_starts = np.asarray(saved["starts"], dtype=np.int32)
        if (
            rr_features.shape != (len(rr_starts), 15, 40)
            or rr_valid.shape != (len(rr_starts),)
            or not rr_valid.any()
            or not np.isfinite(rr_features[rr_valid]).all()
        ):
            raise RuntimeError(f"{series}: P-REAL RR arrays are malformed")
        tokens, token_starts, token_sha256 = _label_free_tokens(
            series, bool(row.crop), len(rr_starts)
        )
        if saved_token_sha256 != token_sha256:
            raise RuntimeError(f"{series}: P-REAL token cache differs from RR input")
        p4_starts = np.asarray(np.load(row.starts_path, mmap_mode="r"), dtype=np.int32)
        if (
            not np.array_equal(p4_starts, rr_starts)
            or not np.array_equal(token_starts, rr_starts)
        ):
            raise RuntimeError(f"{series}: P-REAL window starts differ from P4")
        labels_path = Path(str(row.label_path))
        labels = np.asarray(np.load(labels_path, mmap_mode="r"), dtype=np.uint8)
        if labels.shape != (int(row.T),) or not np.isin(labels, (0, 1)).all():
            raise RuntimeError(f"{series}: P-REAL label vector is malformed")
        rr_sha256 = sha256_file(rr_path)
        labels_sha256 = sha256_file(labels_path)
        series_chunk_path = _real_chunk_path(series)
        series_patch_path = series_chunk_path.with_suffix(".csv")
        if series_chunk_path.is_file():
            chunk = _load_real_series_chunk(
                series_chunk_path,
                series=series,
                group=str(row.group_id),
                stratum=str(row.stratum),
                code_sha256=chunk_code_sha256,
                da_sha256=da_sha256,
                rr_sha256=rr_sha256,
                token_sha256=token_sha256,
                labels_sha256=labels_sha256,
            )
            sequence_audit.append(chunk["sequence_audit"])
            if chunk["series_summary"] is not None:
                series_summaries.append(chunk["series_summary"])
            patch_observation_count += int(chunk["patch_observation_count"])
            if chunk["patch_rows_path"] is not None:
                patch_chunk_paths.append(Path(chunk["patch_rows_path"]))
            del tokens, rr_features, rr_valid, rr_starts, labels
            continue
        if recovery_plan is not None:
            raise RuntimeError(
                f"P-REAL aggregation-only recovery cannot recompute missing chunk: {series}"
            )

        intervals = event_intervals(labels)
        if not intervals:
            audit_row = {
                "series": series,
                "group": str(row.group_id),
                "stratum": str(row.stratum),
                "status": "NO_ANOMALY_QUERY_PATCHES",
                "event_count": 0,
                "token_content_sha256": token_sha256,
                "labels_sha256": labels_sha256,
            }
            chunk = {
                "status": "PASS_PREAL_SERIES",
                "series": series,
                "group": str(row.group_id),
                "stratum": str(row.stratum),
                "lineage_manifest_sha256": LINEAGE_SHA256,
                "code_sha256": code_sha256,
                "d_a_evaluation_sha256": da_sha256,
                "rr_artifact_sha256": rr_sha256,
                "token_sha256": token_sha256,
                "labels_sha256": labels_sha256,
                "patch_rows_path": None,
                "patch_rows_sha256": None,
                "patch_observation_count": 0,
                "sequence_audit": audit_row,
                "series_summary": None,
            }
            write_json(series_chunk_path, chunk)
            sequence_audit.append(audit_row)
            del tokens, rr_features, rr_valid, rr_starts, labels
            continue
        geometries = geometry_tokens(tokens)
        reference_indices = reference_pool_indices(len(tokens), REFERENCE_LIMIT)
        reference_starts = rr_starts[reference_indices].astype(np.int64)
        reference_tokens = {
            geometry: values[reference_indices]
            for geometry, values in geometries.items()
        }
        normalized_reference_tokens = {
            geometry: _normalize_reference_tokens(reference_tokens[geometry])
            for geometry in ("RAW", "PCW")
        }
        reference_contaminated = np.asarray(
            [
                bool(
                    labels[int(start) : min(int(row.T), int(start) + WINDOW)].any()
                )
                for start in reference_starts
            ],
            dtype=bool,
        )
        valid_queries = np.flatnonzero(rr_valid)
        seq_patch_count = 0
        insufficient_k10_queries = 0
        contamination_pcw_sum = 0.0
        contamination_raw_sum = 0.0
        proxy_sums = {name: 0.0 for name in PROXIES}
        series_patch_tmp = series_patch_path.with_suffix(".csv.tmp")
        series_patch_stream = None
        series_patch_writer = None
        import csv

        event_lengths = np.asarray(
            [end - start for start, end in intervals], dtype=np.float64
        )
        for query_index in valid_queries:
            query_start = int(rr_starts[query_index])
            qlabels = labels[query_start : query_start + WINDOW]
            legal_reference_count = int(
                np.count_nonzero(np.abs(reference_starts - query_start) >= WINDOW)
            )
            if legal_reference_count < 10:
                insufficient_k10_queries += 1
                continue
            active_columns = [
                column
                for column in range(15)
                if qlabels[column * 16 : min(WINDOW, (column + 1) * 16)].any()
            ]
            if not active_columns:
                continue
            query_patch_indices = np.asarray(
                [
                    patch_row * 15 + column
                    for column in active_columns
                    for patch_row in range(15)
                ],
                dtype=np.int64,
            )
            by_geometry = {}
            for geometry in ("RAW", "PCW"):
                by_geometry[geometry] = _patch_reference_distances(
                    geometries[geometry][query_index, query_patch_indices],
                    reference_tokens[geometry],
                    normalized_reference_tokens[geometry],
                )
            expanded = {
                geometry: np.full((PATCH_COUNT, len(reference_starts)), np.nan, dtype=np.float32)
                for geometry in ("RAW", "PCW")
            }
            for geometry in ("RAW", "PCW"):
                expanded[geometry][query_patch_indices] = by_geometry[geometry]
            pcw_rows = patch_neighbor_contamination(
                expanded["PCW"],
                query_start=query_start,
                reference_starts=reference_starts,
                reference_contaminated=reference_contaminated,
                labels=qlabels,
            )
            raw_rows_for_query = patch_neighbor_contamination(
                expanded["RAW"],
                query_start=query_start,
                reference_starts=reference_starts,
                reference_contaminated=reference_contaminated,
                labels=qlabels,
            )
            raw_by_patch = {
                int(item["query_patch_index"]): item for item in raw_rows_for_query
            }
            query_output_rows = []
            for item in pcw_rows:
                column = int(item["query_column"])
                patch_index = int(item["query_patch_index"])
                raw_item = raw_by_patch[patch_index]
                feature_row = rr_features[query_index, column]
                row_out = {
                    "series": series,
                    "group": str(row.group_id),
                    "stratum": str(row.stratum),
                    "fold": int(row.fold),
                    "query_window_index": int(query_index),
                    "query_start": query_start,
                    "contamination_rate_k10_PCW": float(
                        item["contamination_rate_k10"]
                    ),
                    "contamination_rate_k10_RAW": float(
                        raw_item["contamination_rate_k10"]
                    ),
                    "nearest_reference_start_PCW": int(
                        item["nearest_reference_start"]
                    ),
                    "nearest_reference_is_contaminated_PCW": bool(
                        item["nearest_reference_is_contaminated"]
                    ),
                    "nearest_reference_start_RAW": int(
                        raw_item["nearest_reference_start"]
                    ),
                    "nearest_reference_is_contaminated_RAW": bool(
                        raw_item["nearest_reference_is_contaminated"]
                    ),
                    "d3_distance_PCW": float(item["d3_distance"]),
                    "d3_distance_RAW": float(raw_item["d3_distance"]),
                    "reference_count": int(item["k_neighbors"]),
                }
                row_out.update(
                    {
                        proxy: float(feature_row[feature_position])
                        for proxy, feature_position in proxy_indices.items()
                    }
                )
                query_output_rows.append(row_out)
            if query_output_rows:
                if series_patch_writer is None:
                    series_patch_stream = series_patch_tmp.open("w", newline="")
                    series_patch_writer = csv.DictWriter(
                        series_patch_stream, fieldnames=list(query_output_rows[0])
                    )
                    series_patch_writer.writeheader()
                series_patch_writer.writerows(query_output_rows)
                series_patch_stream.flush()
                seq_patch_count += len(query_output_rows)
                contamination_pcw_sum += sum(
                    item["contamination_rate_k10_PCW"]
                    for item in query_output_rows
                )
                contamination_raw_sum += sum(
                    item["contamination_rate_k10_RAW"]
                    for item in query_output_rows
                )
                for proxy in PROXIES:
                    proxy_sums[proxy] += sum(
                        item[proxy] for item in query_output_rows
                    )
            del by_geometry, expanded, pcw_rows, raw_rows_for_query
            del query_output_rows
        if series_patch_stream is not None:
            series_patch_stream.close()
        if seq_patch_count:
            os.replace(series_patch_tmp, series_patch_path)
            patch_chunk_paths.append(series_patch_path)
        elif series_patch_tmp.exists():
            series_patch_tmp.unlink()
        audit_row = {
            "series": series,
            "group": str(row.group_id),
            "stratum": str(row.stratum),
            "status": "SCORED" if seq_patch_count else "NO_K10_QUERY_REFERENCES",
            "event_count": int(len(intervals)),
            "anomalous_query_patch_count": int(seq_patch_count),
            "insufficient_k10_query_windows": int(insufficient_k10_queries),
            "reference_windows": int(len(reference_indices)),
            "valid_query_windows": int(len(valid_queries)),
            "token_content_sha256": token_sha256,
            "labels_sha256": labels_sha256,
        }
        sequence_audit.append(audit_row)
        series_summary = None
        if seq_patch_count:
            series_summary = {
                "series": series,
                "group": str(row.group_id),
                "stratum": str(row.stratum),
                "contamination_rate_k10_PCW": (
                    contamination_pcw_sum / seq_patch_count
                ),
                "contamination_rate_k10_RAW": (
                    contamination_raw_sum / seq_patch_count
                ),
                "event_count": int(len(intervals)),
                "mean_event_length": float(event_lengths.mean()),
                "median_event_length": float(np.median(event_lengths)),
                **{
                    proxy: proxy_sums[proxy] / seq_patch_count
                    for proxy in PROXIES
                },
            }
            series_summaries.append(series_summary)
        patch_observation_count += seq_patch_count
        chunk = {
            "status": "PASS_PREAL_SERIES",
            "series": series,
            "group": str(row.group_id),
            "stratum": str(row.stratum),
            "lineage_manifest_sha256": LINEAGE_SHA256,
            "code_sha256": code_sha256,
            "d_a_evaluation_sha256": da_sha256,
            "rr_artifact_sha256": rr_sha256,
            "token_sha256": token_sha256,
            "labels_sha256": labels_sha256,
            "patch_rows_path": str(series_patch_path) if seq_patch_count else None,
            "patch_rows_sha256": (
                sha256_file(series_patch_path) if seq_patch_count else None
            ),
            "patch_observation_count": int(seq_patch_count),
            "sequence_audit": audit_row,
            "series_summary": series_summary,
        }
        write_json(series_chunk_path, chunk)
        del tokens, geometries, reference_tokens, normalized_reference_tokens, labels
        del rr_features, rr_valid, rr_starts
        gc.collect()
        torch.cuda.empty_cache()
        if host_available_gib() < 20:
            raise RuntimeError("Host available memory fell below 20 GiB during P-REAL")

    if len(sequence_audit) != len(index):
        raise RuntimeError("P-REAL resumable chunks do not cover the D-A OOF set")
    if patch_observation_count == 0:
        raise RuntimeError("P-REAL found no anomalous OOF query patches")
    import csv

    combined_tmp = patch_path.with_suffix(".csv.tmp")
    combined_rows = 0
    combined_writer = None
    combined_header = None
    with combined_tmp.open("w", newline="") as destination:
        for chunk_path in patch_chunk_paths:
            with chunk_path.open("r", newline="") as source:
                reader = csv.reader(source)
                header = next(reader, None)
                if not header:
                    raise RuntimeError(
                        f"P-REAL per-series patch CSV is empty: {chunk_path}"
                    )
                if combined_writer is None:
                    combined_writer = csv.writer(destination)
                    combined_header = header
                    combined_writer.writerow(header)
                elif header != combined_header:
                    raise RuntimeError(
                        f"P-REAL patch CSV schema mismatch: {chunk_path}"
                    )
                for row_values in reader:
                    combined_writer.writerow(row_values)
                    combined_rows += 1
    if combined_rows != patch_observation_count:
        raise RuntimeError(
            "P-REAL patch CSV row count differs from resumable series receipts"
        )
    os.replace(combined_tmp, patch_path)
    series_frame = pd.DataFrame(series_summaries)
    summary, group_frame = summarize_p_real(series_frame)
    group_path = P5_OUTPUT / "p_real_group_proxy_summary.csv"
    group_frame.to_csv(group_path, index=False)
    sequence_frame = pd.DataFrame(sequence_audit)
    sequence_path = P5_OUTPUT / "p_real_sequence_audit.csv"
    sequence_frame.to_csv(sequence_path, index=False)
    insufficient_k10_total = int(
        pd.to_numeric(
            sequence_frame.get(
                "insufficient_k10_query_windows", pd.Series(dtype=np.int64)
            ),
            errors="coerce",
        )
        .fillna(0)
        .sum()
    )
    chunk_inventory = [
        {"path": str(path), "sha256": sha256_file(path)}
        for path in sorted(chunk_root.glob("*.json"))
    ]
    if len(chunk_inventory) != len(index):
        raise RuntimeError("P-REAL series chunk inventory does not cover its scope")
    chunk_inventory_sha256 = hashlib.sha256(
        json.dumps(chunk_inventory, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    event_end.record()
    torch.cuda.synchronize(0)
    gpu_seconds = float(event_start.elapsed_time(event_end) / 1000.0)
    append_gpu_ledger(
        purpose="P-REAL cache-only OOF nearest-reference contamination audit",
        gpu_seconds=gpu_seconds,
        n_forward=0,
        inputs={
            "lineage_sha256": LINEAGE_SHA256,
            "common_valid_series": sorted(common_names),
            "d_a_evaluation_sha256": sha256_file(receipt_path),
            "d_a_common_valid_series_sha256": sha256_file(common_series_path),
            "d_a_metrics_sha256": sha256_file(metrics_path),
        },
        status="ok",
        code_paths=(
            Path(__file__),
            HERE / "p5_real_analysis.py",
            HERE / "rr_features.py",
            HERE / "p5_development.py",
        ),
    )
    output_artifacts = {
        path.name: {"path": str(path), "sha256": sha256_file(path)}
        for path in (patch_path, sequence_path, group_path)
    }
    report = {
        **summary,
        "scope": "D-A common-valid OOF series; lineage-filtered frozen DEV pool",
        "lineage_manifest_sha256": LINEAGE_SHA256,
        "s1_expert_input_fix": True,
        "run_manifest_path": str(manifest_path),
        "run_code_sha256": code_sha256,
        "series_chunk_code_sha256": chunk_code_sha256,
        "series_chunk_count": len(chunk_inventory),
        "series_chunk_inventory_sha256": chunk_inventory_sha256,
        "aggregation_recovery": (
            {
                "receipt_path": str(AGGREGATION_RECOVERY_RECEIPT),
                "receipt_sha256": sha256_file(AGGREGATION_RECOVERY_RECEIPT),
                "original_manifest_backup_path": str(PRE_RECOVERY_MANIFEST),
                "original_manifest_backup_sha256": sha256_file(
                    PRE_RECOVERY_MANIFEST
                ),
                "n_series_chunks_reused": len(chunk_inventory),
                "groups_spanning_multiple_strata": recovery_plan.get(
                    "groups_spanning_multiple_strata", []
                ),
                "failed_attempt_log_path": recovery_plan.get(
                    "failed_attempt_log_path"
                ),
                "failed_attempt_log_sha256": recovery_plan.get(
                    "failed_attempt_log_sha256"
                ),
            }
            if recovery_plan is not None
            else None
        ),
        "run_output_artifacts": output_artifacts,
        "d_a_evaluation_sha256": sha256_file(receipt_path),
        "d_a_common_valid_series_sha256": sha256_file(common_series_path),
        "d_a_metrics_sha256": sha256_file(metrics_path),
        "pool_audit": pool_audit,
        "d_a_common_valid_series_path": str(common_series_path),
        "common_valid_series": int(len(common_names)),
        "series_with_anomaly_labels": int(
            sequence_frame.event_count.fillna(0).gt(0).sum()
        ),
        "series_with_scored_k10_patches": int(
            sequence_frame.status.eq("SCORED").sum()
        ),
        "series_without_anomaly_labels": int(
            sequence_frame.status.eq("NO_ANOMALY_QUERY_PATCHES").sum()
        ),
        "series_without_k10_references": int(
            sequence_frame.status.eq("NO_K10_QUERY_REFERENCES").sum()
        ),
        "valid_query_windows_with_fewer_than_k10_references": insufficient_k10_total,
        "sequence_audit_path": str(sequence_path),
        "sequence_audit_sha256": sha256_file(sequence_path),
        "patch_rows_path": str(patch_path),
        "patch_rows_sha256": sha256_file(patch_path),
        "group_summary_path": str(group_path),
        "group_summary_sha256": sha256_file(group_path),
        "encoder_forwards": 0,
        "labels_used_only_for": [
            "selecting anomalous query patches",
            "marking whether each reference window overlaps an anomaly",
            "summarizing event count and lengths",
        ],
        "external_data_or_labels_accessed": False,
        "EDB_accessed": False,
        "gpu": gpu,
        "cuda_event_seconds": gpu_seconds,
        "wall_seconds": float(time.perf_counter() - started),
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    write_json(P5_RESULTS / "p_real_evaluation.json", report)
    run_manifest.update(
        {
            "status": "PASS_P_REAL_RUN_COMPLETED",
            "series_chunk_code_sha256": chunk_code_sha256,
            "series_chunk_count": len(sequence_audit),
            "series_chunk_inventory_sha256": chunk_inventory_sha256,
            "aggregation_recovery_plan_sha256": (
                sha256_file(AGGREGATION_RECOVERY_RECEIPT)
                if recovery_plan is not None
                else None
            ),
            "output_artifacts": output_artifacts,
            "patch_observation_count": patch_observation_count,
            "summary_path": str(P5_RESULTS / "p_real_evaluation.json"),
            "summary_sha256": sha256_file(P5_RESULTS / "p_real_evaluation.json"),
            "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
    )
    write_json(manifest_path, run_manifest)
    return report


if __name__ == "__main__":
    print(json.dumps(run_p_real(), indent=2, sort_keys=True), flush=True)
