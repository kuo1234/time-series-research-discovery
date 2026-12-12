#!/usr/bin/env python3
"""Metadata-only S5-P4 MCM candidate preparation (C2).

Reads only the registered MCM series/domain/group/value-path/point-count
fields and the numeric values files. It never opens MCM labels or label paths.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
import csv
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HOME = Path.home()
ROOT = HOME / "core2612/S5_P4"
RESULTS = ROOT / "results"
EXTERNAL = ROOT / "external/MCM"
GRID_OUT = EXTERNAL / "grids"
SCORE_OUT = EXTERNAL / "zero_shot_scores"
INPUTS = EXTERNAL / "inputs"
TOKEN_CACHE = ROOT / "external/token_cache"

S4_CODE = HOME / "core2612/S4_MAIN/lab_remote/code"
MCM_ROOT = HOME / "core2612/S4_DATA/confirm_v1"
MCM_MAP = MCM_ROOT / "unsealed_mcm/mcm_domain_map.csv"
DECISION_PATH = RESULTS / "decision.json"
PURPOSE = "S5_P4_MCM_LABEL_FREE"
LEDGER = HOME / "core2612/S4_LEDGER/stage4_ledger.jsonl"

sys.path.insert(0, str(S4_CODE))
import lab  # noqa: E402
from e20_equal_count import dist_stats  # noqa: E402
from e8_pw_design import pw  # noqa: E402

W, STRIDE, R = 240, 60, 400
ARMS = ("RAW_k3", "RAW_x30", "PCW_k3", "PCW_x30")
MAP_COLUMNS = ["series_id", "domain", "group_id", "values_path", "point_count"]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def ledger_entries(purpose: str) -> list[dict]:
    if not LEDGER.is_file():
        return []
    entries = []
    with LEDGER.open() as handle:
        for line in handle:
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if item.get("purpose") == purpose:
                entries.append(item)
    return entries


def safe_mcm_values_path(relative: str) -> Path:
    rel = Path(relative)
    if rel.is_absolute() or ".." in rel.parts or rel.parts[:2] != ("values", "mcm"):
        raise RuntimeError(f"Unsafe MCM values_path: {relative}")
    root = MCM_ROOT.resolve(strict=True)
    path = (root / rel).resolve(strict=True)
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise RuntimeError(f"MCM values_path escapes the input root: {relative}") from exc
    if not path.is_file():
        raise RuntimeError(f"Registered MCM numeric values file is missing: {relative}")
    return path


def read_mcm_values(path: Path, expected_length: int) -> np.ndarray:
    """Read only the numeric Value field from the registered Timestamp/Value TSV."""
    values = []
    with path.open("r", encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream, delimiter="\t")
        header = next(rows, None)
        if header is None or [part.strip().casefold() for part in header] != ["timestamp", "value"]:
            raise RuntimeError(f"{path}: expected exactly Timestamp and Value columns")
        for line_no, row in enumerate(rows, start=2):
            if len(row) != 2:
                raise RuntimeError(f"{path}:{line_no}: expected exactly two TSV columns")
            try:
                values.append(float(row[1]))
            except ValueError:
                # Missing/invalid numeric observations remain NaN and are
                # classified as label-free ineligible; never impute them.
                values.append(float("nan"))
    result = np.asarray(values, dtype=np.float64)
    if len(result) != int(expected_length):
        raise RuntimeError(f"{path}: {len(result)} values; metadata expects {expected_length}")
    return result


def safe_stem(value: str) -> str:
    result = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("._")
    return result or hashlib.sha256(str(value).encode()).hexdigest()[:16]


def readout_valid(grid: np.ndarray, starts: np.ndarray, length: int) -> tuple[np.ndarray, int, float]:
    """E22 stitch: only valid query windows contribute; uncovered points use median."""
    import i96_core as core

    values = np.asarray(grid)
    starts = np.asarray(starts, dtype=np.int64)
    if len(values) != len(starts) or not len(starts):
        raise ValueError("Valid MCM readout requires matching nonempty grid and starts")
    tensor = torch.from_numpy(np.asarray(values, dtype=np.float32).reshape(-1, 15, 15))
    vectors = core.grid_to_window_vectors(tensor, core.coarse_centres()).cpu().numpy()
    total = np.zeros(length, dtype=np.float64)
    count = np.zeros(length, dtype=np.int64)
    for vector, start in zip(vectors, starts):
        start = int(start)
        total[start : start + W] += lab.resample(vector, W)
        count[start : start + W] += 1
    covered = count > 0
    score = np.full(length, np.nan, dtype=np.float64)
    score[covered] = total[covered] / count[covered]
    finite = np.isfinite(score)
    if not finite.any():
        raise RuntimeError("A nonempty valid query set produced no covered point")
    fill = float(np.median(score[finite]))
    n_uncovered = int((~covered).sum())
    score[~covered] = fill
    if not np.isfinite(score).all():
        raise RuntimeError("E22 median fill left nonfinite score points")
    return score.astype(np.float32), n_uncovered, fill


def run() -> dict:
    if os.environ.get("S4LAB_DEVICE") != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("MCM encoding/grid preparation requires the shared CUDA slot")
    if os.environ.get("S4LAB_WEIGHTS") in (None, "", "/nonexistent/no_encode_allowed.pt"):
        raise RuntimeError("Registered encoder checkpoint is required for new MCM forwards")
    torch.cuda.set_per_process_memory_fraction(0.08)
    if not DECISION_PATH.is_file():
        raise RuntimeError("P4 development-screen decision is missing")
    decision = json.loads(DECISION_PATH.read_text())
    if decision.get("status") != "PASS_DEV_SCREEN" or decision.get("external_data_or_labels_accessed") is not False:
        raise RuntimeError("MCM label-free preparation requires P4 PASS_DEV_SCREEN")
    started_marker = RESULTS / "mcm_label_free_prepare_started.json"
    retry_marker = RESULTS / "mcm_label_free_prepare_retry1_started.json"
    failed_attempt_path = RESULTS / "mcm_label_free_prepare_attempt1_failed.json"
    summary_path = RESULTS / "mcm_label_free_prepare.json"
    manifest_path = EXTERNAL / "label_free_manifest.csv"
    if summary_path.exists() or manifest_path.exists():
        raise RuntimeError("MCM preparation has completed or produced a manifest; refusing a rerun")
    if ledger_entries(PURPOSE):
        raise RuntimeError("MCM encoder ledger already contains this run tag; refusing a rerun")
    retrying_after_pre_forward_failure = started_marker.exists()
    prior_marker_sha256 = None
    if retrying_after_pre_forward_failure:
        previous = json.loads(started_marker.read_text())
        if (
            previous.get("scope") != "all 60 domain-map rows / 9 domains, metadata-only"
            or previous.get("ledger_purpose") != PURPOSE
            or previous.get("label_npz_path_or_labels_read") is not False
        ):
            raise RuntimeError("Existing MCM start marker is not the known label-free attempt")
        if retry_marker.exists() or failed_attempt_path.exists():
            raise RuntimeError("MCM parser-repair retry already started; refusing another rerun")
        for directory in (GRID_OUT, SCORE_OUT):
            if directory.exists() and any(directory.glob("*.npz")):
                raise RuntimeError(f"Existing MCM outputs found in {directory}; refusing a rerun")
        prior_marker_sha256 = sha256_file(started_marker)
    elif retry_marker.exists() or failed_attempt_path.exists():
        raise RuntimeError("MCM retry artifacts exist without the original start marker")

    # Do not read source_path, label_npz, label values, or any unsealed labels.
    metadata = pd.read_csv(MCM_MAP, usecols=MAP_COLUMNS)
    metadata["series_id"] = metadata.series_id.astype(str)
    metadata["domain"] = metadata.domain.astype(str)
    metadata["group_id"] = metadata.group_id.astype(str)
    metadata["values_path"] = metadata.values_path.astype(str)
    metadata["point_count"] = pd.to_numeric(metadata.point_count, errors="raise").astype(int)
    metadata = metadata.sort_values("series_id", kind="stable").reset_index(drop=True)
    if len(metadata) != 60 or metadata.series_id.nunique() != 60 or metadata.domain.nunique() != 9:
        raise RuntimeError("C2 MCM preparation scope must be exactly 60 rows across 9 domains")

    EXTERNAL.mkdir(parents=True, exist_ok=True)
    GRID_OUT.mkdir(parents=True, exist_ok=True)
    SCORE_OUT.mkdir(parents=True, exist_ok=True)
    INPUTS.mkdir(parents=True, exist_ok=True)
    TOKEN_CACHE.mkdir(parents=True, exist_ok=True)
    lab.CACHE = TOKEN_CACHE
    safe_metadata = metadata[MAP_COLUMNS].copy()
    metadata_copy = INPUTS / "mcm_label_free_metadata.csv"
    safe_metadata.to_csv(metadata_copy, index=False)
    start_info = {
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "decision_sha256": sha256_file(DECISION_PATH),
        "scope": "all 60 domain-map rows / 9 domains, metadata-only",
        "map_columns_read": MAP_COLUMNS,
        "label_npz_path_or_labels_read": False,
        "ledger_purpose": PURPOSE,
        "code_sha256": sha256_file(Path(__file__)),
        "metadata_sha256": sha256_file(metadata_copy),
    }
    if retrying_after_pre_forward_failure:
        if sha256_file(metadata_copy) != json.loads(started_marker.read_text()).get("metadata_sha256"):
            raise RuntimeError("MCM metadata copy changed since the failed pre-forward attempt")
        write_json(failed_attempt_path, {
            "status": "STOPPED_PRE_FORWARD_PARSER_ERROR",
            "original_start_marker_sha256": prior_marker_sha256,
            "failure": "Numeric-only loader rejected the Timestamp/Value header before encoder forward.",
            "matching_encoder_ledger_entries": 0,
            "mcm_grid_npz_files": 0,
            "mcm_zero_shot_score_npz_files": 0,
            "labels_read": False,
        })
        start_info["retry_of_start_marker_sha256"] = prior_marker_sha256
        start_info["retry_reason"] = "TSV Value-column parser correction after verified pre-forward failure."
        write_json(retry_marker, start_info)
    else:
        write_json(started_marker, start_info)

    rows = []
    forwards = 0
    n_short = 0
    n_nonfinite = 0
    n_degenerate = 0
    n_no_valid_reference = 0
    torch.cuda.synchronize()
    stage_started = time.perf_counter()
    for i, row in enumerate(metadata.itertuples(index=False), 1):
        series_id, domain, group = str(row.series_id), str(row.domain), str(row.group_id)
        T = int(row.point_count)
        stem = safe_stem(series_id)
        if T < W:
            n_short += 1
            rows.append({
                "series_id": series_id,
                "domain": domain,
                "group_id": group,
                "point_count": T,
                "status": "ineligible_short",
                "n_windows": 0,
                "n_valid_query_windows": 0,
                "n_no_reference_query_windows": 0,
                "new_encoder_forwards": 0,
                "label_fields_read": False,
            })
            continue

        value_path = safe_mcm_values_path(str(row.values_path))
        values = read_mcm_values(value_path, T)
        values_sha256 = sha256_file(value_path)
        n_nonfinite_values = int((~np.isfinite(values)).sum())
        n_candidate_windows = len(lab.starts_of(T, W, STRIDE))
        if n_nonfinite_values:
            n_nonfinite += 1
            rows.append({
                "series_id": series_id,
                "domain": domain,
                "group_id": group,
                "point_count": T,
                "status": "ineligible_nonfinite",
                "n_windows": 0,
                "n_candidate_windows": n_candidate_windows,
                "n_valid_query_windows": 0,
                "n_no_reference_query_windows": 0,
                "n_nonfinite_values": n_nonfinite_values,
                "new_encoder_forwards": 0,
                "values_sha256": values_sha256,
                "label_fields_read": False,
            })
            continue
        if float(np.ptp(values)) == 0.0:
            n_degenerate += 1
            rows.append({
                "series_id": series_id,
                "domain": domain,
                "group_id": group,
                "point_count": T,
                "status": "ineligible_degenerate",
                "n_windows": 0,
                "n_candidate_windows": n_candidate_windows,
                "n_valid_query_windows": 0,
                "n_no_reference_query_windows": 0,
                "n_nonfinite_values": 0,
                "new_encoder_forwards": 0,
                "values_sha256": values_sha256,
                "label_fields_read": False,
            })
            continue

        normalized = lab.own(values)
        images, starts = lab.render(normalized, W=W, S=STRIDE, px=240)
        token_path = TOKEN_CACHE / f"tok_{lab._sha(images)[:24]}_12.npz"
        if token_path.exists():
            raise RuntimeError(f"{series_id}: isolated token cache unexpectedly contains this input")
        tokens = lab.tokens(images, layers=(12,), tag=PURPOSE)[12].astype(np.float32)
        if tokens.shape != (len(starts), 225, 896) or not np.isfinite(tokens).all():
            raise RuntimeError(f"{series_id}: invalid layer-12 token tensor")
        forwards += len(images)

        n = len(starts)
        refs = np.arange(n) if n <= R else np.unique(np.linspace(0, n - 1, R).round().astype(int))
        allowed = np.abs(starts[:, None] - starts[refs][None, :]) >= W
        c_all = allowed.sum(axis=1)
        valid_q = c_all > 0
        valid_indices = np.flatnonzero(valid_q)
        invalid_indices = np.flatnonzero(~valid_q)
        common = {
            "series_id": series_id,
            "domain": domain,
            "group_id": group,
            "point_count": T,
            "n_windows": n,
            "n_references": int(len(refs)),
            "n_valid_query_windows": int(len(valid_indices)),
            "n_no_reference_query_windows": int(len(invalid_indices)),
            "new_encoder_forwards": int(len(images)),
            "values_sha256": values_sha256,
            "token_cache_sha256": sha256_file(token_path),
            "label_fields_read": False,
        }
        if not len(valid_indices):
            n_no_valid_reference += 1
            grid_path = GRID_OUT / f"{stem}.npz"
            np.savez_compressed(
                grid_path,
                starts=starts.astype(np.int32),
                reference_indices=refs.astype(np.int32),
                valid_query_indices=np.asarray([], dtype=np.int32),
                invalid_query_indices=invalid_indices.astype(np.int32),
                c=c_all.astype(np.int32),
            )
            rows.append({
                **common,
                "status": "no_valid_reference",
                "grid_path": str(grid_path),
                "grid_sha256": sha256_file(grid_path),
                "zero_shot_score_path": "",
                "zero_shot_score_sha256": "",
                "n_uncovered_points_after_valid_stitch": T,
            })
            continue

        valid_allowed = allowed[valid_indices]
        valid_starts = starts[valid_indices]
        grids: dict[str, np.ndarray] = {
            "starts": starts.astype(np.int32),
            "reference_indices": refs.astype(np.int32),
            "valid_query_indices": valid_indices.astype(np.int32),
            "invalid_query_indices": invalid_indices.astype(np.int32),
            "valid_starts": valid_starts.astype(np.int32),
            "c": c_all.astype(np.int32),
        }
        point_scores = {}
        uncovered_by_arm = {}
        pcw_tokens = pw(tokens, 0.1)
        for space, features in (("RAW", tokens), ("PCW", pcw_tokens)):
            # Only valid queries are submitted to distance statistics. A
            # query with c=0 is omitted entirely, never converted to score 0.
            stats = dist_stats(features[valid_indices], features[refs], valid_allowed)
            for stat in ("k3", "x30"):
                arm = f"{space}_{stat}"
                grid = np.asarray(stats[stat], dtype=np.float32)
                if grid.shape != (len(valid_indices), 225) or not np.isfinite(grid).all():
                    raise RuntimeError(f"{series_id}/{arm}: invalid valid-query grid")
                stored_grid = grid.astype(np.float16)
                grids[arm] = stored_grid
                score, n_uncovered, fill_median = readout_valid(stored_grid, valid_starts, T)
                point_scores[arm] = score
                uncovered_by_arm[arm] = {
                    "n_uncovered_points": n_uncovered,
                    "median_fill_value": fill_median,
                }

        grid_path = GRID_OUT / f"{stem}.npz"
        score_path = SCORE_OUT / f"{stem}.npz"
        np.savez_compressed(grid_path, **grids)
        np.savez_compressed(score_path, **point_scores)
        rows.append({
            **common,
            "status": "prepared",
            "grid_path": str(grid_path),
            "grid_sha256": sha256_file(grid_path),
            "zero_shot_score_path": str(score_path),
            "zero_shot_score_sha256": sha256_file(score_path),
            "n_uncovered_points_after_valid_stitch": int(
                next(iter(uncovered_by_arm.values()))["n_uncovered_points"]
            ),
            "uncovered_point_median_fill_by_arm": uncovered_by_arm,
            "grid_contains_valid_queries_only": True,
        })
        if i % 10 == 0 or i == len(metadata):
            print(f"MCM label-free prepare {i}/{len(metadata)}", flush=True)

    torch.cuda.synchronize()
    elapsed_stage_seconds = time.perf_counter() - stage_started
    manifest = pd.DataFrame(rows)
    manifest.to_csv(manifest_path, index=False)
    if len(manifest) != 60 or manifest.series_id.nunique() != 60:
        raise RuntimeError("MCM label-free manifest is incomplete")
    status_counts = manifest.status.value_counts().to_dict()
    encoder_ledger = ledger_entries(PURPOSE)
    if sum(int(e.get("n_forward", 0)) for e in encoder_ledger) != forwards:
        raise RuntimeError("MCM forward count differs from encoder ledger")
    gpu_seconds = float(sum(float(e.get("gpu_seconds", 0.0)) for e in encoder_ledger))
    result = {
        "status": "PASS_LABEL_FREE_ONLY",
        "n_candidates": int(len(manifest)),
        "n_domains": int(manifest.domain.nunique()),
        "n_groups": int(manifest.group_id.nunique()),
        "status_counts": {str(k): int(v) for k, v in sorted(status_counts.items())},
        "ineligible_short": int(n_short),
        "ineligible_nonfinite": int(n_nonfinite),
        "ineligible_degenerate": int(n_degenerate),
        "no_valid_reference": int(n_no_valid_reference),
        "prepared_for_zero_shot": int(status_counts.get("prepared", 0)),
        "new_encoder_forwards": int(forwards),
        "gpu_seconds": gpu_seconds,
        "elapsed_stage_seconds": float(elapsed_stage_seconds),
        "reference_cap": R,
        "window_points": W,
        "stride_points": STRIDE,
        "valid_query_policy": "c>0 queries only; invalid queries omitted from stitch; uncovered points median-filled per E22",
        "no_valid_reference_policy": "whole sequence marked no_valid_reference; not scored",
        "short_policy": "point_count < 240 => ineligible_short; not encoded/scored",
        "nonfinite_policy": "blank/invalid/nonfinite Value observations are not imputed; series marked ineligible_nonfinite",
        "degenerate_policy": "constant numeric Value series marked ineligible_degenerate; not encoded/scored",
        "zero_shot_arms": list(ARMS),
        "grouping_unit": "domain",
        "labels_read": False,
        "label_npz_or_label_path_accessed": False,
        "external_metrics_or_model_training": False,
        "manifest_path": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "metadata_copy_sha256": sha256_file(metadata_copy),
        "code_sha256": sha256_file(Path(__file__)),
        "decision_sha256": sha256_file(DECISION_PATH),
        "retry_attempt": bool(retrying_after_pre_forward_failure),
        "previous_failed_attempt_sha256": prior_marker_sha256,
    }
    write_json(summary_path, result)
    print(json.dumps({
        "status": result["status"],
        "n_candidates": result["n_candidates"],
        "status_counts": result["status_counts"],
        "new_encoder_forwards": result["new_encoder_forwards"],
        "gpu_seconds": result["gpu_seconds"],
        "labels_read": False,
        "manifest_sha256": result["manifest_sha256"],
    }, indent=2), flush=True)
    return result


if __name__ == "__main__":
    run()
