#!/usr/bin/env python3
"""Finish the MCM label-free run after a same-run token-cache reuse guard.

Previously completed grid/score artifacts are verified and retained. Repeated
identical image tensors reuse their already-forwarded token cache; only missing
unique cache entries cause new encoder forwards.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import s5_p4_mcm_prepare as prep

ROOT = prep.ROOT
RESULTS = prep.RESULTS
EXTERNAL = prep.EXTERNAL
GRID_OUT = prep.GRID_OUT
SCORE_OUT = prep.SCORE_OUT
TOKEN_CACHE = prep.TOKEN_CACHE
LEDGER = prep.LEDGER
PURPOSE = prep.PURPOSE
W, STRIDE, R = prep.W, prep.STRIDE, prep.R
ARMS = prep.ARMS

START_MARKER = RESULTS / "mcm_label_free_prepare_started.json"
RETRY1_MARKER = RESULTS / "mcm_label_free_prepare_retry1_started.json"
FAILED1 = RESULTS / "mcm_label_free_prepare_attempt1_failed.json"
FAILED_RETRY1 = RESULTS / "mcm_label_free_prepare_retry1_failed.json"
RESUME_MARKER = RESULTS / "mcm_label_free_prepare_resume_started.json"
SUMMARY_PATH = RESULTS / "mcm_label_free_prepare.json"
MANIFEST_PATH = EXTERNAL / "label_free_manifest.csv"
RETRY1_STATUS = ROOT / "logs/mcm_prepare_retry1.status"
RETRY1_CODE_SHA256 = "32d2e510bc44a93441868231597e5b956859772fe47bdfedc82e6bdf60802359"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")


def score_uncovered(grid: np.ndarray, starts: np.ndarray, length: int) -> dict:
    _, n_uncovered, median_fill = prep.readout_valid(grid, starts, length)
    return {
        "n_uncovered_points": n_uncovered,
        "median_fill_value": median_fill,
    }


def verify_existing_artifact(
    series_id: str,
    status: str,
    grid_path: Path,
    score_path: Path,
    starts: np.ndarray,
    refs: np.ndarray,
    valid_indices: np.ndarray,
    invalid_indices: np.ndarray,
    allowed_count: np.ndarray,
    T: int,
) -> dict:
    if not grid_path.is_file():
        raise RuntimeError(f"{series_id}: expected an existing partial-run grid")
    with np.load(grid_path, allow_pickle=False) as archive:
        grid = {key: np.asarray(archive[key]) for key in archive.files}
    base_required = {
        "starts", "reference_indices", "valid_query_indices",
        "invalid_query_indices", "c",
    }
    if not base_required.issubset(grid):
        raise RuntimeError(f"{series_id}: incomplete prior MCM grid")
    if not np.array_equal(grid["starts"], starts):
        raise RuntimeError(f"{series_id}: prior grid starts differ from numeric values")
    if not np.array_equal(grid["reference_indices"], refs):
        raise RuntimeError(f"{series_id}: prior grid reference selection differs")
    if not np.array_equal(grid["valid_query_indices"], valid_indices):
        raise RuntimeError(f"{series_id}: prior valid-query mask differs")
    if not np.array_equal(grid["invalid_query_indices"], invalid_indices):
        raise RuntimeError(f"{series_id}: prior invalid-query mask differs")
    if not np.array_equal(grid["c"], allowed_count):
        raise RuntimeError(f"{series_id}: prior allowed-reference counts differ")

    grid_sha = sha256_file(grid_path)
    if status == "no_valid_reference":
        if len(valid_indices) or np.any(allowed_count > 0) or score_path.exists():
            raise RuntimeError(f"{series_id}: no_valid_reference partial artifact is inconsistent")
        if set(grid) != base_required:
            raise RuntimeError(f"{series_id}: no_valid_reference grid unexpectedly has arm scores")
        return {
            "grid_path": str(grid_path),
            "grid_sha256": grid_sha,
            "zero_shot_score_path": "",
            "zero_shot_score_sha256": "",
            "n_uncovered_points_after_valid_stitch": T,
            "uncovered_point_median_fill_by_arm": {},
            "grid_contains_valid_queries_only": True,
        }

    if status != "prepared" or not len(valid_indices) or not score_path.is_file():
        raise RuntimeError(f"{series_id}: prior prepared grid/score pair is incomplete")
    if not np.array_equal(grid["valid_starts"], starts[valid_indices]):
        raise RuntimeError(f"{series_id}: prior valid-query starts differ")
    if set(grid) != base_required | {"valid_starts"} | set(ARMS):
        raise RuntimeError(f"{series_id}: prior prepared grid has an unexpected schema")
    with np.load(score_path, allow_pickle=False) as archive:
        scores = {key: np.asarray(archive[key]) for key in archive.files}
    if set(scores) != set(ARMS):
        raise RuntimeError(f"{series_id}: prior score file has an unexpected schema")
    uncovered = {}
    n_uncovered = None
    for arm in ARMS:
        if grid[arm].shape != (len(valid_indices), 225) or not np.isfinite(grid[arm]).all():
            raise RuntimeError(f"{series_id}/{arm}: invalid prior MCM grid")
        if scores[arm].shape != (T,) or not np.isfinite(scores[arm]).all():
            raise RuntimeError(f"{series_id}/{arm}: invalid prior MCM point scores")
        stats = score_uncovered(grid[arm], starts[valid_indices], T)
        uncovered[arm] = stats
        n_uncovered = stats["n_uncovered_points"]
    return {
        "grid_path": str(grid_path),
        "grid_sha256": grid_sha,
        "zero_shot_score_path": str(score_path),
        "zero_shot_score_sha256": sha256_file(score_path),
        "n_uncovered_points_after_valid_stitch": int(n_uncovered),
        "uncovered_point_median_fill_by_arm": uncovered,
        "grid_contains_valid_queries_only": True,
    }


def run() -> dict:
    if os.environ.get("S4LAB_DEVICE") != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("MCM resume requires the shared CUDA slot")
    if os.environ.get("S4LAB_WEIGHTS") in (None, "", "/nonexistent/no_encode_allowed.pt"):
        raise RuntimeError("Registered encoder checkpoint is required for missing unique tokens")
    torch.cuda.set_per_process_memory_fraction(0.08)
    decision = json.loads(prep.DECISION_PATH.read_text())
    if decision.get("status") != "PASS_DEV_SCREEN" or decision.get("external_data_or_labels_accessed") is not False:
        raise RuntimeError("MCM resume requires a label-free PASS_DEV_SCREEN decision")
    if not START_MARKER.is_file() or not RETRY1_MARKER.is_file() or not FAILED1.is_file():
        raise RuntimeError("MCM retry history is incomplete")
    retry1 = json.loads(RETRY1_MARKER.read_text())
    if retry1.get("code_sha256") != RETRY1_CODE_SHA256:
        raise RuntimeError("Retry-1 code hash differs from the known stopped run")
    if SUMMARY_PATH.exists() or MANIFEST_PATH.exists() or RESUME_MARKER.exists() or FAILED_RETRY1.exists():
        raise RuntimeError("MCM resume outputs/markers already exist; refusing a rerun")
    status_text = RETRY1_STATUS.read_text().strip()
    if not status_text.startswith("exit_code=1 "):
        raise RuntimeError("Retry-1 did not stop with the expected cache-reuse guard failure")

    metadata = pd.read_csv(prep.MCM_MAP, usecols=prep.MAP_COLUMNS)
    metadata["series_id"] = metadata.series_id.astype(str)
    metadata["domain"] = metadata.domain.astype(str)
    metadata["group_id"] = metadata.group_id.astype(str)
    metadata["values_path"] = metadata.values_path.astype(str)
    metadata["point_count"] = pd.to_numeric(metadata.point_count, errors="raise").astype(int)
    metadata = metadata.sort_values("series_id", kind="stable").reset_index(drop=True)
    if len(metadata) != 60 or metadata.series_id.nunique() != 60 or metadata.domain.nunique() != 9:
        raise RuntimeError("C2 MCM scope must remain 60 series / 9 domains")

    initial_marker = json.loads(START_MARKER.read_text())
    retry1_failure = json.loads(FAILED1.read_text())
    metadata_copy = prep.INPUTS / "mcm_label_free_metadata.csv"
    if sha256_file(metadata_copy) != initial_marker.get("metadata_sha256"):
        raise RuntimeError("MCM metadata-only copy changed since initial preparation")
    if retry1_failure.get("labels_read") is not False:
        raise RuntimeError("The pre-forward parser-failure record is not label-free")
    prep.lab.CACHE = TOKEN_CACHE

    ledger_before = prep.ledger_entries(PURPOSE)
    if len(ledger_before) != 48 or sum(int(x.get("n_forward", 0)) for x in ledger_before) != 1902:
        raise RuntimeError("Retry-1 ledger differs from the verified stopped run")
    if any(x.get("status") != "ok" for x in ledger_before):
        raise RuntimeError("Retry-1 encoder ledger contains a non-ok entry")
    ledger_inputs = [str(x.get("inputs_sha256")) for x in ledger_before]
    if len(set(ledger_inputs)) != len(ledger_inputs):
        raise RuntimeError("Retry-1 has duplicate input hashes despite cache-miss logging")
    ledger_hashes = set(ledger_inputs)

    grid_files_before = sorted(GRID_OUT.glob("*.npz"))
    score_files_before = sorted(SCORE_OUT.glob("*.npz"))
    if len(grid_files_before) != 48 or len(score_files_before) != 47:
        raise RuntimeError("Partial MCM grid/score inventory differs from the stopped run")

    # Preflight every metadata row and validate all prior output before another
    # forward. This uses only the allowlisted numeric values and image rendering.
    rows: list[dict] = []
    pending: list[dict] = []
    expected_grid_names = set()
    expected_score_names = set()
    token_hash_to_windows: dict[str, int] = {}
    token_hash_to_full: dict[str, set[str]] = {}
    n_short = n_nonfinite = n_degenerate = 0
    n_no_valid_reference = 0
    preexisting_grid_count = preexisting_score_count = 0

    for record_index, meta in enumerate(metadata.itertuples(index=False), 1):
        series_id, domain, group = str(meta.series_id), str(meta.domain), str(meta.group_id)
        T = int(meta.point_count)
        stem = prep.safe_stem(series_id)
        grid_path = GRID_OUT / f"{stem}.npz"
        score_path = SCORE_OUT / f"{stem}.npz"
        if T < W:
            n_short += 1
            if grid_path.exists() or score_path.exists():
                raise RuntimeError(f"{series_id}: short candidate unexpectedly has outputs")
            rows.append({
                "series_id": series_id, "domain": domain, "group_id": group,
                "point_count": T, "status": "ineligible_short", "n_windows": 0,
                "n_candidate_windows": 0, "n_valid_query_windows": 0,
                "n_no_reference_query_windows": 0, "new_encoder_forwards": 0,
                "label_fields_read": False,
            })
            continue

        value_path = prep.safe_mcm_values_path(str(meta.values_path))
        values = prep.read_mcm_values(value_path, T)
        values_sha = sha256_file(value_path)
        nonfinite_count = int((~np.isfinite(values)).sum())
        candidate_windows = len(prep.lab.starts_of(T, W, STRIDE))
        if nonfinite_count:
            n_nonfinite += 1
            if grid_path.exists() or score_path.exists():
                raise RuntimeError(f"{series_id}: nonfinite numeric row unexpectedly has outputs")
            rows.append({
                "series_id": series_id, "domain": domain, "group_id": group,
                "point_count": T, "status": "ineligible_nonfinite", "n_windows": 0,
                "n_candidate_windows": candidate_windows, "n_valid_query_windows": 0,
                "n_no_reference_query_windows": 0, "n_nonfinite_values": nonfinite_count,
                "new_encoder_forwards": 0, "values_sha256": values_sha,
                "label_fields_read": False,
            })
            continue
        if float(np.ptp(values)) == 0.0:
            n_degenerate += 1
            if grid_path.exists() or score_path.exists():
                raise RuntimeError(f"{series_id}: degenerate numeric row unexpectedly has outputs")
            rows.append({
                "series_id": series_id, "domain": domain, "group_id": group,
                "point_count": T, "status": "ineligible_degenerate", "n_windows": 0,
                "n_candidate_windows": candidate_windows, "n_valid_query_windows": 0,
                "n_no_reference_query_windows": 0, "n_nonfinite_values": 0,
                "new_encoder_forwards": 0, "values_sha256": values_sha,
                "label_fields_read": False,
            })
            continue

        normalized = prep.lab.own(values)
        images, starts = prep.lab.render(normalized, W=W, S=STRIDE, px=240)
        image_hash = prep.lab._sha(images)
        cache_key = image_hash[:16]
        token_path = TOKEN_CACHE / f"tok_{image_hash[:24]}_12.npz"
        n = len(starts)
        refs = np.arange(n) if n <= R else np.unique(np.linspace(0, n - 1, R).round().astype(int))
        allowed = np.abs(starts[:, None] - starts[refs][None, :]) >= W
        c = allowed.sum(axis=1).astype(np.int32)
        valid_indices = np.flatnonzero(c > 0)
        invalid_indices = np.flatnonzero(c <= 0)
        candidate_status = "no_valid_reference" if not len(valid_indices) else "prepared"
        if candidate_status == "no_valid_reference":
            n_no_valid_reference += 1

        token_hash_to_windows[cache_key] = n
        token_hash_to_full.setdefault(cache_key, set()).add(image_hash)
        if grid_path.exists():
            expected_grid_names.add(grid_path.name)
            expected_score_names.add(score_path.name) if candidate_status == "prepared" else None
            existing = verify_existing_artifact(
                series_id, candidate_status, grid_path, score_path, starts, refs,
                valid_indices, invalid_indices, c, T,
            )
            preexisting_grid_count += 1
            preexisting_score_count += int(candidate_status == "prepared")
            if not token_path.is_file() or cache_key not in ledger_hashes:
                raise RuntimeError(f"{series_id}: prior artifact has no matching MCM-forward token cache")
            owner = cache_key not in {
                str(row.get("_owner_cache_key")) for row in rows if row.get("_owner_cache_key")
            }
            row = {
                "series_id": series_id, "domain": domain, "group_id": group,
                "point_count": T, "status": candidate_status, "n_windows": n,
                "n_candidate_windows": n, "n_references": int(len(refs)),
                "n_valid_query_windows": int(len(valid_indices)),
                "n_no_reference_query_windows": int(len(invalid_indices)),
                "n_nonfinite_values": 0, "new_encoder_forwards": int(n if owner else 0),
                "values_sha256": values_sha, "token_cache_sha256": sha256_file(token_path),
                "label_fields_read": False, **existing,
                "_owner_cache_key": cache_key if owner else "",
            }
            rows.append(row)
            continue

        if score_path.exists():
            raise RuntimeError(f"{series_id}: score exists without its grid")
        if token_path.exists():
            if cache_key not in ledger_hashes:
                raise RuntimeError(f"{series_id}: token cache has no MCM-forward ledger provenance")
        elif cache_key in ledger_hashes:
            raise RuntimeError(f"{series_id}: ledger records a forward but its token cache is missing")
        pending.append({
            "record_index": record_index, "series_id": series_id, "domain": domain,
            "group_id": group, "T": T, "values": values, "values_sha": values_sha,
            "images": images, "starts": starts, "refs": refs, "allowed": allowed,
            "c": c, "valid_indices": valid_indices, "invalid_indices": invalid_indices,
            "status": candidate_status, "token_path": token_path, "cache_key": cache_key,
            "grid_path": grid_path, "score_path": score_path,
        })

    if len(rows) + len(pending) != 60:
        raise RuntimeError("MCM resume preflight did not account for all 60 rows")
    if any(len(hashes) > 1 for hashes in token_hash_to_full.values()):
        raise RuntimeError("MCM token-cache prefix collision detected")
    actual_grid_names = {p.name for p in GRID_OUT.glob("*.npz")}
    actual_score_names = {p.name for p in SCORE_OUT.glob("*.npz")}
    if actual_grid_names != expected_grid_names or actual_score_names != expected_score_names:
        raise RuntimeError("Existing MCM grid/score inventory has unexpected files")
    if preexisting_grid_count != 48 or preexisting_score_count != 47:
        raise RuntimeError("MCM preflight did not validate every retained partial-run artifact")
    for cache_key, windows in token_hash_to_windows.items():
        if cache_key in ledger_hashes and any(
            int(entry.get("n_forward", -1)) != windows
            for entry in ledger_before if str(entry.get("inputs_sha256")) == cache_key
        ):
            raise RuntimeError("MCM ledger forward count differs from its cached image tensor")
    for key in ledger_hashes:
        if key not in token_hash_to_windows:
            raise RuntimeError("MCM retry ledger contains an input outside the C2 candidate set")

    # Record both failed attempts before continuing; do not overwrite either
    # start marker or any already-created artifact.
    write_json(FAILED_RETRY1, {
        "status": "STOPPED_SAME_RUN_TOKEN_CACHE_REUSE_GUARD",
        "series_id": "MCM::middle-tier-api-dependency-latency::outbound-22.csv",
        "duplicate_of_series_id": "MCM::middle-tier-api-dependency-latency::outbound-10.csv",
        "retry1_code_sha256": retry1["code_sha256"],
        "mcm_encoder_ledger_entries": len(ledger_before),
        "mcm_encoder_forwards": int(sum(int(x.get("n_forward", 0)) for x in ledger_before)),
        "mcm_encoder_gpu_seconds": float(sum(float(x.get("gpu_seconds", 0.0)) for x in ledger_before)),
        "mcm_grid_files_retained": preexisting_grid_count,
        "mcm_score_files_retained": preexisting_score_count,
        "labels_read": False,
        "recovery": "Reuse the byte-identical image-token cache; do not repeat its encoder forward.",
    })
    write_json(RESUME_MARKER, {
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "decision_sha256": sha256_file(prep.DECISION_PATH),
        "retry1_failure_record_sha256": sha256_file(FAILED_RETRY1),
        "retry1_marker_sha256": sha256_file(RETRY1_MARKER),
        "scope": "finish the same 60-row MCM C2 label-free preparation",
        "retained_grid_files": preexisting_grid_count,
        "retained_score_files": preexisting_score_count,
        "pending_numeric_rows": len(pending),
        "labels_read": False,
        "code_sha256": sha256_file(Path(__file__)),
    })

    attributed_hashes: set[str] = set()
    # Prior grids identify prior cache owners in sorted series order.
    for row in rows:
        key = str(row.get("_owner_cache_key", ""))
        if key:
            attributed_hashes.add(key)
    forwards_added = 0
    torch.cuda.synchronize()
    elapsed_started = time.perf_counter()
    pending_rows_by_id = {item["series_id"]: item for item in pending}
    for meta in metadata.itertuples(index=False):
        series_id = str(meta.series_id)
        item = pending_rows_by_id.get(series_id)
        if item is None:
            continue
        token_path = item["token_path"]
        cache_key = item["cache_key"]
        cache_hit = token_path.exists()
        if cache_hit and cache_key not in ledger_hashes:
            raise RuntimeError(f"{series_id}: refusing unowned pre-existing token cache")
        if not cache_hit and cache_key in ledger_hashes:
            raise RuntimeError(f"{series_id}: refusing duplicate forward with a missing owned cache")
        if not cache_hit:
            owner = True
        else:
            owner = cache_key not in attributed_hashes

        tokens = prep.lab.tokens(
            item["images"], layers=(12,), tag=PURPOSE
        )[12].astype(np.float32)
        if tokens.shape != (len(item["starts"]), 225, 896) or not np.isfinite(tokens).all():
            raise RuntimeError(f"{series_id}: invalid cached/encoded layer-12 token tensor")
        if not token_path.is_file():
            raise RuntimeError(f"{series_id}: token cache was not materialized")
        if owner:
            attributed_hashes.add(cache_key)
        if not cache_hit:
            forwards_added += len(item["images"])
            ledger_hashes.add(cache_key)

        starts = item["starts"]
        refs = item["refs"]
        allowed = item["allowed"]
        c = item["c"]
        valid_indices = item["valid_indices"]
        invalid_indices = item["invalid_indices"]
        T = item["T"]
        common = {
            "series_id": series_id,
            "domain": item["domain"],
            "group_id": item["group_id"],
            "point_count": T,
            "n_windows": len(starts),
            "n_candidate_windows": len(starts),
            "n_references": len(refs),
            "n_valid_query_windows": len(valid_indices),
            "n_no_reference_query_windows": len(invalid_indices),
            "n_nonfinite_values": 0,
            "new_encoder_forwards": int(len(starts) if owner else 0),
            "values_sha256": item["values_sha"],
            "token_cache_sha256": sha256_file(token_path),
            "label_fields_read": False,
        }
        if not len(valid_indices):
            np.savez_compressed(
                item["grid_path"],
                starts=starts.astype(np.int32),
                reference_indices=refs.astype(np.int32),
                valid_query_indices=np.asarray([], dtype=np.int32),
                invalid_query_indices=invalid_indices.astype(np.int32),
                c=c.astype(np.int32),
            )
            row = {
                **common,
                "status": "no_valid_reference",
                "grid_path": str(item["grid_path"]),
                "grid_sha256": sha256_file(item["grid_path"]),
                "zero_shot_score_path": "",
                "zero_shot_score_sha256": "",
                "n_uncovered_points_after_valid_stitch": T,
                "_owner_cache_key": cache_key if owner else "",
            }
        else:
            valid_starts = starts[valid_indices]
            grids: dict[str, np.ndarray] = {
                "starts": starts.astype(np.int32),
                "reference_indices": refs.astype(np.int32),
                "valid_query_indices": valid_indices.astype(np.int32),
                "invalid_query_indices": invalid_indices.astype(np.int32),
                "valid_starts": valid_starts.astype(np.int32),
                "c": c.astype(np.int32),
            }
            scores = {}
            uncovered = {}
            pcw_tokens = prep.pw(tokens, 0.1)
            for space, features in (("RAW", tokens), ("PCW", pcw_tokens)):
                stats = prep.dist_stats(features[valid_indices], features[refs], allowed[valid_indices])
                for stat in ("k3", "x30"):
                    arm = f"{space}_{stat}"
                    grid = np.asarray(stats[stat], dtype=np.float32)
                    if grid.shape != (len(valid_indices), 225) or not np.isfinite(grid).all():
                        raise RuntimeError(f"{series_id}/{arm}: invalid resumed grid")
                    stored = grid.astype(np.float16)
                    grids[arm] = stored
                    score, n_uncovered, fill = prep.readout_valid(stored, valid_starts, T)
                    scores[arm] = score
                    uncovered[arm] = {
                        "n_uncovered_points": n_uncovered,
                        "median_fill_value": fill,
                    }
            np.savez_compressed(item["grid_path"], **grids)
            np.savez_compressed(item["score_path"], **scores)
            row = {
                **common,
                "status": "prepared",
                "grid_path": str(item["grid_path"]),
                "grid_sha256": sha256_file(item["grid_path"]),
                "zero_shot_score_path": str(item["score_path"]),
                "zero_shot_score_sha256": sha256_file(item["score_path"]),
                "n_uncovered_points_after_valid_stitch": next(iter(uncovered.values()))["n_uncovered_points"],
                "uncovered_point_median_fill_by_arm": uncovered,
                "grid_contains_valid_queries_only": True,
                "_owner_cache_key": cache_key if owner else "",
            }
        rows.append(row)
        print(f"MCM resume label-free {item['record_index']}/60 {series_id}", flush=True)

    # Attribute each existing ledger cache miss to the first corresponding
    # sorted series; duplicate candidate series have zero new forwards.
    rows.sort(key=lambda row: str(row["series_id"]))
    for row in rows:
        row.pop("_owner_cache_key", None)
    if len(rows) != 60:
        raise RuntimeError(f"MCM resume manifest row count is {len(rows)}, not 60")

    ledger_after = prep.ledger_entries(PURPOSE)
    if any(item.get("status") != "ok" for item in ledger_after):
        raise RuntimeError("MCM encoder ledger contains a non-ok entry")
    total_forwards = int(sum(int(item.get("n_forward", 0)) for item in ledger_after))
    gpu_seconds = float(sum(float(item.get("gpu_seconds", 0.0)) for item in ledger_after))
    if total_forwards != 1902 + forwards_added:
        raise RuntimeError("MCM resume forward total differs from prior ledger plus new forwards")
    if len(ledger_after) != len(ledger_before) + len(set(ledger_hashes) - set(ledger_inputs)):
        raise RuntimeError("MCM resume ledger entry count differs from unique cache additions")

    manifest = pd.DataFrame(rows)
    manifest.to_csv(MANIFEST_PATH, index=False)
    status_counts = {str(k): int(v) for k, v in manifest.status.value_counts().sort_index().items()}
    expected_status = {
        "ineligible_degenerate": n_degenerate,
        "ineligible_nonfinite": n_nonfinite,
        "ineligible_short": n_short,
        "no_valid_reference": n_no_valid_reference,
        "prepared": int(status_counts.get("prepared", 0)),
    }
    if len(manifest) != 60 or manifest.series_id.nunique() != 60:
        raise RuntimeError("Resumed MCM manifest is incomplete")
    if expected_status != {
        "ineligible_degenerate": 0,
        "ineligible_nonfinite": 3,
        "ineligible_short": 1,
        "no_valid_reference": 1,
        "prepared": 55,
    }:
        raise RuntimeError(f"MCM candidate feasibility statuses changed: {expected_status}")
    elapsed = time.perf_counter() - elapsed_started
    result = {
        "status": "PASS_LABEL_FREE_ONLY",
        "n_candidates": 60,
        "n_domains": int(manifest.domain.nunique()),
        "n_groups": int(manifest.group_id.nunique()),
        "status_counts": status_counts,
        "ineligible_short": n_short,
        "ineligible_nonfinite": n_nonfinite,
        "ineligible_degenerate": n_degenerate,
        "no_valid_reference": n_no_valid_reference,
        "prepared_for_zero_shot": int(status_counts.get("prepared", 0)),
        "new_encoder_forwards": total_forwards,
        "gpu_seconds": gpu_seconds,
        "elapsed_stage_seconds": float(elapsed),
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
        "manifest_path": str(MANIFEST_PATH),
        "manifest_sha256": sha256_file(MANIFEST_PATH),
        "metadata_copy_sha256": sha256_file(prep.INPUTS / "mcm_label_free_metadata.csv"),
        "decision_sha256": sha256_file(prep.DECISION_PATH),
        "retry_attempt": True,
        "retry1_cache_reuse_recovery": True,
        "previous_failed_attempt_sha256": sha256_file(FAILED1),
        "retry1_failed_attempt_sha256": sha256_file(FAILED_RETRY1),
        "code_sha256": sha256_file(Path(__file__)),
        "mcm_prepare_code_sha256": sha256_file(Path(prep.__file__)),
    }
    write_json(SUMMARY_PATH, result)
    print(json.dumps({
        "status": result["status"],
        "n_candidates": result["n_candidates"],
        "status_counts": result["status_counts"],
        "new_encoder_forwards": result["new_encoder_forwards"],
        "gpu_seconds": result["gpu_seconds"],
        "retry1_cache_reuse_recovery": True,
        "labels_read": False,
        "manifest_sha256": result["manifest_sha256"],
    }, indent=2), flush=True)
    return result


if __name__ == "__main__":
    run()
