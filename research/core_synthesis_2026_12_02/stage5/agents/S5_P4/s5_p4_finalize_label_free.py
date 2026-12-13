#!/usr/bin/env python3
"""Verify and consolidate S5-P4 label-free artifacts; never opens labels."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HOME = Path.home()
ROOT = HOME / "core2612/S5_P4"
RESULTS = ROOT / "results"
EXTERNAL = ROOT / "external"
LEDGER = HOME / "core2612/S4_LEDGER/stage4_ledger.jsonl"
TOKEN_CACHE = EXTERNAL / "token_cache"
COHORT_SHA256 = "28f7dc593a425fdf1299466d9c3fb48835273277953af1397b308b85034f3ff6"
PREREG_COMMIT = "615bb74bf4373dd6cbff47a6bee557ca5e0e14fd"
PREREG_SHA256 = "fa6be796ca056cbe844a45d7148430a8bd622e7214c4d076106bc803e9fa40e8"
PURPOSES = {
    "INCART-S": "S5_P4_INCART_S_LABEL_FREE",
    "INCART-P/E_or_S4noPos": "S5_P4_INCART_REMAINDER_LABEL_FREE",
    "MCM": "S5_P4_MCM_LABEL_FREE",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def verify_hash(path: str | Path, expected: str) -> Path:
    p = Path(path)
    if not p.is_file():
        raise RuntimeError(f"Missing label-free artifact: {p}")
    actual = sha256_file(p)
    if actual != expected:
        raise RuntimeError(f"SHA-256 mismatch for {p}: {actual} != {expected}")
    return p


def load_ledger() -> dict[str, list[dict]]:
    matched = {purpose: [] for purpose in PURPOSES.values()}
    with LEDGER.open() as f:
        for line in f:
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if item.get("purpose") in matched:
                matched[item["purpose"]].append(item)
    return matched


def verify_incart_manifest(frame: pd.DataFrame, expected_count: int) -> dict:
    if len(frame) != expected_count or frame.record_id.astype(str).nunique() != expected_count:
        raise RuntimeError(f"INCART manifest should contain {expected_count} unique records")
    if not frame.label_fields_read.eq(False).all():
        raise RuntimeError("INCART manifest does not attest to label-free processing")
    if set(frame.cohort.astype(str)) - {"INCART-S", "INCART-P", "INCART-E_or_S4noPos"}:
        raise RuntimeError("Unexpected INCART metadata cohort tag")

    total_windows = 0
    records_without_reference = 0
    no_reference_queries = 0
    for row in frame.itertuples(index=False):
        grid_path = verify_hash(row.grid_path, row.grid_sha256)
        score_path = verify_hash(row.zero_shot_score_path, row.zero_shot_score_sha256)
        with np.load(grid_path, allow_pickle=False) as grid:
            if not {"starts", "c", "RAW_k3", "RAW_x30", "PCW_k3", "PCW_x30"}.issubset(grid.files):
                raise RuntimeError(f"Incomplete INCART grid artifact: {grid_path}")
            c = np.asarray(grid["c"])
            starts = np.asarray(grid["starts"])
            if len(c) != len(starts) or len(starts) != int(row.n_windows):
                raise RuntimeError(f"INCART grid window count mismatch: {grid_path}")
            total_windows += len(starts)
            no_reference_queries += int((c <= 0).sum())
            records_without_reference += int(not np.any(c > 0))
        with np.load(score_path, allow_pickle=False) as scores:
            if set(scores.files) != {"RAW_k3", "RAW_x30", "PCW_k3", "PCW_x30"}:
                raise RuntimeError(f"Incomplete INCART zero-shot score artifact: {score_path}")
            for arm in scores.files:
                values = np.asarray(scores[arm])
                if values.shape != (int(row.T),) or not np.isfinite(values).all():
                    raise RuntimeError(f"Invalid INCART point score: {score_path}/{arm}")
    return {
        "n_records": int(len(frame)),
        "n_patients": int(frame.patient_id.astype(str).nunique()),
        "cohort_counts": {str(k): int(v) for k, v in frame.cohort.value_counts().sort_index().items()},
        "n_windows": total_windows,
        "no_reference_query_windows": no_reference_queries,
        "no_valid_reference_records": records_without_reference,
        "ineligible_short_records": int((frame["T"].astype(int) < 240).sum()),
        "label_definability_exclusions": None,
        "label_definability_status": "not assessed; external labels remain sealed",
    }


def verify_mcm() -> tuple[pd.DataFrame, dict]:
    summary_path = RESULTS / "mcm_label_free_prepare.json"
    summary = read_json(summary_path)
    manifest_path = verify_hash(summary["manifest_path"], summary["manifest_sha256"])
    frame = pd.read_csv(manifest_path)
    metadata_path = verify_hash(
        EXTERNAL / "MCM/inputs/mcm_label_free_metadata.csv",
        summary["metadata_copy_sha256"],
    )
    metadata = pd.read_csv(metadata_path)
    if summary.get("status") != "PASS_LABEL_FREE_ONLY":
        raise RuntimeError("MCM label-free preparation did not pass")
    if len(frame) != 60 or frame.series_id.astype(str).nunique() != 60:
        raise RuntimeError("MCM manifest must contain exactly 60 candidates")
    if len(metadata) != 60 or metadata.series_id.astype(str).nunique() != 60:
        raise RuntimeError("MCM metadata-only input copy must contain 60 candidates")
    identity = ["series_id", "domain", "group_id", "point_count"]
    compare = frame[identity].merge(metadata[identity], on="series_id", suffixes=("_output", "_input"), validate="one_to_one")
    for column in identity[1:]:
        if not compare[f"{column}_output"].astype(str).eq(compare[f"{column}_input"].astype(str)).all():
            raise RuntimeError(f"MCM output metadata differs from frozen input column: {column}")
    if frame.domain.astype(str).nunique() != 9 or frame.group_id.astype(str).nunique() != 9:
        raise RuntimeError("MCM manifest must contain 9 domains/groups")
    if not frame.label_fields_read.eq(False).all():
        raise RuntimeError("MCM manifest does not attest to label-free processing")
    if summary.get("labels_read") is not False or summary.get("label_npz_or_label_path_accessed") is not False:
        raise RuntimeError("MCM summary does not attest to label-free processing")
    recovery = None
    if summary.get("retry_attempt"):
        failed_attempt_path = RESULTS / "mcm_label_free_prepare_attempt1_failed.json"
        failed_attempt = read_json(failed_attempt_path)
        if (
            failed_attempt.get("status") != "STOPPED_PRE_FORWARD_PARSER_ERROR"
            or failed_attempt.get("matching_encoder_ledger_entries") != 0
            or failed_attempt.get("mcm_grid_npz_files") != 0
            or failed_attempt.get("mcm_zero_shot_score_npz_files") != 0
            or failed_attempt.get("labels_read") is not False
        ):
            raise RuntimeError("MCM first-attempt recovery record is inconsistent")
        recovery = {
            "retry_attempt": True,
            "first_attempt_status": failed_attempt["status"],
            "first_attempt_record_sha256": sha256_file(failed_attempt_path),
            "first_attempt_encoder_forwards": 0,
            "first_attempt_encoder_gpu_seconds": 0.0,
        }
        if summary.get("retry1_cache_reuse_recovery"):
            retry1_failure_path = RESULTS / "mcm_label_free_prepare_retry1_failed.json"
            retry1_failure = read_json(retry1_failure_path)
            if (
                retry1_failure.get("status") != "STOPPED_SAME_RUN_TOKEN_CACHE_REUSE_GUARD"
                or retry1_failure.get("labels_read") is not False
                or retry1_failure.get("mcm_encoder_ledger_entries") != 48
                or retry1_failure.get("mcm_grid_files_retained") != 48
                or retry1_failure.get("mcm_score_files_retained") != 47
            ):
                raise RuntimeError("MCM retry-1 cache-reuse failure record is inconsistent")
            recovery["retry1_cache_reuse_stop"] = {
                "status": retry1_failure["status"],
                "record_sha256": sha256_file(retry1_failure_path),
                "series_id": retry1_failure["series_id"],
                "duplicate_of_series_id": retry1_failure["duplicate_of_series_id"],
                "forwards_before_stop": int(retry1_failure["mcm_encoder_forwards"]),
                "gpu_seconds_before_stop": float(retry1_failure["mcm_encoder_gpu_seconds"]),
            }

    short = nonfinite = nonfinite_value_cells = degenerate = no_reference = prepared = no_reference_queries = 0
    for row in frame.itertuples(index=False):
        status = str(row.status)
        if status == "ineligible_short":
            short += 1
            if int(row.point_count) >= 240:
                raise RuntimeError("MCM ineligible_short row has at least 240 points")
            continue
        if status in {"ineligible_nonfinite", "ineligible_degenerate"}:
            if int(row.point_count) < 240 or int(row.new_encoder_forwards) != 0:
                raise RuntimeError(f"Invalid MCM numeric-exclusion row: {row.series_id}")
            if pd.notna(row.grid_path) or pd.notna(row.zero_shot_score_path):
                raise RuntimeError(f"Ineligible MCM series unexpectedly has a grid or score: {row.series_id}")
            if status == "ineligible_nonfinite":
                nonfinite += 1
                if int(row.n_nonfinite_values) < 1:
                    raise RuntimeError(f"MCM nonfinite status has no invalid values: {row.series_id}")
                nonfinite_value_cells += int(row.n_nonfinite_values)
            else:
                degenerate += 1
                if int(row.n_nonfinite_values) != 0:
                    raise RuntimeError(f"MCM degenerate status has nonfinite values: {row.series_id}")
            continue
        if status not in {"prepared", "no_valid_reference"}:
            raise RuntimeError(f"Unexpected MCM preparation status: {status}")
        grid_path = verify_hash(row.grid_path, row.grid_sha256)
        with np.load(grid_path, allow_pickle=False) as grid:
            c = np.asarray(grid["c"])
            no_reference_queries += int((c <= 0).sum())
            valid_query_indices = np.asarray(grid["valid_query_indices"])
        if status == "no_valid_reference":
            no_reference += 1
            if len(valid_query_indices) != 0 or np.any(c > 0):
                raise RuntimeError("MCM no_valid_reference status conflicts with stored query references")
            if pd.notna(row.zero_shot_score_path) and str(row.zero_shot_score_path):
                raise RuntimeError("MCM no_valid_reference row unexpectedly has point scores")
            continue

        prepared += 1
        if len(valid_query_indices) == 0:
            raise RuntimeError("Prepared MCM row has no valid query windows")
        with np.load(grid_path, allow_pickle=False) as grid:
            for arm in ("RAW_k3", "RAW_x30", "PCW_k3", "PCW_x30"):
                values = np.asarray(grid[arm])
                if values.shape != (len(valid_query_indices), 225) or not np.isfinite(values).all():
                    raise RuntimeError(f"Invalid MCM valid-query grid: {grid_path}/{arm}")
        score_path = verify_hash(row.zero_shot_score_path, row.zero_shot_score_sha256)
        with np.load(score_path, allow_pickle=False) as scores:
            if set(scores.files) != {"RAW_k3", "RAW_x30", "PCW_k3", "PCW_x30"}:
                raise RuntimeError(f"Incomplete MCM zero-shot score artifact: {score_path}")
            for arm in scores.files:
                values = np.asarray(scores[arm])
                if values.shape != (int(row.point_count),) or not np.isfinite(values).all():
                    raise RuntimeError(f"Invalid MCM point score: {score_path}/{arm}")

    if (
        short != int(summary["ineligible_short"])
        or nonfinite != int(summary["ineligible_nonfinite"])
        or degenerate != int(summary["ineligible_degenerate"])
        or no_reference != int(summary["no_valid_reference"])
    ):
        raise RuntimeError("MCM status counts differ from summary")
    if prepared != int(summary["prepared_for_zero_shot"]):
        raise RuntimeError("MCM prepared count differs from summary")
    return frame, {
        "n_candidates": int(len(frame)),
        "n_domains": int(frame.domain.astype(str).nunique()),
        "n_groups": int(frame.group_id.astype(str).nunique()),
        "status_counts": {str(k): int(v) for k, v in frame.status.value_counts().sort_index().items()},
        "ineligible_short": short,
        "ineligible_nonfinite": nonfinite,
        "nonfinite_value_cells": nonfinite_value_cells,
        "ineligible_degenerate": degenerate,
        "no_valid_reference": no_reference,
        "prepared_for_zero_shot": prepared,
        "no_reference_query_windows": no_reference_queries,
        "pre_forward_parser_recovery": recovery,
        "label_definability_exclusions": None,
        "label_definability_status": "not assessed; external labels remain sealed",
    }


def verify_token_cache_and_incart_costs(incart: pd.DataFrame, mcm: pd.DataFrame, ledger: dict) -> tuple[dict, dict]:
    encoded_mcm = mcm[mcm.status.astype(str).isin({"prepared", "no_valid_reference"})]
    expected_hashes = set(incart.token_cache_sha256.astype(str)) | set(encoded_mcm.token_cache_sha256.astype(str))
    if "nan" in expected_hashes or "" in expected_hashes:
        raise RuntimeError("An encoded external row lacks its token-cache SHA-256")

    cache_by_sha = {}
    for path in TOKEN_CACHE.glob("tok_*_12.npz"):
        digest = sha256_file(path)
        if digest in expected_hashes:
            if digest in cache_by_sha:
                raise RuntimeError(f"Duplicate token-cache content files for SHA-256 {digest}")
            cache_by_sha[digest] = path
    if set(cache_by_sha) != expected_hashes:
        missing = sorted(expected_hashes - set(cache_by_sha))
        raise RuntimeError(f"Missing token-cache artifacts for prepared rows: {missing[:5]}")

    entries_by_purpose = {}
    for cohort_name, purpose in PURPOSES.items():
        entries_by_purpose[cohort_name] = {
            str(item.get("inputs_sha256")): item
            for item in ledger[purpose]
        }

    incart_costs = {}
    seen_incart_keys = set()
    used_incart_keys_by_purpose = {
        purpose_name: set()
        for purpose_name in ("INCART-S", "INCART-P/E_or_S4noPos")
    }
    for cohort, frame in incart.groupby("cohort", sort=True):
        purpose_name = "INCART-S" if str(cohort) == "INCART-S" else "INCART-P/E_or_S4noPos"
        purpose_entries = entries_by_purpose[purpose_name]
        n_forward = 0
        gpu_seconds = 0.0
        for row in frame.itertuples(index=False):
            cache_path = cache_by_sha[str(row.token_cache_sha256)]
            image_hash = cache_path.name.removeprefix("tok_").split("_", 1)[0]
            input_key = image_hash[:16]
            if input_key in seen_incart_keys:
                raise RuntimeError("INCART token cache was reused across records; per-record ledger mapping is ambiguous")
            seen_incart_keys.add(input_key)
            entry = purpose_entries.get(input_key)
            if entry is None or entry.get("status") != "ok":
                raise RuntimeError(f"{row.record_id}: token cache has no successful encoder-ledger row")
            if int(entry.get("n_forward", 0)) != int(row.n_windows):
                raise RuntimeError(f"{row.record_id}: ledger forward count differs from manifest windows")
            used_incart_keys_by_purpose[purpose_name].add(input_key)
            n_forward += int(entry["n_forward"])
            gpu_seconds += float(entry["gpu_seconds"])
        incart_costs[str(cohort)] = {
            "n_records": int(len(frame)),
            "n_patients": int(frame.patient_id.astype(str).nunique()),
            "encoder_forwards": n_forward,
            "gpu_seconds": gpu_seconds,
        }

    for purpose_name, used_keys in used_incart_keys_by_purpose.items():
        if used_keys != set(entries_by_purpose[purpose_name]):
            raise RuntimeError(f"{purpose_name}: not every encoder-ledger entry maps to an INCART record")

    mcm_entries = entries_by_purpose["MCM"]
    seen_mcm_keys = set()
    for row in encoded_mcm.itertuples(index=False):
        cache_path = cache_by_sha[str(row.token_cache_sha256)]
        image_hash = cache_path.name.removeprefix("tok_").split("_", 1)[0]
        input_key = image_hash[:16]
        entry = mcm_entries.get(input_key)
        if entry is None or entry.get("status") != "ok":
            raise RuntimeError(f"{row.series_id}: token cache has no successful MCM encoder-ledger row")
        if int(entry.get("n_forward", 0)) != int(row.n_windows):
            raise RuntimeError(f"{row.series_id}: MCM ledger count differs from candidate windows")
        seen_mcm_keys.add(input_key)
    if seen_mcm_keys != set(mcm_entries):
        raise RuntimeError("MCM token-cache rows do not cover all successful encoder-ledger entries")

    return incart_costs, {
        "verified_unique_token_cache_files": int(len(cache_by_sha)),
        "incart_token_cache_files": int(len(set(incart.token_cache_sha256.astype(str)))),
        "mcm_token_cache_files": int(len(set(encoded_mcm.token_cache_sha256.astype(str)))),
    }


def main() -> dict:
    output = RESULTS / "label_free_preparation_final.json"
    incart_s_summary = read_json(RESULTS / "incart_s_label_free_prepare.json")
    incart_rest_summary = read_json(RESULTS / "incart_remaining_prepare.json")
    if output.exists():
        raise RuntimeError("Final label-free verification already exists; refusing to overwrite")
    if incart_s_summary.get("status") != "PASS_LABEL_FREE_ONLY" or incart_s_summary.get("n_records") != 34:
        raise RuntimeError("INCART-S preparation summary is incomplete")
    if incart_rest_summary.get("status") != "PASS_LABEL_FREE_ONLY" or incart_rest_summary.get("n_records") != 41:
        raise RuntimeError("Remaining INCART preparation summary is incomplete")
    if incart_s_summary.get("external_labels_read") is not False or incart_rest_summary.get("labels_read") is not False:
        raise RuntimeError("INCART summaries do not attest to label-free preparation")
    if incart_s_summary.get("cohort_source_sha256") != COHORT_SHA256 or incart_rest_summary.get("cohort_sha256") != COHORT_SHA256:
        raise RuntimeError("INCART frozen cohort hash differs from preregistration")

    cohort_path = verify_hash(
        ROOT / "inputs/incart_s5_cohorts_v1.csv",
        COHORT_SHA256,
    )
    frozen_cohort = pd.read_csv(cohort_path, usecols=["record_id", "patient_id", "cohort"])
    frozen_cohort["record_id"] = frozen_cohort.record_id.astype(str)
    frozen_cohort["patient_id"] = frozen_cohort.patient_id.astype(str)
    if len(frozen_cohort) != 75 or frozen_cohort.record_id.nunique() != 75:
        raise RuntimeError("Frozen INCART metadata cohort does not cover 75 unique records")
    s_path = verify_hash(incart_s_summary["manifest_path"], incart_s_summary["manifest_sha256"])
    rest_path = verify_hash(incart_rest_summary["manifest_path"], incart_rest_summary["manifest_sha256"])
    incart_s = pd.read_csv(s_path)
    incart_rest = pd.read_csv(rest_path)
    incart = pd.concat([incart_s, incart_rest], ignore_index=True)
    incart["record_id"] = incart.record_id.astype(str)
    incart["patient_id"] = incart.patient_id.astype(str)
    expected = frozen_cohort[["record_id", "patient_id", "cohort"]].sort_values("record_id").reset_index(drop=True)
    actual = incart[["record_id", "patient_id", "cohort"]].sort_values("record_id").reset_index(drop=True)
    if not actual.equals(expected):
        raise RuntimeError("Prepared INCART records/cohorts differ from the frozen metadata allowlist")
    incart_all_path = EXTERNAL / "INCART" / "label_free_manifest.csv"
    incart_all_path.parent.mkdir(parents=True, exist_ok=True)
    if incart_all_path.exists():
        raise RuntimeError("Consolidated INCART manifest already exists; refusing overwrite")
    incart = incart.sort_values("record_id", kind="stable").reset_index(drop=True)
    incart_summary = verify_incart_manifest(incart, 75)
    expected_cohorts = {
        "INCART-E_or_S4noPos": 25,
        "INCART-P": 16,
        "INCART-S": 34,
    }
    if incart_summary["cohort_counts"] != expected_cohorts:
        raise RuntimeError(f"Frozen INCART cohort counts differ: {incart_summary['cohort_counts']}")

    mcm_frame, mcm_summary = verify_mcm()
    ledger = load_ledger()
    incart_subcohort_costs, token_cache_verification = verify_token_cache_and_incart_costs(
        incart, mcm_frame, ledger
    )
    purpose_summary = {}
    for cohort_name, purpose in PURPOSES.items():
        entries = ledger[purpose]
        if any(entry.get("status") != "ok" for entry in entries):
            raise RuntimeError(f"{cohort_name}: encoder ledger has a non-ok entry")
        purpose_summary[cohort_name] = {
            "ledger_entries": len(entries),
            "encoder_forwards": int(sum(int(e.get("n_forward", 0)) for e in entries)),
            "gpu_seconds": float(sum(float(e.get("gpu_seconds", 0.0)) for e in entries)),
        }
    expected_by_purpose = {
        "INCART-S": int(incart_s_summary["new_encoder_forwards"]),
        "INCART-P/E_or_S4noPos": int(incart_rest_summary["new_encoder_forwards"]),
        "MCM": int(read_json(RESULTS / "mcm_label_free_prepare.json")["new_encoder_forwards"]),
    }
    for name, expected in expected_by_purpose.items():
        if purpose_summary[name]["encoder_forwards"] != expected:
            raise RuntimeError(f"{name}: forward count differs from Stage 4 ledger")
    if purpose_summary["INCART-P/E_or_S4noPos"]["gpu_seconds"] != float(incart_rest_summary["gpu_seconds"]):
        raise RuntimeError("INCART remainder GPU seconds differ from ledger")
    mcm_json = read_json(RESULTS / "mcm_label_free_prepare.json")
    if purpose_summary["MCM"]["gpu_seconds"] != float(mcm_json["gpu_seconds"]):
        raise RuntimeError("MCM GPU seconds differ from ledger")

    incart.to_csv(incart_all_path, index=False)
    result = {
        "status": "PASS_LABEL_FREE_ONLY",
        "preregistration_commit": PREREG_COMMIT,
        "preregistration_sha256": PREREG_SHA256,
        "cohort_sha256": COHORT_SHA256,
        "incart": incart_summary,
        "incart_per_subcohort_encode_cost": incart_subcohort_costs,
        "mcm": mcm_summary,
        "token_cache_verification": token_cache_verification,
        "forward_and_gpu_ledger": purpose_summary,
        "total_encoder_forwards": int(sum(x["encoder_forwards"] for x in purpose_summary.values())),
        "total_encoder_gpu_seconds": float(sum(x["gpu_seconds"] for x in purpose_summary.values())),
        "zero_shot_arms": ["RAW_k3", "RAW_x30", "PCW_k3", "PCW_x30"],
        "external_labels_read": False,
        "label_definability_exclusions_assessed": False,
        "model_retrained": False,
        "external_metrics_computed": False,
        "scores_frozen": False,
        "incart_manifest_path": str(incart_all_path),
        "incart_manifest_sha256": sha256_file(incart_all_path),
        "mcm_manifest_path": str(EXTERNAL / "MCM/label_free_manifest.csv"),
        "mcm_manifest_sha256": sha256_file(EXTERNAL / "MCM/label_free_manifest.csv"),
        "incart_code_sha256": {
            "incart_s": incart_s_summary["code_sha256"],
            "incart_remaining": incart_rest_summary["code_sha256"],
        },
        "mcm_code_sha256": mcm_json["code_sha256"],
        "summary_path": str(output),
    }
    output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    summary_sha256 = sha256_file(output)
    output.with_suffix(".sha256").write_text(f"{summary_sha256}  {output.name}\n")
    print(json.dumps({**result, "summary_sha256": summary_sha256}, indent=2, sort_keys=True, allow_nan=False), flush=True)
    return result


if __name__ == "__main__":
    main()
