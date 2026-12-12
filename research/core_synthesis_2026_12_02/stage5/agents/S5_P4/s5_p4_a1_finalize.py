#!/usr/bin/env python3
"""Validate and write the fixed-schema A1 score-freeze receipt; never unseal."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

HOME = Path.home()
CORE_ROOT = HOME / "core2612"
ROOT = CORE_ROOT / "S5_P4"
A1_ROOT = ROOT / "A1"
A1_RESULTS = A1_ROOT / "results"
CODE = ROOT / "code"
ARTIFACTS = A1_ROOT / "artifacts"
RECEIPT = A1_ROOT / "freeze_receipt.json"
COHORT = ROOT / "inputs/incart_s5_cohorts_v1.csv"
ROSTER = CORE_ROOT / "S5_DATA/incart_s5_unseal_roster_v1.csv"
MCM_MANIFEST = ROOT / "external/MCM/label_free_manifest.csv"
SCORE_MANIFEST = A1_RESULTS / "external_frozen_score_manifest.csv"
CHOICES = A1_RESULTS / "external_r4_choices.csv"
FINAL_ROUTER = A1_ROOT / "checkpoints/R4_final_router.json"
FINAL_EGR = A1_ROOT / "checkpoints/EGRv2_all523_seed20261208.pt"
FINAL_EGR_SUMMARY = A1_RESULTS / "EGRv2_all523_training.json"
CACHE_DIAGNOSTICS = A1_RESULTS / "label_free_expert_diagnostics.json"
CACHE_DIAGNOSTIC_ROWS = A1_RESULTS / "label_free_expert_diagnostics.csv"
FIXED_SUMMARY = A1_RESULTS / "fixed_scores_summary.json"
FIXED_FAILURE_AUDIT = A1_RESULTS / "fixed_failed_attempt.json"
FIXED_FAILURE_CORRECTION = A1_RESULTS / "fixed_failed_attempt_correction.json"
CUSTODIAN = CORE_ROOT / "S5_DATA/unseal_incart_s5_after_score_freeze.py"
LAB = CORE_ROOT / "S4_MAIN/lab_remote/code/lab.py"
RENDERER_DIR = CORE_ROOT / "S4_BENCH/code/harness"
RENDERER = RENDERER_DIR / "s4_vit4ts.py"
NUISANCE = RENDERER_DIR / "s4_nuisance.py"
UPSTREAM = CORE_ROOT / "S4_BENCH/code/upstream"
METRIC = (
    CORE_ROOT
    / "S4_MAIN/lab_remote/sp/assets/remote/i96_code_v5/vendor_i94/"
    "tsbad_basic_metrics_v1_5.py"
)
SCHEMA = "S5_P4_FREEZE_RECEIPT_V1"
METHODS = ("R4", "EGR-v2", "PCW_x30", "PCW_k3", "RAW_k3", "RAW_x30", "FIXED", "FUSE")
EXPECTED_ROSTER_SHA256 = "393744bb11cecf786f18210ac3c79f20ab41feda30fafae2077648a03132223d"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def relative_core(path: Path) -> str:
    resolved = path.resolve(strict=True)
    try:
        return resolved.relative_to(CORE_ROOT.resolve(strict=True)).as_posix()
    except ValueError as exc:
        raise RuntimeError(f"Receipt artifact is outside the core2612 root: {path}") from exc


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def require_file(path: Path) -> Path:
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"Required frozen artifact is missing or empty: {path}")
    return path.resolve(strict=True)


def load_custodian():
    require_file(CUSTODIAN)
    spec = importlib.util.spec_from_file_location("s5_p4_a1_custodian", CUSTODIAN)
    if spec is None or spec.loader is None:
        raise RuntimeError("Unable to load S5_DATA receipt validator")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def expected_score_rows(custodian, manifest: pd.DataFrame) -> list[dict]:
    required = {
        "dataset", "record_id", "method", "path", "sha256", "length", "finite",
        "patient_id", "cohort", "domain",
    }
    if not required.issubset(manifest.columns):
        raise RuntimeError("Frozen score manifest schema is incomplete")
    if len(manifest) != 1040 or manifest.duplicated(["dataset", "record_id", "method"]).any():
        raise RuntimeError("Frozen score manifest must contain exactly 130×8 unique rows")
    cohort_rows = custodian.read_cohort_source(COHORT)
    patient_by_id = {row["record_id"]: row["patient_id"] for row in cohort_rows}
    cohort_by_id = {row["record_id"]: row["cohort"] for row in cohort_rows}
    mcm = custodian.read_mcm_scored_inventory(MCM_MANIFEST)
    expected_keys = {
        (dataset, record_id, method)
        for dataset, ids in (("INCART", set(patient_by_id)), ("MCM", set(mcm)))
        for record_id in ids
        for method in METHODS
    }
    rows = []
    actual_keys = set()
    for row in manifest.to_dict("records"):
        dataset, record_id, method = (
            str(row["dataset"]), str(row["record_id"]), str(row["method"])
        )
        key = (dataset, record_id, method)
        if key in actual_keys:
            raise RuntimeError("Duplicate frozen score row")
        actual_keys.add(key)
        score_path = Path(str(row["path"])).resolve(strict=True)
        score_path.relative_to(CORE_ROOT.resolve(strict=True))
        if sha256_file(score_path) != str(row["sha256"]).lower():
            raise RuntimeError(f"{dataset}/{record_id}/{method}: score checksum mismatch")
        values = np.load(score_path, mmap_mode="r", allow_pickle=False)
        if (
            values.ndim != 1
            or values.dtype.kind not in "fiu"
            or len(values) != int(row["length"])
            or not np.isfinite(values).all()
            or not isinstance(row["finite"], (bool, np.bool_))
            or not bool(row["finite"])
        ):
            raise RuntimeError(f"{dataset}/{record_id}/{method}: invalid frozen score array")
        if dataset == "INCART":
            if (
                record_id not in patient_by_id
                or str(row["patient_id"]) != patient_by_id[record_id]
                or str(row["cohort"]) != cohort_by_id[record_id]
                or int(row["length"]) != 40_000
            ):
                raise RuntimeError("Frozen INCART score metadata differs from cohort")
            receipt_row = {
                "dataset": dataset,
                "record_id": record_id,
                "method": method,
                "path": relative_core(score_path),
                "sha256": str(row["sha256"]).lower(),
                "length": int(row["length"]),
                "finite": True,
                "patient_id": patient_by_id[record_id],
                "cohort": cohort_by_id[record_id],
            }
        elif dataset == "MCM":
            inventory = mcm.get(record_id)
            if (
                inventory is None
                or str(row["domain"]) != inventory["domain"]
                or int(row["length"]) != inventory["length"]
            ):
                raise RuntimeError("Frozen MCM score metadata differs from label-free inventory")
            receipt_row = {
                "dataset": dataset,
                "record_id": record_id,
                "method": method,
                "path": relative_core(score_path),
                "sha256": str(row["sha256"]).lower(),
                "length": int(row["length"]),
                "finite": True,
                "domain": str(row["domain"]),
            }
        else:
            raise RuntimeError("Unexpected dataset in external frozen score manifest")
        rows.append(receipt_row)
    if actual_keys != expected_keys:
        raise RuntimeError("Frozen score records/methods do not equal the registered universe")
    return sorted(rows, key=lambda row: (
        row["dataset"], row["record_id"], METHODS.index(row["method"])
    ))


def artifact_entry(path: Path) -> dict:
    path = require_file(path)
    return {"path": relative_core(path), "sha256": sha256_file(path)}


def build_artifacts() -> dict:
    for path in (COHORT, ROSTER, MCM_MANIFEST, FINAL_EGR, FINAL_ROUTER, LAB, RENDERER,
                 NUISANCE, METRIC, CUSTODIAN, SCORE_MANIFEST, CHOICES,
                 FINAL_EGR_SUMMARY, CACHE_DIAGNOSTICS, CACHE_DIAGNOSTIC_ROWS,
                 FIXED_SUMMARY):
        require_file(path)
    fixed_summary = json.loads(FIXED_SUMMARY.read_text())
    if (
        fixed_summary.get("status") != "PASS_LABEL_FREE_FIXED"
        or fixed_summary.get("n_incart") != 75
        or fixed_summary.get("n_mcm") != 55
        or fixed_summary.get("n_records") != 130
        or fixed_summary.get("all_finite") is not True
        or fixed_summary.get("external_labels_read") is not False
        or fixed_summary.get("external_metrics_computed") is not False
    ):
        raise RuntimeError("Stage-4 FIXED label-free completion summary failed")
    failed_attempt_entry = fixed_summary.get("prior_failed_attempt_audit")
    if fixed_summary.get("resumed_after_interrupted_attempt"):
        require_file(FIXED_FAILURE_AUDIT)
        require_file(FIXED_FAILURE_CORRECTION)
        failed_attempt = json.loads(FIXED_FAILURE_AUDIT.read_text())
        correction = json.loads(FIXED_FAILURE_CORRECTION.read_text())
        if (
            not isinstance(failed_attempt_entry, dict)
            or failed_attempt_entry.get("sha256") != sha256_file(FIXED_FAILURE_AUDIT)
            or failed_attempt.get("status") != "FAILED_AFTER_ENCODER_BEFORE_SCORE"
            or failed_attempt.get("n_encoder_images") != 664
            or failed_attempt.get("external_labels_read") is not False
            or failed_attempt.get("score_artifact_written") is not False
            or correction.get("status") != "CORRECTED_FAILED_ATTEMPT_FORWARD_COUNT"
            or correction.get("source_audit_sha256") != sha256_file(FIXED_FAILURE_AUDIT)
            or correction.get("record_id") != failed_attempt.get("record_id")
            or correction.get("reported_n_encoder_images") != 664
            or correction.get("corrected_n_encoder_images") != 663
            or correction.get("gpu_seconds_measured") is not False
            or correction.get("external_labels_read") is not False
            or correction.get("score_artifact_written") is not False
            or fixed_summary.get("prior_failed_attempt_encoder_forwards") != 663
            or fixed_summary.get("new_encoder_forwards")
            != int(fixed_summary.get("successful_score_encoder_forwards", -1)) + 663
            or fixed_summary.get("prior_failed_attempt_correction", {}).get("sha256")
            != sha256_file(FIXED_FAILURE_CORRECTION)
        ):
            raise RuntimeError("Stage-4 FIXED prior failed-attempt audit is invalid")
    elif failed_attempt_entry is not None:
        raise RuntimeError("Stage-4 FIXED summary has an unexpected prior-attempt audit")
    roster_sha = sha256_file(ROSTER)
    if roster_sha != EXPECTED_ROSTER_SHA256:
        raise RuntimeError("Committed S5_DATA roster SHA-256 differs from the notified freeze")

    code_entries = {}
    code_paths = sorted([
        *CODE.glob("*.py"),
        *CODE.glob("*.sh"),
        CORE_ROOT / "S5_P2/code/s5_p2.py",
        CORE_ROOT / "S5_P3/code/s5_p3.py",
    ])
    for path in code_paths:
        require_file(path)
        code_entries[relative_core(path)] = sha256_file(path)
    code_bundle = ARTIFACTS / "s5_p4_code_bundle.json"
    write_json(code_bundle, {
        "bundle_schema": "S5_P4_A1_CODE_BUNDLE_V1",
        "files_sha256": code_entries,
        "label_free_diagnostic_summary_sha256": sha256_file(CACHE_DIAGNOSTICS),
        "label_free_diagnostic_rows_sha256": sha256_file(CACHE_DIAGNOSTIC_ROWS),
    })

    upstream_marker = UPSTREAM / "UPSTREAM_COMMIT"
    if not upstream_marker.is_file():
        raise RuntimeError("Pinned Stage-4 upstream commit marker is missing")
    renderer_bundle = ARTIFACTS / "renderer_code_bundle.json"
    import sys
    sys.path.insert(0, str(RENDERER_DIR))
    import s4_vit4ts as s4

    renderer_sources = sorted(RENDERER_DIR.glob("*.py"))
    if RENDERER not in renderer_sources or NUISANCE not in renderer_sources:
        raise RuntimeError("Stage-4 renderer bundle is missing required harness sources")
    write_json(renderer_bundle, {
        "bundle_schema": "S4_RENDERER_CODE_BUNDLE_V1",
        "files_sha256": {
            relative_core(path): sha256_file(require_file(path))
            for path in renderer_sources
        },
        "upstream_commit": upstream_marker.read_text().strip(),
        "upstream_source_sha256": s4.source_sha(UPSTREAM / "src"),
        "pinned_expected_commit": "0be0fc5",
        "weights_sha256": s4.WEIGHTS_SHA256,
    })

    evaluator_bundle = ARTIFACTS / "evaluator_code_bundle.json"
    write_json(evaluator_bundle, {
        "bundle_schema": "S5_P4_A1_EVALUATOR_BUNDLE_V1",
        "files_sha256": {
            relative_core(CODE / "s5_p4_a1_evaluate.py"): sha256_file(CODE / "s5_p4_a1_evaluate.py"),
            relative_core(CODE / "test_s5_p4_a1_evaluate.py"): sha256_file(CODE / "test_s5_p4_a1_evaluate.py"),
            relative_core(CUSTODIAN): sha256_file(CUSTODIAN),
        },
        "metric_implementation": relative_core(METRIC),
        "metric_implementation_sha256": sha256_file(METRIC),
    })

    router_bundle = ARTIFACTS / "final_router_freeze_bundle.json"
    router_state = json.loads(FINAL_ROUTER.read_text())
    choice_rows = pd.read_csv(CHOICES, keep_default_na=False).to_dict("records")
    write_json(router_bundle, {
        **router_state,
        "bundle_schema": "S5_P4_A1_FINAL_ROUTER_BUNDLE_V1",
        "router_path": relative_core(FINAL_ROUTER),
        "router_sha256": sha256_file(FINAL_ROUTER),
        "final_egr_training_summary_path": relative_core(FINAL_EGR_SUMMARY),
        "final_egr_training_summary_sha256": sha256_file(FINAL_EGR_SUMMARY),
        "r4_choice_manifest_path": relative_core(CHOICES),
        "r4_choice_manifest_sha256": sha256_file(CHOICES),
        "r4_choice_rows": choice_rows,
        "external_frozen_score_manifest_path": relative_core(SCORE_MANIFEST),
        "external_frozen_score_manifest_sha256": sha256_file(SCORE_MANIFEST),
        "fixed_scores_summary_path": relative_core(FIXED_SUMMARY),
        "fixed_scores_summary_sha256": sha256_file(FIXED_SUMMARY),
        "fixed_failed_attempt_audit": (
            {
                "path": relative_core(FIXED_FAILURE_AUDIT),
                "sha256": sha256_file(FIXED_FAILURE_AUDIT),
                "record_id": failed_attempt.get("record_id"),
                "n_encoder_images": failed_attempt.get("n_encoder_images"),
                "gpu_seconds_measured": failed_attempt.get("gpu_seconds_measured"),
            }
            if fixed_summary.get("resumed_after_interrupted_attempt")
            else None
        ),
        "fixed_failed_attempt_correction": (
            {
                "path": relative_core(FIXED_FAILURE_CORRECTION),
                "sha256": sha256_file(FIXED_FAILURE_CORRECTION),
                "corrected_n_encoder_images": correction[
                    "corrected_n_encoder_images"
                ],
                "gpu_seconds_measured": correction["gpu_seconds_measured"],
            }
            if fixed_summary.get("resumed_after_interrupted_attempt")
            else None
        ),
    })

    return {
        "egr_v2_checkpoint": artifact_entry(FINAL_EGR),
        "r4_router": artifact_entry(router_bundle),
        "s5_p4_code": artifact_entry(code_bundle),
        "lab_code": artifact_entry(LAB),
        "renderer_code": artifact_entry(renderer_bundle),
        "evaluator_code": artifact_entry(evaluator_bundle),
        "metric_code": artifact_entry(METRIC),
        "incart_cohorts_csv": artifact_entry(COHORT),
        "mcm_label_free_manifest_csv": artifact_entry(MCM_MANIFEST),
        "unseal_roster_csv": artifact_entry(ROSTER),
    }


def run() -> dict:
    if RECEIPT.exists():
        raise RuntimeError("Freeze receipt already exists; refusing to rewrite or replace it")
    validation_receipt = RECEIPT.with_name(".freeze_receipt.validation.tmp.json")
    if validation_receipt.exists():
        raise RuntimeError("A prior receipt-validation temporary file exists; inspect it first")
    freeze_summary_path = A1_RESULTS / "external_score_freeze_summary.json"
    if not freeze_summary_path.is_file():
        raise RuntimeError("Label-free external score freeze summary is missing")
    freeze_summary = json.loads(freeze_summary_path.read_text())
    if (
        freeze_summary.get("status") != "PASS_LABEL_FREE_EXTERNAL_SCORE_FREEZE"
        or freeze_summary.get("labels_read") is not False
        or freeze_summary.get("external_metrics_computed") is not False
        or int(freeze_summary.get("n_score_files", -1)) != 1040
    ):
        raise RuntimeError("External score freeze did not pass its label-free completion gate")
    if (
        freeze_summary.get("score_manifest_sha256") != sha256_file(SCORE_MANIFEST)
        or freeze_summary.get("r4_choices_sha256") != sha256_file(CHOICES)
        or freeze_summary.get("fixed_scores_manifest_sha256")
        != sha256_file(A1_RESULTS / "fixed_scores_manifest.csv")
        or freeze_summary.get("fixed_scores_summary_sha256")
        != sha256_file(FIXED_SUMMARY)
        or freeze_summary.get("final_egr_checkpoint_sha256") != sha256_file(FINAL_EGR)
        or freeze_summary.get("final_router_sha256") != sha256_file(FINAL_ROUTER)
    ):
        raise RuntimeError("External score freeze summary/checkpoint/router hashes changed")
    # Keep INCART patient IDs as exact strings; default NA inference promotes
    # the mixed numeric/blank column to floats ("1.0" vs the frozen "1").
    score_frame = pd.read_csv(SCORE_MANIFEST, keep_default_na=False)
    custodian = load_custodian()
    score_rows = expected_score_rows(custodian, score_frame)
    summary_score_hashes = freeze_summary.get("score_file_sha256", {})
    observed_score_hashes = {
        f"{row['dataset']}/{row['record_id']}/{row['method']}": row["sha256"]
        for row in score_frame.to_dict("records")
    }
    if summary_score_hashes != observed_score_hashes:
        raise RuntimeError("Final score file hashes differ from the recorded freeze summary")
    artifacts = build_artifacts()
    if set(artifacts) != custodian.REQUIRED_ARTIFACTS:
        raise RuntimeError("Receipt artifacts differ from the S5_DATA fixed schema")
    receipt = {
        "schema_version": SCHEMA,
        "cohort_sha256": custodian.EXPECTED_COHORT_SHA256,
        "roster_sha256": EXPECTED_ROSTER_SHA256,
        "score_files": score_rows,
        "artifact_sha256": artifacts,
    }
    write_json(validation_receipt, receipt)
    receipt_sha = sha256_file(validation_receipt)
    validation = custodian.validate_score_receipt(
        receipt_path=validation_receipt,
        expected_receipt_sha256=receipt_sha,
        base_root=CORE_ROOT,
        cohort_csv=COHORT,
        roster_path=ROSTER,
        mcm_manifest_path=MCM_MANIFEST,
    )
    if (
        validation.get("status") != "PASS_RECEIPT"
        or validation.get("score_rows") != 1040
        or validation.get("incart_records") != 75
        or validation.get("mcm_records") != 55
        or validation.get("methods_per_record") != 8
    ):
        raise RuntimeError("S5_DATA receipt validator did not confirm the full frozen universe")
    validation_receipt.replace(RECEIPT)
    if sha256_file(RECEIPT) != receipt_sha:
        raise RuntimeError("Atomic final receipt promotion changed its SHA-256")
    validation = custodian.validate_score_receipt(
        receipt_path=RECEIPT,
        expected_receipt_sha256=receipt_sha,
        base_root=CORE_ROOT,
        cohort_csv=COHORT,
        roster_path=ROSTER,
        mcm_manifest_path=MCM_MANIFEST,
    )
    if (
        validation.get("status") != "PASS_RECEIPT"
        or validation.get("score_rows") != 1040
        or validation.get("incart_records") != 75
        or validation.get("mcm_records") != 55
        or validation.get("methods_per_record") != 8
    ):
        raise RuntimeError("Promoted receipt did not pass S5_DATA validation")
    validation_path = A1_RESULTS / "receipt_validation.json"
    write_json(validation_path, {
        **validation,
        "receipt_path": relative_core(RECEIPT),
        "receipt_sha256": receipt_sha,
        "validator_path": relative_core(CUSTODIAN),
        "validator_sha256": sha256_file(CUSTODIAN),
        "external_labels_read": False,
        "unseal_invoked": False,
        "receipt_commit_push_required_before_unseal": True,
    })
    result = {
        "status": "PASS_RECEIPT_VALIDATION_WAITING_FOR_PUSH",
        "receipt_path": str(RECEIPT),
        "receipt_sha256": receipt_sha,
        "validation": validation,
        "roster_sha256": EXPECTED_ROSTER_SHA256,
        "external_labels_read": False,
        "unseal_invoked": False,
        "receipt_commit_push_required_before_unseal": True,
        "large_score_artifacts_remain_remote": True,
    }
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)
    return result


if __name__ == "__main__":
    run()
