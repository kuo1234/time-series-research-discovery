#!/usr/bin/env python3
"""Fail-closed, one-shot A1 external evaluation after custodian unsealing.

Importing this file and running its synthetic tests does not open labels. The
real-label path revalidates the complete score receipt and the S5 unseal
ledger's per-label hashes before opening any label file. The output directory
is a one-shot marker and must not be removed to enable a second evaluation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

METHODS = ("R4", "EGR-v2", "PCW_x30", "PCW_k3", "RAW_k3", "RAW_x30", "FIXED", "FUSE")
BOOTSTRAPS = 10_000
BOOT_SEED = 202712080402
S5_EVAL_END = 40_000
HOME = Path.home()
BASE_ROOT = HOME / "core2612"
S5_ROOT = BASE_ROOT / "S5_P4"
S4_DATA_ROOT = BASE_ROOT / "S4_DATA/confirm_incart_v1"
UNSEALED_LABELS = S4_DATA_ROOT / "unsealed_s5/labels"
S5_UNSEAL_LEDGER = S4_DATA_ROOT / "unsealed_s5/ledger.jsonl"
S4_MCM_ROOT = BASE_ROOT / "S4_DATA/confirm_v1/unsealed_mcm"
S4_STAGE4_LABELS = S4_DATA_ROOT / "unsealed/labels"
S4_SEALED_LABELS = S4_DATA_ROOT / "sealed/labels"
S4_LABEL_MANIFEST = S4_DATA_ROOT / "sealed/label_manifest.json"
S4_LABEL_INPUTS = S4_DATA_ROOT / "unsealed/input_sha256.json"
R4_CHOICES_PATH = S5_ROOT / "A1/results/external_r4_choices.csv"
EXPECTED_S5_LEDGER_SHA256 = (
    "1ce734a978ce1311a45f4a174b708db91301351d978d003bb31b1c4f9c5b569f"
)
EXPECTED_S5_RECEIPT_SHA256 = (
    "787111a6757b121d515dba2a12bef8b4cdf8c07b963b8f3d18a08ce796885215"
)
EXPECTED_FROZEN_EVALUATOR_SHA256 = (
    "6bc980fd34cdefaba8dfabb8c266f78c02d618c91829212ea8b2de2c613b6549"
)
EXPECTED_RECEIPT_GITHUB_COMMIT = "c378ec3"
EXPECTED_S4_LABEL_MANIFEST_SHA256 = (
    "42690845ae39c549e84124a85d1018b8f6675558c599dba6dc9575becc178425"
)
EXPECTED_S4_LABEL_BUNDLE_SHA256 = (
    "a326583920b785d73971c08cca21c5d92cefaa206e6be07d1c8d77f3e54f10e0"
)
EXPECTED_S4_MCM_MAP_SHA256 = (
    "bb2aff92acdd3cf5ba6af1f62a4f64a88bb4723835aa74a9c783dc2de688d50c"
)
EXPECTED_R4_CHOICES_SHA256 = (
    "71c72a86ccebc7fc2f6ddbaeb55838fe470ee7380a2b1eb74636a0f33b2066ab"
)
SECONDARY_CONTRASTS = (
    ("R4", "EGR-v2"),
    ("R4", "PCW_k3"),
    ("EGR-v2", "PCW_x30"),
    ("R4", "RAW_k3"),
    ("R4", "FIXED"),
    ("R4", "FUSE"),
)
DATASET_SPEC = {
    "INCART-S": ("INCART", "patient_id"),
    "INCART-P": ("INCART", "patient_id"),
    "INCART-E": ("INCART", "patient_id"),
    "MCM": ("MCM", "domain"),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def paired_patient_bootstrap(
    patient_differences: dict[str, float],
    *,
    seed: int = BOOT_SEED,
    replicates: int = BOOTSTRAPS,
) -> dict[str, Any]:
    if not patient_differences:
        raise RuntimeError("No evaluable patients remain after common-set exclusions")
    names = sorted(patient_differences)
    values = np.asarray([patient_differences[name] for name in names], dtype=np.float64)
    if not np.isfinite(values).all():
        raise RuntimeError("Patient-level paired differences must all be finite")
    point = float(values.mean())
    rng = np.random.default_rng(seed)
    draws = values[rng.integers(0, len(values), size=(replicates, len(values)))].mean(axis=1)
    loo = [
        float(np.delete(values, index).mean())
        for index in range(len(values))
        if len(values) > 1
    ]
    low, high = float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))
    status = classify_primary(point, low, high)
    return {
        "status": status,
        "n_patients": int(len(names)),
        "point_estimate": point,
        "ci_low_2_5": low,
        "ci_high_97_5": high,
        "bootstrap_replicates": int(replicates),
        "bootstrap_seed": int(seed),
        "leave_one_patient_out_min": float(min(loo)) if loo else None,
        "leave_one_patient_out_max": float(max(loo)) if loo else None,
        "patient_differences": [
            {"patient_id": name, "difference": float(patient_differences[name])}
            for name in names
        ],
    }


def classify_primary(point: float, ci_low: float, ci_high: float) -> str:
    values = np.asarray([point, ci_low, ci_high], dtype=np.float64)
    if not np.isfinite(values).all() or ci_low > ci_high:
        raise RuntimeError("Primary estimate and confidence interval are invalid")
    if ci_low > 0.0 and point >= 0.03:
        return "SUPPORTED"
    if ci_low > 0.0:
        return "POSITIVE_SMALL"
    if ci_high < 0.0:
        return "HARMFUL"
    return "INCONCLUSIVE"


def eligible_label_mask(labels: np.ndarray) -> tuple[bool, str]:
    values = np.asarray(labels)
    if values.ndim != 1 or not np.isin(values, (0, 1)).all():
        raise RuntimeError("External labels must be a one-dimensional binary mask")
    positives = int(values.sum())
    negatives = int(len(values) - positives)
    if positives == 0:
        return False, "no_positive"
    if negatives == 0:
        return False, "no_negative"
    return True, "eligible"


def evaluate_dataset_arrays(
    records: list[dict[str, Any]],
    *,
    metric,
    ap_metric,
    patient_bootstrap: bool,
) -> dict[str, Any]:
    """Pure evaluator over supplied arrays; used by synthetic tests only."""
    common = []
    exclusions = {"no_positive": 0, "no_negative": 0}
    by_method: dict[str, list[float]] = {method: [] for method in METHODS}
    by_patient_method: dict[str, dict[str, list[float]]] = {}
    ap_by_method: dict[str, list[float]] = {method: [] for method in METHODS}
    for record in records:
        labels = np.asarray(record["labels"])
        eligible, reason = eligible_label_mask(labels)
        if not eligible:
            exclusions[reason] += 1
            continue
        scores = record["scores"]
        if set(scores) != set(METHODS):
            raise RuntimeError("Every evaluated record must have the exact frozen method set")
        length = len(labels)
        row_metrics = {}
        row_ap = {}
        for method in METHODS:
            score = np.asarray(scores[method])
            if (
                score.ndim != 1
                or len(score) != length
                or score.dtype.kind not in "fiu"
                or not np.isfinite(score).all()
            ):
                raise RuntimeError("Common-valid-set score length/finite check failed")
            row_metrics[method] = float(metric(score, labels))
            row_ap[method] = float(ap_metric(labels, score))
            if not np.isfinite([row_metrics[method], row_ap[method]]).all():
                raise RuntimeError("An external metric is nonfinite")
            by_method[method].append(row_metrics[method])
            ap_by_method[method].append(row_ap[method])
        common.append({
            "record_id": str(record["record_id"]),
            "patient_id": str(record["patient_id"]),
            "metrics": row_metrics,
            "average_precision": row_ap,
        })
        by_patient_method.setdefault(str(record["patient_id"]), {})
        for method in METHODS:
            by_patient_method[str(record["patient_id"])].setdefault(method, []).append(
                row_metrics[method]
            )
    if not common:
        raise RuntimeError("No records remain in the common valid evaluation set")
    record_means = {
        method: float(np.mean(values))
        for method, values in by_method.items()
    }
    record_ap_means = {
        method: float(np.mean(values))
        for method, values in ap_by_method.items()
    }
    patient_means = {
        patient: {
            method: float(np.mean(values[method]))
            for method in METHODS
        }
        for patient, values in by_patient_method.items()
    }
    patient_differences = {
        patient: patient_means[patient]["R4"] - patient_means[patient]["PCW_x30"]
        for patient in patient_means
    }
    primary = (
        paired_patient_bootstrap(patient_differences)
        if patient_bootstrap
        else None
    )
    secondary = {}
    for left, right in (
        ("R4", "EGR-v2"),
        ("R4", "PCW_k3"),
        ("EGR-v2", "PCW_x30"),
        ("R4", "RAW_k3"),
        ("R4", "FIXED"),
        ("R4", "FUSE"),
    ):
        secondary[f"{left}-{right}"] = float(
            np.mean([
                patient_means[patient][left] - patient_means[patient][right]
                for patient in patient_means
            ])
        )
    return {
        "n_records_common_valid": int(len(common)),
        "n_patients_common_valid": int(len(patient_means)),
        "exclusions": exclusions,
        "record_mean_metrics": record_means,
        "record_mean_average_precision": record_ap_means,
        "patient_mean_metrics": patient_means,
        "primary_R4_minus_PCW_x30_patient_bootstrap": primary,
        "secondary_patient_equal_weight_contrasts": secondary,
        "per_record_metrics": common,
        "external_labels_read_by_function": True,
    }


def import_custodian(script_path: Path):
    spec = importlib.util.spec_from_file_location("s5_p4_unseal_custodian", script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load the frozen S5 label custodian")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def import_frozen_evaluator(script_path: Path):
    if sha256_file(script_path) != EXPECTED_FROZEN_EVALUATOR_SHA256:
        raise RuntimeError("Receipt-bound frozen evaluator SHA-256 mismatch")
    spec = importlib.util.spec_from_file_location(
        "s5_p4_a1_frozen_evaluator", script_path
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load the receipt-bound frozen evaluator")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if (
        tuple(module.METHODS) != METHODS
        or module.BOOTSTRAPS != BOOTSTRAPS
        or module.BOOT_SEED != BOOT_SEED
        or module.S5_EVAL_END != S5_EVAL_END
    ):
        raise RuntimeError("Frozen evaluator constants differ from A1-3")
    return module


def sha256_bundle(directory: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(item for item in directory.rglob("*") if item.is_file()):
        digest.update(path.relative_to(directory).as_posix().encode("utf-8"))
        digest.update(b"\0")
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                digest.update(chunk)
    return digest.hexdigest()


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def validate_label_provenance(
    *,
    custodian,
    receipt_sha256: str,
    cohort_rows: list[dict[str, str]],
    mcm_inventory: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Check all label provenance and file hashes before loading any label arrays."""
    if sha256_file(S5_UNSEAL_LEDGER) != EXPECTED_S5_LEDGER_SHA256:
        raise RuntimeError("INCART S5 unseal ledger SHA-256 mismatch")
    ledger_lines = [
        line for line in S5_UNSEAL_LEDGER.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(ledger_lines) != 1:
        raise RuntimeError("Expected exactly one S5 label-unseal ledger event")
    try:
        ledger = json.loads(ledger_lines[0])
    except json.JSONDecodeError as exc:
        raise RuntimeError("S5 label-unseal ledger JSON is invalid") from exc

    s_rows = [row for row in cohort_rows if row["cohort"] == "INCART-S"]
    p_rows = [row for row in cohort_rows if row["cohort"] == "INCART-P"]
    e_rows = [
        row for row in cohort_rows
        if row["cohort"] == "INCART-E_or_S4noPos"
    ]
    s5_rows = s_rows + p_rows
    expected_s5_ids = {row["record_id"] for row in s5_rows}
    ledger_hashes = ledger.get("label_file_sha256")
    if (
        ledger.get("event") != "INCART_S5_LABEL_UNSEAL"
        or ledger.get("score_freeze_receipt_sha256") != receipt_sha256.lower()
        or ledger.get("receipt_github_commit") != EXPECTED_RECEIPT_GITHUB_COMMIT
        or ledger.get("unseal_completed_at_utc") != "2026-12-08T17:11:27+00:00"
        or ledger.get("cohort_sha256") != custodian.EXPECTED_COHORT_SHA256
        or ledger.get("record_list_sha256") != custodian.EXPECTED_ROSTER_SHA256
        or ledger.get("score_rows_reverified") != 1040
        or ledger.get("record_count") != 50
        or ledger.get("label_length") != S5_EVAL_END
        or ledger.get("label_contents_logged") is not False
        or not isinstance(ledger_hashes, dict)
        or set(ledger_hashes) != {f"labels/{record_id}.npz" for record_id in expected_s5_ids}
        or len(expected_s5_ids) != 50
    ):
        raise RuntimeError("S5 unseal ledger identity or record coverage mismatch")
    observed_s5_files = {
        path.name for path in UNSEALED_LABELS.glob("*.npz") if path.is_file()
    }
    if observed_s5_files != {f"{record_id}.npz" for record_id in expected_s5_ids}:
        raise RuntimeError("S5 unsealed label inventory differs from its ledger")
    for relative, expected_sha in ledger_hashes.items():
        if (
            not isinstance(expected_sha, str)
            or len(expected_sha) != 64
            or any(char not in "0123456789abcdef" for char in expected_sha.lower())
        ):
            raise RuntimeError("S5 unseal ledger contains a malformed label SHA-256")
        path = UNSEALED_LABELS.parent / relative
        if not path.is_file() or sha256_file(path) != str(expected_sha).lower():
            raise RuntimeError(f"S5 unsealed label SHA-256 mismatch: {relative}")

    # Stage-4 INCART-E labels have a sealed source manifest and sealed array
    # bundle. Validate both before opening the released NPZ copies.
    stage4_inputs = json.loads(S4_LABEL_INPUTS.read_text(encoding="utf-8"))
    label_manifest_sha = sha256_file(S4_LABEL_MANIFEST)
    if (
        label_manifest_sha != EXPECTED_S4_LABEL_MANIFEST_SHA256
        or stage4_inputs.get("sealed_label_manifest") != label_manifest_sha
    ):
        raise RuntimeError("Stage-4 sealed label-manifest SHA-256 mismatch")
    stage4_manifest = json.loads(S4_LABEL_MANIFEST.read_text(encoding="utf-8"))
    manifest_rows = stage4_manifest.get("files")
    expected_e_ids = {row["record_id"] for row in e_rows}
    if (
        not isinstance(manifest_rows, list)
        or {row.get("record_id") for row in manifest_rows} != expected_e_ids
        or len(manifest_rows) != len(expected_e_ids)
        or len(expected_e_ids) != 25
    ):
        raise RuntimeError("Stage-4 label manifest differs from INCART-E cohort")
    for row in manifest_rows:
        sealed_path = S4_SEALED_LABELS / f"{row['record_id']}.npy"
        if (
            not sealed_path.is_file()
            or sha256_file(sealed_path) != str(row["label_mask_sha256"]).lower()
        ):
            raise RuntimeError("Stage-4 sealed INCART-E label-array SHA-256 mismatch")
    expected_sealed_bundle = stage4_inputs.get("sealed_label_arrays_bundle")
    if (
        expected_sealed_bundle != EXPECTED_S4_LABEL_BUNDLE_SHA256
        or sha256_bundle(S4_SEALED_LABELS) != expected_sealed_bundle
    ):
        raise RuntimeError("Stage-4 sealed INCART-E label bundle SHA-256 mismatch")
    stage4_paths = {
        path.stem: path for path in S4_STAGE4_LABELS.glob("*.npz") if path.is_file()
    }
    if set(stage4_paths) != expected_e_ids:
        raise RuntimeError("Stage-4 released INCART-E label inventory mismatch")
    stage4_npz_hashes = {
        record_id: sha256_file(path) for record_id, path in stage4_paths.items()
    }

    # MCM labels are selected only through the released crosswalk. The frozen
    # score receipt and label-free manifest define exactly which 55 rows apply.
    mcm_map_path = S4_MCM_ROOT / "mcm_domain_map.csv"
    mcm_map_rows = read_csv_rows(mcm_map_path)
    map_by_id = {row["series_id"]: row for row in mcm_map_rows}
    if (
        len(mcm_map_rows) != 60
        or len(map_by_id) != 60
        or sha256_file(mcm_map_path) != EXPECTED_S4_MCM_MAP_SHA256
    ):
        raise RuntimeError("MCM released label map must contain 60 unique candidates")
    if set(mcm_inventory) - set(map_by_id):
        raise RuntimeError("A scored MCM series is missing from mcm_domain_map.csv")
    mcm_label_hashes: dict[str, str] = {}
    mcm_label_paths: dict[str, Path] = {}
    mcm_label_root = (S4_MCM_ROOT / "labels").resolve(strict=True)
    all_map_label_paths: set[Path] = set()
    for row in mcm_map_rows:
        relative = Path(row.get("label_npz", ""))
        path = (S4_MCM_ROOT / relative).resolve(strict=True)
        try:
            path.relative_to(mcm_label_root)
        except ValueError as exc:
            raise RuntimeError("MCM label map path escapes its labels directory") from exc
        if not path.is_file():
            raise RuntimeError("MCM label-map target is not a regular file")
        all_map_label_paths.add(path)
    for series_id, frozen in mcm_inventory.items():
        row = map_by_id[series_id]
        if (
            row.get("domain") != frozen["domain"]
            or int(row.get("point_count", -1)) != frozen["length"]
        ):
            raise RuntimeError("MCM label map identity/length differs from frozen scores")
        relative = Path(row.get("label_npz", ""))
        path = (S4_MCM_ROOT / relative).resolve(strict=True)
        try:
            path.relative_to(mcm_label_root)
        except ValueError as exc:
            raise RuntimeError("MCM label map path escapes its labels directory") from exc
        if not path.is_file():
            raise RuntimeError("MCM label-map target is not a regular file")
        mcm_label_paths[series_id] = path
        mcm_label_hashes[series_id] = sha256_file(path)
    all_mcm_label_files = {
        path.resolve(strict=True)
        for path in (S4_MCM_ROOT / "labels").glob("*.npz")
        if path.is_file()
    }
    if (
        len(all_map_label_paths) != 60
        or all_mcm_label_files != all_map_label_paths
    ):
        raise RuntimeError("MCM label NPZ inventory differs from released crosswalk")

    return {
        "ledger_sha256": sha256_file(S5_UNSEAL_LEDGER),
        "ledger_receipt_sha256": ledger["score_freeze_receipt_sha256"],
        "ledger_github_commit": ledger["receipt_github_commit"],
        "s5_label_files_rehashed": len(ledger_hashes),
        "s5_label_file_sha256": dict(ledger_hashes),
        "stage4_label_manifest_sha256": label_manifest_sha,
        "stage4_sealed_label_bundle_sha256": expected_sealed_bundle,
        "stage4_released_label_npz_sha256": stage4_npz_hashes,
        "mcm_domain_map_sha256": sha256_file(mcm_map_path),
        "mcm_label_npz_sha256": mcm_label_hashes,
        "label_arrays_opened": False,
    }


def load_label_npz(
    path: Path,
    *,
    required_fields: set[str],
    label_field: str = "label",
) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != required_fields:
            raise RuntimeError(f"Label file schema mismatch: {path.name}")
        return {key: np.asarray(archive[key]) for key in archive.files}


def evaluate_unit_weighted(
    records: list[dict[str, Any]],
    *,
    frozen_evaluator,
    metric,
    ap_metric,
    unit_name: str,
    primary: bool,
) -> dict[str, Any]:
    # The existing tested core implements definability exclusions, common-set
    # validation, AP, unit-level metric means, the fixed contrasts, and the
    # registered patient bootstrap.
    result = frozen_evaluator.evaluate_dataset_arrays(
        records,
        metric=metric,
        ap_metric=ap_metric,
        patient_bootstrap=primary,
    )
    per_unit_ap: dict[str, dict[str, list[float]]] = {}
    for row in result["per_record_metrics"]:
        unit = row["patient_id"]
        per_unit_ap.setdefault(unit, {method: [] for method in METHODS})
        for method in METHODS:
            per_unit_ap[unit][method].append(
                float(row["average_precision"][method])
            )
    unit_ap_means = {
        unit: {
            method: float(np.mean(values[method]))
            for method in METHODS
        }
        for unit, values in per_unit_ap.items()
    }
    result["unit_name"] = unit_name
    result["n_units_common_valid"] = len(result["patient_mean_metrics"])
    result["unit_equal_method_means_vus_pr"] = {
        method: float(np.mean([
            values[method] for values in result["patient_mean_metrics"].values()
        ]))
        for method in METHODS
    }
    result["unit_equal_method_means_average_precision"] = {
        method: float(np.mean([
            values[method] for values in unit_ap_means.values()
        ]))
        for method in METHODS
    }
    result["unit_mean_average_precision"] = unit_ap_means
    result["unit_equal_contrasts"] = {
        contrast: float(np.mean([
            values[left] - values[right]
            for values in result["patient_mean_metrics"].values()
        ]))
        for left, right in SECONDARY_CONTRASTS
        for contrast in (f"{left}-{right}",)
    }
    result["unit_equal_contrast_scope"] = [
        f"{left}-{right}" for left, right in SECONDARY_CONTRASTS
    ]
    result["primary_R4_minus_PCW_x30_patient_bootstrap"] = (
        result["primary_R4_minus_PCW_x30_patient_bootstrap"]
        if primary else None
    )
    result["external_labels_read_by_function"] = True
    return result


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=fieldnames, extrasaction="ignore", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def run_external_once(
    *,
    receipt_path: Path,
    receipt_sha256: str,
    cohort_csv: Path,
    roster_csv: Path,
    mcm_manifest: Path,
    custodian_script: Path,
    output_dir: Path,
    acknowledge_post_unseal: bool,
) -> dict[str, Any]:
    if not acknowledge_post_unseal:
        raise RuntimeError(
            "Refusing external-label evaluation without explicit post-unseal authorization"
        )
    if receipt_sha256.lower() != EXPECTED_S5_RECEIPT_SHA256:
        raise RuntimeError("Authorized receipt SHA-256 differs from the pinned freeze receipt")
    if output_dir.exists():
        raise RuntimeError("One-shot external evaluation output already exists")
    custodian = import_custodian(custodian_script)
    frozen_evaluator = import_frozen_evaluator(
        S5_ROOT / "code/s5_p4_a1_evaluate.py"
    )
    receipt_result = custodian.validate_score_receipt(
        receipt_path=receipt_path,
        expected_receipt_sha256=receipt_sha256,
        base_root=BASE_ROOT,
        cohort_csv=cohort_csv,
        roster_path=roster_csv,
        mcm_manifest_path=mcm_manifest,
    )
    if receipt_result.get("status") != "PASS_RECEIPT":
        raise RuntimeError("Score receipt did not pass its pre-label gate")
    if sha256_file(receipt_path) != receipt_sha256.lower():
        raise RuntimeError("Receipt changed after pre-label validation")

    cohort_rows = read_csv_rows(cohort_csv)
    s_rows = [row for row in cohort_rows if row["cohort"] == "INCART-S"]
    p_rows = [row for row in cohort_rows if row["cohort"] == "INCART-P"]
    e_rows = [
        row for row in cohort_rows if row["cohort"] == "INCART-E_or_S4noPos"
    ]
    if (
        len(s_rows) != 34
        or len({row["patient_id"] for row in s_rows}) != 15
        or len(p_rows) != 16
        or len(e_rows) != 25
        or {row["patient_id"] for row in s_rows}
        & {row["patient_id"] for row in p_rows}
    ):
        raise RuntimeError("Frozen INCART-S/P/E cohort sizes or patient separation failed")
    if not S5_UNSEAL_LEDGER.is_file() or not S4_STAGE4_LABELS.is_dir():
        raise RuntimeError("Expected custodian-unsealed INCART label sources are missing")
    mcm_inventory = custodian.read_mcm_scored_inventory(mcm_manifest)
    provenance = validate_label_provenance(
        custodian=custodian,
        receipt_sha256=receipt_sha256,
        cohort_rows=cohort_rows,
        mcm_inventory=mcm_inventory,
    )
    provenance["frozen_evaluator_sha256"] = sha256_file(
        S5_ROOT / "code/s5_p4_a1_evaluate.py"
    )

    # Preload and re-hash every frozen score before labels are opened.
    receipt = custodian.load_receipt_json(receipt_path)
    score_rows = receipt["score_files"]
    scores_by_key: dict[tuple[str, str, str], np.ndarray] = {}
    for row in score_rows:
        key = (row["dataset"], row["record_id"], row["method"])
        path = custodian.rooted_file(BASE_ROOT, row["path"])
        if sha256_file(path) != row["sha256"].lower():
            raise RuntimeError("Frozen score changed after receipt validation")
        values = custodian.read_score_array(path, row.get("array_key"))
        if len(values) != row["length"] or not np.isfinite(values).all():
            raise RuntimeError("Frozen score failed its pre-label recheck")
        scores_by_key[key] = values
    expected_score_keys = {
        (dataset, record_id, method)
        for dataset, record_ids in (
            ("INCART", {row["record_id"] for row in cohort_rows}),
            ("MCM", set(mcm_inventory)),
        )
        for record_id in record_ids
        for method in METHODS
    }
    if set(scores_by_key) != expected_score_keys:
        raise RuntimeError("Frozen score keys are not the complete registered universe")

    choice_rows = read_csv_rows(R4_CHOICES_PATH)
    choice_by_key = {
        (row["dataset"], row["record_id"]): row for row in choice_rows
    }
    if (
        len(choice_by_key) != 130
        or len(choice_rows) != 130
        or set(choice_by_key)
        != {
            ("INCART", row["record_id"]) for row in cohort_rows
        } | {("MCM", record_id) for record_id in mcm_inventory}
    ):
        raise RuntimeError("Frozen label-free R4 choice inventory is incomplete")
    for row in choice_rows:
        if row.get("r4_choice") not in {"EGR-v2", "PCW_k3"}:
            raise RuntimeError("Frozen R4 choice is outside its two-method choice set")
    freeze_summary_path = S5_ROOT / "A1/results/external_score_freeze_summary.json"
    freeze_summary = json.loads(freeze_summary_path.read_text(encoding="utf-8"))
    if (
        freeze_summary.get("status") != "PASS_LABEL_FREE_EXTERNAL_SCORE_FREEZE"
        or freeze_summary.get("labels_read") is not False
        or freeze_summary.get("external_metrics_computed") is not False
        or freeze_summary.get("r4_choices_sha256") != EXPECTED_R4_CHOICES_SHA256
        or sha256_file(R4_CHOICES_PATH) != EXPECTED_R4_CHOICES_SHA256
        or Path(freeze_summary.get("r4_choices_path", "")).resolve()
        != R4_CHOICES_PATH.resolve()
    ):
        raise RuntimeError("Frozen R4 choice manifest failed its label-free freeze check")

    # Mark this as the one allowed attempt before loading any labels. A later
    # evaluator error is intentionally non-retryable.
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "execution_started.json").write_text(
        json.dumps({
            "status": "STARTED_EXTERNAL_EVALUATION_ONCE",
            "receipt_sha256": receipt_sha256.lower(),
            "ledger_sha256": provenance["ledger_sha256"],
            "frozen_evaluator_sha256": provenance["frozen_evaluator_sha256"],
            "external_labels_opened": False,
        }, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    records_by_dataset: dict[str, list[dict[str, Any]]] = {
        name: [] for name in DATASET_SPEC
    }
    source_metadata: dict[tuple[str, str], dict[str, Any]] = {}

    for cohort_name, rows in (
        ("INCART-S", s_rows),
        ("INCART-P", p_rows),
        ("INCART-E", e_rows),
    ):
        for cohort in rows:
            record_id = cohort["record_id"]
            patient_id = custodian.normalize_patient_id(cohort["patient_id"])
            if cohort_name in {"INCART-S", "INCART-P"}:
                label_path = UNSEALED_LABELS / f"{record_id}.npz"
                if sha256_file(label_path) != provenance[
                    "s5_label_file_sha256"
                ][f"labels/{record_id}.npz"].lower():
                    raise RuntimeError("S5 label changed after pre-label SHA validation")
                saved = load_label_npz(
                    label_path,
                    required_fields={"label", "record_id", "patient_id"},
                )
                if (
                    str(saved["record_id"].item()) != record_id
                    or custodian.normalize_patient_id(saved["patient_id"].item())
                    != patient_id
                ):
                    raise RuntimeError("S5 label identity differs from frozen cohort")
                labels = saved["label"]
            else:
                label_path = S4_STAGE4_LABELS / f"{record_id}.npz"
                if sha256_file(label_path) != provenance[
                    "stage4_released_label_npz_sha256"
                ][record_id]:
                    raise RuntimeError("Stage-4 INCART-E label changed after preflight")
                saved = load_label_npz(
                    label_path,
                    required_fields={"label", "record_id", "patient_id"},
                )
                if (
                    str(saved["record_id"].item()) != record_id
                    or custodian.normalize_patient_id(saved["patient_id"].item())
                    != patient_id
                    or saved["label"].ndim != 1
                    or len(saved["label"]) < S5_EVAL_END
                ):
                    raise RuntimeError("Stage-4 INCART-E label identity/length mismatch")
                with (S4_SEALED_LABELS / f"{record_id}.npy").open("rb") as stream:
                    sealed = np.load(stream, allow_pickle=False)
                if not np.array_equal(saved["label"], sealed):
                    raise RuntimeError("Stage-4 released label differs from sealed reference")
                labels = saved["label"][:S5_EVAL_END]
            if labels.shape != (S5_EVAL_END,) and cohort_name != "INCART-E":
                raise RuntimeError("S5 INCART label prefix length differs from A1")
            scores = {
                method: scores_by_key[("INCART", record_id, method)]
                for method in METHODS
            }
            choice = choice_by_key[("INCART", record_id)]["r4_choice"]
            record = {
                "record_id": record_id,
                "patient_id": patient_id,
                "labels": np.asarray(labels, dtype=np.uint8),
                "scores": scores,
            }
            records_by_dataset[cohort_name].append(record)
            source_metadata[(cohort_name, record_id)] = {
                "dataset": "INCART",
                "record_id": record_id,
                "patient_id": patient_id,
                "cohort": cohort_name,
                "domain": "",
                "r4_choice": choice,
                "label_source": (
                    "INCART_S5_unseal_ledger"
                    if cohort_name in {"INCART-S", "INCART-P"}
                    else "Stage4_unsealed_labels_prefix"
                ),
            }

    mcm_rows = read_csv_rows(S4_MCM_ROOT / "mcm_domain_map.csv")
    mcm_map = {row["series_id"]: row for row in mcm_rows}
    for series_id, frozen in mcm_inventory.items():
        map_row = mcm_map[series_id]
        label_path = S4_MCM_ROOT / map_row["label_npz"]
        if sha256_file(label_path) != provenance["mcm_label_npz_sha256"][series_id]:
            raise RuntimeError("MCM label NPZ changed after pre-label hash validation")
        saved = load_label_npz(
            label_path,
            required_fields={"label", "series_id", "domain"},
        )
        labels = saved["label"]
        if (
            str(saved["series_id"].item()) != series_id
            or str(saved["domain"].item()) != frozen["domain"]
            or labels.shape != (frozen["length"],)
        ):
            raise RuntimeError("MCM label identity/domain/length differs from map")
        record = {
            "record_id": series_id,
            # Existing pure evaluator groups records by its unit key. For MCM
            # this key is the frozen domain, so aggregation is domain-equal.
            "patient_id": frozen["domain"],
            "labels": np.asarray(labels, dtype=np.uint8),
            "scores": {
                method: scores_by_key[("MCM", series_id, method)]
                for method in METHODS
            },
        }
        records_by_dataset["MCM"].append(record)
        source_metadata[("MCM", series_id)] = {
            "dataset": "MCM",
            "record_id": series_id,
            "patient_id": "",
            "cohort": "MCM",
            "domain": frozen["domain"],
            "r4_choice": choice_by_key[("MCM", series_id)]["r4_choice"],
            "label_source": "mcm_domain_map.csv:label_npz",
        }

    # Verify none of the label files changed while the one-shot load ran.
    for relative, expected_sha in provenance["s5_label_file_sha256"].items():
        path = UNSEALED_LABELS.parent / relative
        if sha256_file(path) != expected_sha:
            raise RuntimeError("S5 label SHA-256 changed during evaluation")
    for record_id, expected_sha in provenance[
        "stage4_released_label_npz_sha256"
    ].items():
        if sha256_file(S4_STAGE4_LABELS / f"{record_id}.npz") != expected_sha:
            raise RuntimeError("Stage-4 label NPZ changed during evaluation")
    for series_id, expected_sha in provenance["mcm_label_npz_sha256"].items():
        if sha256_file(S4_MCM_ROOT / mcm_map[series_id]["label_npz"]) != expected_sha:
            raise RuntimeError("MCM label NPZ changed during evaluation")

    from sklearn.metrics import average_precision_score

    # Use the frozen TSB-AD v1.5 metric implementation reached through S5-P4.
    s5_code = S5_ROOT / "code/s5_p4.py"
    sys.path.insert(0, str(s5_code.parent))
    import s5_p4 as p4

    metric = lambda score, labels: p4.lab.vus_pr(score, labels, sw=100)
    results = {}
    for dataset in ("INCART-S", "INCART-P", "INCART-E", "MCM"):
        results[dataset] = evaluate_unit_weighted(
            records_by_dataset[dataset],
            frozen_evaluator=frozen_evaluator,
            metric=metric,
            ap_metric=average_precision_score,
            unit_name="domain" if dataset == "MCM" else "patient",
            primary=(dataset == "INCART-S"),
        )

    # Attach freeze-time, label-free R4 choices and explicit source/exclusion
    # metadata to the per-record table. No INCART-S operation point is computed.
    per_record_rows: list[dict[str, Any]] = []
    method_metric_fields = [
        f"{method}_{metric_name}"
        for method in METHODS
        for metric_name in ("VUS_PR", "average_precision")
    ]
    method_means_rows: list[dict[str, Any]] = []
    contrast_rows: list[dict[str, Any]] = []
    patient_diff_rows: list[dict[str, Any]] = []
    for dataset, result in results.items():
        included = {
            row["record_id"]: row for row in result["per_record_metrics"]
        }
        all_dataset_records = records_by_dataset[dataset]
        for record in all_dataset_records:
            record_id = record["record_id"]
            metadata = source_metadata[(dataset, record_id)]
            eligible, exclusion = frozen_evaluator.eligible_label_mask(
                record["labels"]
            )
            metric_row = included.get(record_id)
            row_out = {
                **metadata,
                "label_defined": eligible,
                "exclusion_reason": "" if eligible else exclusion,
                **{
                    field: ""
                    for field in method_metric_fields
                },
            }
            if metric_row is not None:
                for method in METHODS:
                    row_out[f"{method}_VUS_PR"] = metric_row["metrics"][method]
                    row_out[f"{method}_average_precision"] = metric_row[
                        "average_precision"
                    ][method]
            per_record_rows.append(row_out)

        unit_key = "domain" if dataset == "MCM" else "patient"
        for method in METHODS:
            method_means_rows.append({
                "dataset": dataset,
                "unit": unit_key,
                "method": method,
                "n_records_common_valid": result["n_records_common_valid"],
                "n_units_common_valid": result["n_units_common_valid"],
                "mean_VUS_PR": result["unit_equal_method_means_vus_pr"][method],
                "mean_average_precision": result[
                    "unit_equal_method_means_average_precision"
                ][method],
            })
        if dataset in {"INCART-S", "MCM"}:
            for contrast, difference in result["unit_equal_contrasts"].items():
                contrast_rows.append({
                    "dataset": dataset,
                    "estimand": (
                        "R4_minus_PCW_x30_primary"
                        if dataset == "INCART-S"
                        and contrast == "R4-PCW_x30"
                        else "A1-4_secondary"
                    ),
                    "contrast": contrast.replace("-", "_minus_"),
                    "difference_VUS_PR": difference,
                    "unit": unit_key,
                    "n_records_common_valid": result["n_records_common_valid"],
                    "n_units_common_valid": result["n_units_common_valid"],
                })
        if dataset == "INCART-S":
            for row in result[
                "primary_R4_minus_PCW_x30_patient_bootstrap"
            ]["patient_differences"]:
                patient = row["patient_id"]
                patient_diff_rows.append({
                    "patient_id": patient,
                    "difference_R4_minus_PCW_x30": row["difference"],
                    **result["patient_mean_metrics"][patient],
                })

    primary_ci = results["INCART-S"][
        "primary_R4_minus_PCW_x30_patient_bootstrap"
    ]
    contrast_rows.append({
        "dataset": "INCART-S",
        "estimand": "primary_registered_decision",
        "contrast": "R4_minus_PCW_x30",
        "difference_VUS_PR": primary_ci["point_estimate"],
        "unit": "patient",
        "n_records_common_valid": results["INCART-S"]["n_records_common_valid"],
        "n_units_common_valid": primary_ci["n_patients"],
        "ci_low_2_5": primary_ci["ci_low_2_5"],
        "ci_high_97_5": primary_ci["ci_high_97_5"],
        "decision": primary_ci["status"],
    })

    for dataset, result in results.items():
        for reason, count in result["exclusions"].items():
            contrast_rows.append({
                "dataset": dataset,
                "estimand": "definability_exclusion_count",
                "contrast": reason,
                "difference_VUS_PR": "",
                "unit": "record",
                "n_records_common_valid": result["n_records_common_valid"],
                "n_units_common_valid": result["n_units_common_valid"],
                "exclusion_count": count,
            })

    mcm_preparation_exclusions: dict[str, int] = {}
    for row in read_csv_rows(mcm_manifest):
        if row["status"] != "prepared":
            mcm_preparation_exclusions[row["status"]] = (
                mcm_preparation_exclusions.get(row["status"], 0) + 1
            )
    primary = results["INCART-S"][
        "primary_R4_minus_PCW_x30_patient_bootstrap"
    ]
    results_json = {
        "status": "PASS_EXTERNAL_EVALUATION",
        "receipt_sha256": receipt_sha256.lower(),
        "receipt_validation": receipt_result,
        "cohort_sha256": custodian.sha256_file(cohort_csv),
        "roster_sha256": custodian.sha256_file(roster_csv),
        "label_provenance": provenance,
        "r4_choices_sha256": EXPECTED_R4_CHOICES_SHA256,
        "one_shot_runner_sha256": sha256_file(Path(__file__).resolve()),
        "metric": "vendored TSB-AD v1.5 RangeAUC_volume_opt, sw=100",
        "average_precision": "sklearn average_precision_score",
        "method_set": list(METHODS),
        "primary_dataset": "INCART-S",
        "primary_estimand": (
            "first 40,000 samples; per-record lab VUS-PR; patient means; "
            "patient-equal paired bootstrap"
        ),
        "primary_classification": primary["status"],
        "primary_result": primary,
        "datasets": results,
        "contrast_rows": contrast_rows,
        "mcm_preparation_exclusion_counts": mcm_preparation_exclusions,
        "operation_points_or_FAR_reported": False,
        "external_labels_read_after_receipt_and_ledger_validation": True,
        "unseal_invoked_by_evaluator": False,
        "commit_or_push_performed": False,
    }

    write_csv(
        output_dir / "per_record_metrics.csv",
        per_record_rows,
        [
            "dataset", "record_id", "patient_id", "cohort", "domain",
            "r4_choice", "label_source", "label_defined", "exclusion_reason",
            *method_metric_fields,
        ],
    )
    write_csv(
        output_dir / "method_means.csv",
        method_means_rows,
        [
            "dataset", "unit", "method", "n_records_common_valid",
            "n_units_common_valid", "mean_VUS_PR", "mean_average_precision",
        ],
    )
    write_csv(
        output_dir / "contrasts.csv",
        contrast_rows,
        [
            "dataset", "estimand", "contrast", "difference_VUS_PR",
            "unit", "n_records_common_valid", "n_units_common_valid",
            "exclusion_count", "ci_low_2_5", "ci_high_97_5", "decision",
        ],
    )
    write_csv(
        output_dir / "incart_s_per_patient.csv",
        patient_diff_rows,
        ["patient_id", "difference_R4_minus_PCW_x30", *METHODS],
    )
    write_csv(
        output_dir / "r4_choices.csv",
        [
            {
                "record_id": row["record_id"],
                "patient_id": row["patient_id"],
                "r4_choice": row["r4_choice"],
            }
            for row in per_record_rows
            if row["dataset"] == "INCART-S"
        ],
        ["record_id", "patient_id", "r4_choice"],
    )
    (output_dir / "decision.json").write_text(
        json.dumps(results_json, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return results_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("evaluate-external-once",))
    parser.add_argument("--receipt", required=True, type=Path)
    parser.add_argument("--receipt-sha256", required=True)
    parser.add_argument("--cohort-csv", type=Path, default=S5_ROOT / "inputs/incart_s5_cohorts_v1.csv")
    parser.add_argument("--roster-csv", type=Path, default=HOME / "core2612/S5_DATA/incart_s5_unseal_roster_v1.csv")
    parser.add_argument("--mcm-manifest", type=Path, default=S5_ROOT / "external/MCM/label_free_manifest.csv")
    parser.add_argument("--custodian-script", type=Path, default=HOME / "core2612/S5_DATA/unseal_incart_s5_after_score_freeze.py")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=S5_ROOT / "external/evaluation_once_2026-12-09",
    )
    parser.add_argument(
        "--acknowledge-post-unseal",
        action="store_true",
        help="explicitly authorize the one-shot post-unseal real-label evaluation",
    )
    args = parser.parse_args()
    result = run_external_once(
        receipt_path=args.receipt,
        receipt_sha256=args.receipt_sha256,
        cohort_csv=args.cohort_csv,
        roster_csv=args.roster_csv,
        mcm_manifest=args.mcm_manifest,
        custodian_script=args.custodian_script,
        output_dir=args.output_dir,
        acknowledge_post_unseal=args.acknowledge_post_unseal,
    )
    print(json.dumps({
        "status": result["status"],
        "primary_classification": result["primary_classification"],
        "n_records_common_valid": result["datasets"]["INCART-S"]["n_records_common_valid"],
        "n_patients_common_valid": result["datasets"]["INCART-S"]["n_units_common_valid"],
        "labels_read_after_receipt_and_ledger_validation": True,
    }, indent=2))


if __name__ == "__main__":
    main()
