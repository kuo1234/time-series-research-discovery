#!/usr/bin/env python3
"""Fail-closed A1 external evaluation; real labels require an explicit gate.

Importing this file and running its synthetic tests does not open labels. The
real INCART path revalidates the complete receipt before opening any unsealed
label file. This evaluator must not be run on external labels during the
current S5-P4 freeze task.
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


def run_incart_s(
    *,
    receipt_path: Path,
    receipt_sha256: str,
    cohort_csv: Path,
    roster_csv: Path,
    mcm_manifest: Path,
    custodian_script: Path,
    output_dir: Path,
    acknowledge_post_push: bool,
) -> dict[str, Any]:
    if not acknowledge_post_push:
        raise RuntimeError(
            "Refusing external-label evaluation without explicit post-push authorization"
        )
    custodian = import_custodian(custodian_script)
    # This complete hash/schema/record×method validation is deliberately before
    # even checking for the unsealed labels directory.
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
    label_dir = UNSEALED_LABELS
    if not label_dir.is_dir():
        raise RuntimeError("S5 labels are not present; run the authorized custodian unseal first")

    with cohort_csv.open("r", newline="", encoding="utf-8") as stream:
        cohort_rows = list(csv.DictReader(stream))
    s_rows = [row for row in cohort_rows if row["cohort"] == "INCART-S"]
    p_rows = [row for row in cohort_rows if row["cohort"] == "INCART-P"]
    if (
        len(s_rows) != 34
        or len({row["patient_id"] for row in s_rows}) != 15
        or len(p_rows) != 16
        or {row["patient_id"] for row in s_rows}
        & {row["patient_id"] for row in p_rows}
    ):
        raise RuntimeError("Frozen INCART-S/P roster sizes or patient separation failed")
    score_rows = custodian.load_receipt_json(receipt_path)["score_files"]
    by_key = {
        (row["dataset"], row["record_id"], row["method"]): row
        for row in score_rows
    }
    records = []
    for cohort in s_rows:
        record_id = cohort["record_id"]
        label_path = label_dir / f"{record_id}.npz"
        if not label_path.is_file():
            raise RuntimeError("An expected S5 label file is missing")
        with np.load(label_path, allow_pickle=False) as archive:
            if set(archive.files) != {"label", "record_id", "patient_id"}:
                raise RuntimeError("Unsealed label file schema is invalid")
            if (
                str(np.asarray(archive["record_id"]).item()) != record_id
                or str(int(np.asarray(archive["patient_id"]).item()))
                != custodian.normalize_patient_id(cohort["patient_id"])
            ):
                raise RuntimeError("Unsealed label identity differs from frozen cohort")
            labels = np.asarray(archive["label"], dtype=np.uint8)
        if labels.shape != (S5_EVAL_END,):
            raise RuntimeError("Unsealed label prefix length differs from A1")
        scores = {}
        for method in METHODS:
            receipt_row = by_key.get(("INCART", record_id, method))
            if receipt_row is None:
                raise RuntimeError("Expected frozen INCART method score is missing")
            path = custodian.rooted_file(BASE_ROOT, receipt_row["path"])
            score = custodian.read_score_array(path, receipt_row.get("array_key"))
            if len(score) != S5_EVAL_END or not np.isfinite(score).all():
                raise RuntimeError("Frozen score failed the common-valid-set recheck")
            scores[method] = score
        records.append({
            "record_id": record_id,
            "patient_id": custodian.normalize_patient_id(cohort["patient_id"]),
            "labels": labels,
            "scores": scores,
        })

    from sklearn.metrics import average_precision_score

    # Use the frozen TSB-AD v1.5 metric implementation reached through S5-P4.
    s5_code = S5_ROOT / "code/s5_p4.py"
    sys.path.insert(0, str(s5_code.parent))
    import s5_p4 as p4

    result = evaluate_dataset_arrays(
        records,
        metric=lambda score, labels: p4.lab.vus_pr(score, labels, sw=100),
        ap_metric=average_precision_score,
        patient_bootstrap=True,
    )
    result.update({
        "status": "PASS_INCART_S_EVALUATION",
        "receipt_sha256": receipt_sha256.lower(),
        "receipt_validation": receipt_result,
        "cohort_sha256": custodian.sha256_file(cohort_csv),
        "roster_sha256": custodian.sha256_file(roster_csv),
        "main_estimand": "INCART-S records in first 40,000 samples, record VUS-PR -> patient mean -> patient-equal paired bootstrap",
        "primary_classification": result["primary_R4_minus_PCW_x30_patient_bootstrap"]["status"],
        "operation_points_or_FAR_reported": False,
        "method_set": list(METHODS),
        "metric": "vendored TSB-AD v1.5 RangeAUC_volume_opt, sw=100",
        "secondary_average_precision": result["record_mean_average_precision"],
        "labels_read_after_receipt_validation": True,
    })
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "incart_s_primary_result.json").write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    with (output_dir / "incart_s_per_patient.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["patient_id", "difference_R4_minus_PCW_x30"],
            lineterminator="\n",
        )
        writer.writeheader()
        for row in result["primary_R4_minus_PCW_x30_patient_bootstrap"]["patient_differences"]:
            writer.writerow({
                "patient_id": row["patient_id"],
                "difference_R4_minus_PCW_x30": row["difference"],
            })
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("evaluate-incart-s",))
    parser.add_argument("--receipt", required=True, type=Path)
    parser.add_argument("--receipt-sha256", required=True)
    parser.add_argument("--cohort-csv", type=Path, default=S5_ROOT / "inputs/incart_s5_cohorts_v1.csv")
    parser.add_argument("--roster-csv", type=Path, default=HOME / "core2612/S5_DATA/incart_s5_unseal_roster_v1.csv")
    parser.add_argument("--mcm-manifest", type=Path, default=S5_ROOT / "external/MCM/label_free_manifest.csv")
    parser.add_argument("--custodian-script", type=Path, default=HOME / "core2612/S5_DATA/unseal_incart_s5_after_score_freeze.py")
    parser.add_argument("--output-dir", type=Path, default=S5_ROOT / "A1/evaluation")
    parser.add_argument(
        "--acknowledge-post-push",
        action="store_true",
        help="explicitly authorize the post-freeze real-label evaluation",
    )
    args = parser.parse_args()
    result = run_incart_s(
        receipt_path=args.receipt,
        receipt_sha256=args.receipt_sha256,
        cohort_csv=args.cohort_csv,
        roster_csv=args.roster_csv,
        mcm_manifest=args.mcm_manifest,
        custodian_script=args.custodian_script,
        output_dir=args.output_dir,
        acknowledge_post_push=args.acknowledge_post_push,
    )
    print(json.dumps({
        "status": result["status"],
        "primary_classification": result["primary_classification"],
        "n_records_common_valid": result["n_records_common_valid"],
        "n_patients_common_valid": result["n_patients_common_valid"],
        "labels_read_after_receipt_validation": True,
    }, indent=2))


if __name__ == "__main__":
    main()
