#!/usr/bin/env python3
"""Render the label-free A1 completion report from frozen JSON/CSV receipts."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path.home() / "core2612/S5_P4"
A1 = ROOT / "A1"
RESULTS = A1 / "results"
REPORT = ROOT / "code/S5_P4_REPORT.md"


def read_json(path: Path) -> dict:
    if not path.is_file():
        raise RuntimeError(f"Required report input is missing: {path}")
    return json.loads(path.read_text())


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def number(value) -> str:
    return f"{float(value):.4f}"


def contrast_table(rows: list[dict], title: str) -> list[str]:
    selected = sorted(rows, key=lambda row: str(row.get("stratum", "")))
    lines = [
        f"### {title}",
        "",
        "| Stratum | Contrast | Difference | 95% group-bootstrap CI | Groups |",
        "|---|---|---:|---:|---:|",
    ]
    for row in selected:
        difference = row.get(
            "difference", row.get("nested_minus_original_bias_estimate")
        )
        low = row.get("ci_low_2_5", row.get("bias_ci_low_2_5"))
        high = row.get("ci_high_97_5", row.get("bias_ci_high_97_5"))
        lines.append(
            "| {stratum} | {left} − {right} | {difference} | "
            "[{low}, {high}] | {groups} |".format(
                stratum=row.get("stratum", ""),
                left=row.get("left", "nested"),
                right=row.get("right", "original"),
                difference=number(difference),
                low=number(low),
                high=number(high),
                groups=int(row["n_groups"]),
            )
        )
    lines.append("")
    return lines


def run() -> Path:
    decision = read_json(ROOT / "results/decision.json")
    dev = read_json(RESULTS / "a1_dev_summary.json")
    dev_analyses = dev["analyses"]
    nested = dev_analyses["nested"]
    old_transform = dev_analyses["old_transform"]
    seed9 = dev_analyses["seed_20261209"]
    seed10 = dev_analyses["seed_20261210"]
    fuse = dev_analyses["fuse"]
    fixed = read_json(RESULTS / "fixed_scores_summary.json")
    final_egr = read_json(RESULTS / "EGRv2_all523_training.json")
    router = read_json(RESULTS / "R4_final_router_summary.json")
    freeze = read_json(RESULTS / "external_score_freeze_summary.json")
    validation = read_json(RESULTS / "receipt_validation.json")
    complete = read_json(RESULTS / "a1_pipeline_complete.json")
    receipt = A1 / "freeze_receipt.json"
    nested_disk = read_json(RESULTS / "nested/nested_summary.json")
    recovery_audit = None
    if dev.get("nested_summary_recovery_audit_path"):
        recovery_audit = read_json(
            Path(dev["nested_summary_recovery_audit_path"])
        )

    if (
        decision.get("status") != "PASS_DEV_SCREEN"
        or dev.get("status") != "PASS_A1_1_DESCRIPTIVE_DEV"
        or dev.get("original_decision_status") != "PASS_DEV_SCREEN"
        or dev.get("existing_settings_changed") is not False
        or dev.get("external_labels_read") is not False
        or fixed.get("status") != "PASS_LABEL_FREE_FIXED"
        or fixed.get("external_labels_read") is not False
        or fixed.get("external_metrics_computed") is not False
        or final_egr.get("status") != "PASS_FINAL_EGRV2_FIT"
        or final_egr.get("external_labels_read") is not False
        or router.get("status") != "PASS_FINAL_R4_FIT"
        or freeze.get("status") != "PASS_LABEL_FREE_EXTERNAL_SCORE_FREEZE"
        or freeze.get("labels_read") is not False
        or freeze.get("external_metrics_computed") is not False
        or validation.get("status") != "PASS_RECEIPT"
        or validation.get("external_labels_read") is not False
        or validation.get("unseal_invoked") is not False
        or complete.get("status") != "PASS_A1_LABEL_FREE_PIPELINE"
        or complete.get("external_labels_read") is not False
        or complete.get("unseal_invoked") is not False
        or not receipt.is_file()
    ):
        raise RuntimeError("A1 report inputs do not satisfy the label-free completion gates")
    if recovery_audit is not None and (
        recovery_audit.get("status") != "RECOVERED_NESTED_SUMMARY_KEY_MISMATCH"
        or recovery_audit.get("recovery_retrained_models") is not False
        or recovery_audit.get("external_labels_read") is not False
    ):
        raise RuntimeError("Nested summary recovery provenance failed report validation")
    if fixed.get("resumed_after_interrupted_attempt"):
        correction = read_json(RESULTS / "fixed_failed_attempt_correction.json")
        if (
            correction.get("status") != "CORRECTED_FAILED_ATTEMPT_FORWARD_COUNT"
            or correction.get("corrected_n_encoder_images") != 663
            or fixed.get("prior_failed_attempt_encoder_forwards") != 663
        ):
            raise RuntimeError("A1 FIXED interrupted-attempt correction is not validated")

    lines = [
        "# S5-P4 A1 Completion Report",
        "",
        "## Decision and scope",
        "",
        f"- Existing development decision: **{decision['status']}**; its gate was not changed.",
        f"- A1 descriptive DEV status: **{dev['status']}**; all 523 registered DEV A+B series.",
        "- Nested cross-fit, transform ablation, seed reruns, and FUSE are descriptive only; "
        "they do not reselect the method or alter the original go decision.",
        "- External scope: 75 INCART records and 55 prepared MCM series; "
        "methods are R4, EGR-v2, PCW_x30, PCW_k3, RAW_k3, RAW_x30, FIXED, and FUSE.",
        "",
        "## Label-free development analyses",
        "",
    ]
    if recovery_audit is not None:
        lines.extend([
            "- Nested OOF post-processing recovered from the completed 5×4 saved fits "
            "after a metric-column naming mismatch; no nested model was retrained. "
            f"Pre-repair CSV SHA-256: `{recovery_audit['pre_repair_nested_oof_sha256']}`; "
            "audit: `A1/results/nested/nested_summary_recovery_audit.json`.",
            "",
        ])
    lines.extend(contrast_table(
        nested_disk["nested_group_bootstrap"],
        "Nested group cross-fit: R4 − PCW_x30 (descriptive)",
    ))
    lines.extend(contrast_table(
        nested_disk["nested_minus_original_bias_bootstrap"],
        "Nested minus original-screen difference (descriptive bias estimate)",
    ))
    for title, summary in (
        ("Old-transform ablation", old_transform),
        ("Seed 20261209", seed9),
        ("Seed 20261210", seed10),
    ):
        rows = [
            row for row in summary.get("group_bootstrap_contrasts", [])
            if row.get("stratum") == "ALL"
        ]
        lines.extend(contrast_table(rows, title))
    fuse_rows = [
        row for row in fuse.get("group_bootstrap_contrasts", [])
        if row.get("stratum") == "ALL"
    ]
    lines.extend(contrast_table(fuse_rows, "Fixed FUSE contrasts (descriptive)"))

    correction_note = ""
    if fixed.get("resumed_after_interrupted_attempt"):
        correction = read_json(RESULTS / "fixed_failed_attempt_correction.json")
        correction_note = (
            f" The first I01 attempt's manifest-derived estimate of 664 encoder "
            f"forwards was corrected to {correction['corrected_n_encoder_images']} "
            "using the successful retry's matching numeric input and Stage-4 ledger "
            "row; GPU seconds for the failed attempt were not measured."
        )
    lines.extend([
        "## Final training and external score freeze",
        "",
        f"- Final EGR-v2 fit: **{final_egr['status']}**, seed {final_egr['seed']}, "
        f"checkpoint SHA-256 `{final_egr['checkpoint_sha256']}`.",
        f"- Final R4 router: **{router['status']}**, fitted on the frozen 523-series "
        "merged-OOF feature table.",
        f"- Stage-4 FIXED: **{fixed['status']}**, {fixed['n_incart']} INCART + "
        f"{fixed['n_mcm']} MCM; manifest SHA-256 `{fixed['manifest_sha256']}`."
        + correction_note,
        f"- External label-free freeze: **{freeze['status']}**, "
        f"{freeze['n_score_files']} finite score files; manifest SHA-256 "
        f"`{freeze['score_manifest_sha256']}`; zero new encoder forwards during "
        "cache-only final scoring.",
        "- No external labels were read, no external metrics were computed, and "
        "the true-label evaluator was not run.",
        "",
        "## Receipt and custodian validation",
        "",
        f"- Receipt: `{receipt}`",
        f"- Receipt SHA-256: `{validation['receipt_sha256']}`",
        f"- S5_DATA validation: **{validation['status']}**, "
        f"{validation['score_rows']} score rows / {validation['incart_records']} "
        f"INCART / {validation['mcm_records']} MCM / "
        f"{validation['methods_per_record']} methods per record.",
        f"- Registered roster SHA-256: `{validation['roster_sha256']}`.",
        "- Receipt has not been committed or pushed. No unseal was invoked; "
        "wait for the main-model confirmation and explicit next-step authorization.",
        "",
        "## Provenance",
        "",
        f"- Receipt validation record: "
        "`A1/results/receipt_validation.json` "
        f"(SHA-256 `{sha256_file(RESULTS / 'receipt_validation.json')}`).",
        f"- A1 pipeline completion record: "
        "`A1/results/a1_pipeline_complete.json` "
        f"(SHA-256 `{sha256_file(RESULTS / 'a1_pipeline_complete.json')}`).",
        "- No commit or push was performed for this work.",
        "",
    ])
    REPORT.write_text("\n".join(lines))
    print(json.dumps({
        "status": "PASS_A1_REPORT",
        "report_path": str(REPORT),
        "report_sha256": sha256_file(REPORT),
        "receipt_sha256": validation["receipt_sha256"],
        "external_labels_read": False,
        "unseal_invoked": False,
    }, indent=2, sort_keys=True))
    return REPORT


if __name__ == "__main__":
    run()
