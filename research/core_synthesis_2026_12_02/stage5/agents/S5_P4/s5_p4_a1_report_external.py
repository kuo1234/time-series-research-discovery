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
EXTERNAL_DIR = ROOT / "external/evaluation_once_2026-12-09"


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


def external_results_section(result: dict, output_dir: Path) -> list[str]:
    if (
        result.get("status") != "PASS_EXTERNAL_EVALUATION"
        or result.get("external_labels_read_after_receipt_and_ledger_validation")
        is not True
        or result.get("unseal_invoked_by_evaluator") is not False
        or result.get("commit_or_push_performed") is not False
    ):
        raise RuntimeError("External evaluation result failed report validation")
    primary = result["primary_result"]
    s = result["datasets"]["INCART-S"]
    lines = [
        "## Authorized one-time external evaluation",
        "",
        "- The one-shot fail-closed evaluator passed its receipt/score checks and "
        "rehashed all 50 INCART-S/P labels against the custodian ledger before "
        "opening label arrays. Receipt SHA-256: "
        f"`{result['receipt_sha256']}`; ledger SHA-256: "
        f"`{result['label_provenance']['ledger_sha256']}` "
        f"(GitHub receipt commit `{result['label_provenance']['ledger_github_commit']}`).",
        "- Primary INCART-S R4 − PCW_x30: "
        f"**{primary['status']}**, estimate {number(primary['point_estimate'])}, "
        f"95% patient-bootstrap CI "
        f"[{number(primary['ci_low_2_5'])}, {number(primary['ci_high_97_5'])}], "
        f"{primary['n_patients']} patients / {s['n_records_common_valid']} "
        f"defined records; seed {primary['bootstrap_seed']}, "
        f"{primary['bootstrap_replicates']:,} replicates.",
        "- INCART-S leave-one-patient-out range: "
        f"[{number(primary['leave_one_patient_out_min'])}, "
        f"{number(primary['leave_one_patient_out_max'])}]. Each patient's "
        "difference is in `external/evaluation_once_2026-12-09/incart_s_per_patient.csv`.",
        "- No INCART-S operating point or FAR was computed or reported.",
        "",
        "| Dataset | Unit weighting | Defined records / units | No positive | No negative |",
        "|---|---|---:|---:|---:|",
    ]
    for dataset in ("INCART-S", "INCART-P", "INCART-E", "MCM"):
        summary = result["datasets"][dataset]
        exclusions = summary["exclusions"]
        lines.append(
            f"| {dataset} | {summary['unit_name']} equal | "
            f"{summary['n_records_common_valid']} / {summary['n_units_common_valid']} | "
            f"{exclusions['no_positive']} | {exclusions['no_negative']} |"
        )
    lines.extend([
        "",
        "MCM label-free preparation exclusions (outside the 55 scored records): "
        + ", ".join(
            f"{name}={count}"
            for name, count in sorted(result["mcm_preparation_exclusion_counts"].items())
        )
        + ".",
        "",
        "### Unit-equal method means",
        "",
        "| Dataset | Method | VUS-PR | AP |",
        "|---|---|---:|---:|",
    ])
    for dataset in ("INCART-S", "INCART-P", "INCART-E", "MCM"):
        summary = result["datasets"][dataset]
        for method in result["method_set"]:
            lines.append(
                f"| {dataset} | {method} | "
                f"{number(summary['unit_equal_method_means_vus_pr'][method])} | "
                f"{number(summary['unit_equal_method_means_average_precision'][method])} |"
            )
    lines.extend([
        "",
        "### Registered A1-3/A1-4 contrasts",
        "",
        "| Dataset | Contrast | Difference in VUS-PR | Weighting |",
        "|---|---|---:|---|",
    ])
    contrasts = result["contrast_rows"]
    for row in contrasts:
        if row["estimand"] in {
            "primary_registered_decision",
            "A1-4_secondary",
        }:
            suffix = ""
            if row["estimand"] == "primary_registered_decision":
                suffix = (
                    f" (95% CI [{number(row['ci_low_2_5'])}, "
                    f"{number(row['ci_high_97_5'])}], {row['decision']})"
                )
            lines.append(
                f"| {row['dataset']} | {row['contrast']} | "
                f"{number(row['difference_VUS_PR'])}{suffix} | {row['unit']} equal |"
            )
    lines.extend([
        "",
        "Freeze-time R4 selection for every INCART-S record: "
        "`external/evaluation_once_2026-12-09/r4_choices.csv`.",
        "Per-record VUS-PR/AP and definability status for all four cohorts: "
        "`external/evaluation_once_2026-12-09/per_record_metrics.csv`.",
        "All method means and registered contrasts are also in "
        "`method_means.csv` and `contrasts.csv`; the complete result and "
        "pre-label provenance are in `decision.json`.",
        "",
        "| Artifact | SHA-256 |",
        "|---|---|",
    ])
    for filename in (
        "per_record_metrics.csv",
        "method_means.csv",
        "contrasts.csv",
        "incart_s_per_patient.csv",
        "r4_choices.csv",
        "decision.json",
    ):
        path = output_dir / filename
        lines.append(f"| `{filename}` | `{sha256_file(path)}` |")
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
    external_result_path = EXTERNAL_DIR / "decision.json"
    external_result = (
        read_json(external_result_path) if external_result_path.is_file() else None
    )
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
        "- External scores were frozen label-free before the authorized custodian "
        "unseal; the one-time true-label evaluation results are reported below.",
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
        "- The receipt was committed and pushed before the authorized unseal "
        "(GitHub commit `c378ec3`). The evaluator did not invoke unseal.",
        "",
        "## Provenance",
        "",
        f"- Receipt validation record: "
        "`A1/results/receipt_validation.json` "
        f"(SHA-256 `{sha256_file(RESULTS / 'receipt_validation.json')}`).",
        f"- A1 pipeline completion record: "
        "`A1/results/a1_pipeline_complete.json` "
        f"(SHA-256 `{sha256_file(RESULTS / 'a1_pipeline_complete.json')}`).",
        "- No commit or push was performed for the external evaluation.",
        "",
    ])
    if external_result is not None:
        lines.extend(external_results_section(external_result, EXTERNAL_DIR))
    REPORT.write_text("\n".join(lines))
    print(json.dumps({
        "status": "PASS_A1_REPORT",
        "report_path": str(REPORT),
        "report_sha256": sha256_file(REPORT),
        "receipt_sha256": validation["receipt_sha256"],
        "external_labels_read": external_result is not None,
        "unseal_invoked_by_evaluator": False,
    }, indent=2, sort_keys=True))
    return REPORT


if __name__ == "__main__":
    run()
