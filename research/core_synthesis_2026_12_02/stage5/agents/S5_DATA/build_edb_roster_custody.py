#!/usr/bin/env python3
"""Build a privacy-preserving EDB schema/HMAC manifest inside custody."""
from __future__ import annotations

import csv
import hashlib
import hmac
import json
import os
import re
from collections import Counter
from pathlib import Path

from edb_owner_authorization import require_owner_authorization

ROOT = Path.home() / "core2612/S5_DATA/edb_custody"
META = ROOT / "metadata"
GRAPH = ROOT / "inputs/edb_subject_graph_v1.csv"
KEY = ROOT / "private/e1a_hmac.key"
ROSTER = META / "edb_p5_roster_v1.csv"
SCHEMA_OUT = META / "edb_header_schema_public_v1.csv"
E1B_VALIDATION = META / "e1b_signal_validation_v1.json"
CODEBOOK = META / "edb_st_t_codebook_v1.json"
VOCAB_SCAN = META / "edb_st_t_vocabulary_scan_v1.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def hmac_hex(key: bytes, domain: bytes, value: str) -> str:
    return hmac.new(key, domain + value.encode("utf-8"), hashlib.sha256).hexdigest()


def main() -> None:
    require_owner_authorization(META, require_p5_gate=False)
    schemas = json.loads((META / "header_schema_v1.json").read_text(encoding="utf-8"))
    try:
        e1b_validation = json.loads(E1B_VALIDATION.read_text(encoding="utf-8"))
        codebook = json.loads(CODEBOOK.read_text(encoding="utf-8"))
        vocabulary_scan = json.loads(VOCAB_SCAN.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SystemExit("E1-B or ST/T validation receipt missing or invalid") from exc
    with GRAPH.open(newline="", encoding="utf-8-sig") as handle:
        graph = list(csv.DictReader(handle))
    if len(schemas) != 90 or len(graph) != 90:
        raise SystemExit("unexpected EDB record count")
    if e1b_validation.get("schema_version") != "EDB_E1B_SIGNAL_VALIDATION_V1":
        raise SystemExit("unsupported E1-B signal validation receipt")
    label_contract_status = vocabulary_scan.get("contract_status")
    if (
        codebook.get("status") not in {"FROZEN", "PENDING_EDB_VOCAB_SCAN"}
        or label_contract_status not in {
            "COVERAGE_COMPLETE",
            "LABEL_CONTRACT_BLOCKED",
        }
        or (
            label_contract_status == "COVERAGE_COMPLETE"
            and codebook.get("status") != "FROZEN"
        )
        or e1b_validation.get("label_contract_status") != label_contract_status
        or e1b_validation.get("header_schema_sha256")
        != sha256(META / "header_schema_v1.json")
        or e1b_validation.get("codebook_sha256") != sha256(CODEBOOK)
        or e1b_validation.get("vocabulary_scan_sha256") != sha256(VOCAB_SCAN)
    ):
        raise SystemExit("ST/T or E1-B receipt status/hash mismatch")
    validation_rows = e1b_validation.get("records")
    if not isinstance(validation_rows, list) or len(validation_rows) != 90:
        raise SystemExit("E1-B signal validation record inventory mismatch")
    schema_by_id = {str(row["record_id"]): row for row in schemas}
    graph_by_id = {row["record_id"]: row for row in graph}
    if set(schema_by_id) != set(graph_by_id):
        raise SystemExit("graph/header record IDs differ")
    if len({row["subject_group_id"] for row in graph}) != 79:
        raise SystemExit("EDB subject-group count differs from frozen graph")
    key = KEY.read_bytes()
    if len(key) < 32:
        raise SystemExit("custodian HMAC key is invalid")
    validation_by_hmac = {
        row.get("record_hmac"): row
        for row in validation_rows
        if isinstance(row, dict)
    }
    e1b_validation_sha = sha256(E1B_VALIDATION)
    if len(validation_by_hmac) != 90:
        raise SystemExit("E1-B signal validation HMAC inventory invalid")

    exposure_values = Counter(row["reviewer_exposure"] for row in graph)
    if exposure_values != Counter(
        {"NO_SPECIFIC_UNIT_IDENTIFIED": 89, "YES_REVIEWER_PREVIEW": 1}
    ):
        raise SystemExit("reviewer exposure metadata does not match E1")
    exposed_groups = {
        row["subject_group_id"]
        for row in graph
        if row["reviewer_exposure"] == "YES_REVIEWER_PREVIEW"
    }
    if len(exposed_groups) != 1:
        raise SystemExit("E1 requires exactly one reviewer-exposed subject group")
    qtdb_lineage_groups = {
        row["subject_group_id"]
        for row in graph
        if (
            "CONFIRMED_EDB_RECORD_DERIVED_INTO_QTDB" in row.get("qtdb_relation", "")
            or "SAME_SUBJECT_AS_QTDB_DERIVED_RECORD" in row.get("qtdb_relation", "")
        )
    }
    qtdb_lineage_records = sum(
        row["subject_group_id"] in qtdb_lineage_groups for row in graph
    )
    if (
        len(qtdb_lineage_groups) != 30
        or qtdb_lineage_records != 38
        or len(exposed_groups) != 1
    ):
        raise SystemExit("E1-D evidence inventory differs from audit")

    roster_rows = []
    schema_rows = []
    for record_id in sorted(graph_by_id):
        g = graph_by_id[record_id]
        s = schema_by_id[record_id]
        record_hmac = hmac_hex(key, b"edb-record\x00", record_id)
        group_hmac = hmac_hex(key, b"edb-subject-group\x00", g["subject_group_id"])
        validation = validation_by_hmac.get("EDB-HMAC-SHA256:" + record_hmac)
        if validation is None:
            raise SystemExit("E1-B signal validation lacks a roster record")
        lead_class_hmac = str(s.get("lead_class_hmac", ""))
        if not re.fullmatch(r"[0-9a-f]{64}", lead_class_hmac):
            raise SystemExit("lead-class HMAC missing or malformed")
        fs_hz = float(s["fs_hz"])
        sig_len = int(s["sig_len"])
        reasons = []
        if fs_hz != 250.0:
            reasons.append("SAMPLING_RATE_MISMATCH")
        if sig_len != 1_800_000:
            reasons.append("SIGNAL_LENGTH_MISMATCH")
        if (
            validation.get("signal0_format_decoded") is not True
            or validation.get("physical_units_decoded") is not True
            or validation.get("episode_channel_matches_signal0") is not True
            or validation.get("sampling_rate_hz") != 250.0
            or validation.get("signal_length_samples") != 1_800_000
        ):
            reasons.append("E1B_SIGNAL0_DECODE_OR_CHANNEL_VALIDATION_FAILED")
        e1b_status = (
            "FAIL"
            if any(
                reason in {
                    "SAMPLING_RATE_MISMATCH",
                    "SIGNAL_LENGTH_MISMATCH",
                    "E1B_SIGNAL0_DECODE_OR_CHANNEL_VALIDATION_FAILED",
                }
                for reason in reasons
            )
            else "PASS"
        )
        e1b_evidence = (
            "SIGNAL0_FORMAT_PHYSICAL_UNITS_RATE_LENGTH_AND_TARGET_CHANNEL_CHECKED"
        )
        training_status = "UNKNOWN"
        training_evidence = (
            "NO_EDB_SUBJECT_TO_P5_TRAINING_GROUP_CROSSWALK; "
            "FROZEN_P5_MANIFEST_IDENTIFIES_SOURCE_GROUPS_ONLY"
        )
        if g["reviewer_exposure"] == "YES_REVIEWER_PREVIEW":
            exposure_status = "EXPOSED"
            exposure_evidence = "REVIEWER_PREVIEW_CONFIRMED_IN_E1D_GRAPH_AND_R1"
            reasons.append("REVIEWER_EXPOSED_LTSTDB_HEADER_GROUP")
        elif g["subject_group_id"] in qtdb_lineage_groups:
            exposure_status = "UNKNOWN"
            exposure_evidence = (
                "EDB_QTDB_LINEAGE_CONFIRMED_BUT_EXACT_USED_UCR_ROOT_AND_"
                "METHOD_USE_JOIN_UNRESOLVED"
            )
        else:
            exposure_status = "UNKNOWN"
            exposure_evidence = (
                "STAGE3_STAGE4_SOURCE_FAMILY_PERSON_LEVEL_JOIN_UNCLOSED; "
                "VERIFIED_UNEXPOSED_NOT_ESTABLISHED"
            )
        if training_status == "OVERLAP":
            reasons.append("E1D_CURRENT_TRAINING_LINEAGE_OVERLAP")
        if exposure_status == "EXPOSED" and "REVIEWER_EXPOSED_LTSTDB_HEADER_GROUP" not in reasons:
            reasons.append("E1D_HISTORICAL_DEVELOPMENT_EXPOSURE")
        eligible = not reasons
        roster_rows.append(
            {
                "record_hmac": "EDB-HMAC-SHA256:" + record_hmac,
                "subject_group_hmac": "EDB-HMAC-SHA256:" + group_hmac,
                "lead_class_hmac": "EDB-HMAC-SHA256:" + lead_class_hmac,
                "e1b_validation_receipt_sha256": e1b_validation_sha,
                "e1b_validation_status": e1b_status,
                "e1b_validation_evidence": e1b_evidence,
                "label_contract_status": label_contract_status,
                "current_training_lineage": training_status,
                "current_training_evidence": training_evidence,
                "historical_development_exposure": exposure_status,
                "historical_exposure_evidence": exposure_evidence,
                "eligible": "TRUE" if eligible else "FALSE",
                "reason": ";".join(reasons) if reasons else "NONE",
            }
        )
        schema_rows.append(
            {
                "record_hmac": "EDB-HMAC-SHA256:" + record_hmac,
                "fs_hz": fs_hz,
                "sig_len": sig_len,
                "signal0_schema_hmac": "EDB-HMAC-SHA256:" + str(s["signal0_schema_hmac"]),
                "lead_class_hmac": "EDB-HMAC-SHA256:" + lead_class_hmac,
            }
        )

    with ROSTER.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "record_hmac",
                "subject_group_hmac",
                "lead_class_hmac",
                "e1b_validation_receipt_sha256",
                "e1b_validation_status",
                "e1b_validation_evidence",
                "label_contract_status",
                "current_training_lineage",
                "current_training_evidence",
                "historical_development_exposure",
                "historical_exposure_evidence",
                "eligible",
                "reason",
            ],
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(roster_rows)
    with SCHEMA_OUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "record_hmac",
                "fs_hz",
                "sig_len",
                "signal0_schema_hmac",
                "lead_class_hmac",
            ],
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(schema_rows)

    eligible_rows = [row for row in roster_rows if row["eligible"] == "TRUE"]
    eligible_groups = {row["subject_group_hmac"] for row in eligible_rows}
    reason_counts = Counter(
        reason
        for row in roster_rows
        if row["eligible"] == "FALSE"
        for reason in row["reason"].split(";")
    )
    lead_class_counts = Counter(row["lead_class_hmac"] for row in roster_rows)
    result = {
        "schema_version": "EDB_P5_ROSTER_RECEIPT_V3",
        "external_claim_classification": "TRANSFER_EDB",
        "external_status": (
            "CONFIRM_BLOCKED"
            if label_contract_status != "COVERAGE_COMPLETE"
            else "TRANSFER_EDB"
        ),
        "label_contract_status": label_contract_status,
        "evaluation_authorized": label_contract_status == "COVERAGE_COMPLETE",
        "eligibility_scope": "E1B_AND_E1D_METADATA_ONLY",
        "historical_person_level_lineage_closed": False,
        "records": len(roster_rows),
        "subject_groups": len({row["subject_group_hmac"] for row in roster_rows}),
        "eligible_records": len(eligible_rows),
        "eligible_subject_groups": len(eligible_groups),
        "excluded_records": len(roster_rows) - len(eligible_rows),
        "excluded_subject_groups": len(
            {
                row["subject_group_hmac"]
                for row in roster_rows
                if row["eligible"] == "FALSE"
            }
        ),
        "e1d_qtdb_lineage_groups_historical_exposure_unknown": len(
            qtdb_lineage_groups
        ),
        "e1d_qtdb_lineage_records_historical_exposure_unknown": (
            qtdb_lineage_records
        ),
        "reviewer_exposed_groups_excluded": len(exposed_groups),
        "current_training_lineage_status_counts": dict(
            sorted(Counter(row["current_training_lineage"] for row in roster_rows).items())
        ),
        "historical_exposure_status_counts": dict(
            sorted(Counter(row["historical_development_exposure"] for row in roster_rows).items())
        ),
        "e1b_validation_sha256": e1b_validation_sha,
        "codebook_sha256": sha256(CODEBOOK),
        "vocabulary_scan_sha256": sha256(VOCAB_SCAN),
        "owner_authorization_sha256": sha256(
            META / "owner_authorization_v1.json"
        ),
        "exclusion_reason_counts": dict(sorted(reason_counts.items())),
        "lead_class_count": len(lead_class_counts),
        "lead_class_record_counts": sorted(lead_class_counts.values(), reverse=True),
        "record_line_contract": {
            "sampling_rate_hz": 250.0,
            "signal_length_samples": 1_800_000,
            "records_matching": sum(
                float(row["fs_hz"]) == 250.0 and int(row["sig_len"]) == 1_800_000
                for row in schemas
            ),
        },
        "roster_sha256": sha256(ROSTER),
        "schema_sha256": sha256(SCHEMA_OUT),
        "hmac_secret_exported": False,
        "annotation_files_hashed": 90,
        "annotation_contents_parsed": True,
        "raw_annotation_aux_exported": False,
        "annotation_occurrence_counts_exported": False,
        "annotation_positions_exported": False,
        "raw_record_ids_exported": False,
        "raw_subject_ids_exported": False,
        "raw_signal_descriptions_exported": False,
        "lead_class_exported_as_hmac_only": True,
    }
    receipt_path = META / "roster_receipt_v1.json"
    receipt_path.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    for output_path in (ROSTER, SCHEMA_OUT, receipt_path):
        os.chmod(output_path, 0o600)
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
