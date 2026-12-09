#!/usr/bin/env python3
"""Build a privacy-preserving EDB schema/HMAC manifest inside custody."""
from __future__ import annotations

import csv
import hashlib
import hmac
import json
import re
from collections import Counter
from pathlib import Path


ROOT = Path.home() / "core2612/S5_DATA/edb_custody"
META = ROOT / "metadata"
GRAPH = ROOT / "inputs/edb_subject_graph_v1.csv"
KEY = ROOT / "private/e1a_hmac.key"
ROSTER = META / "edb_p5_roster_v1.csv"
SCHEMA_OUT = META / "edb_header_schema_public_v1.csv"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def hmac_hex(key: bytes, domain: bytes, value: str) -> str:
    return hmac.new(key, domain + value.encode("utf-8"), hashlib.sha256).hexdigest()


def main() -> None:
    schemas = json.loads((META / "header_schema_v1.json").read_text(encoding="utf-8"))
    with GRAPH.open(newline="", encoding="utf-8-sig") as handle:
        graph = list(csv.DictReader(handle))
    if len(schemas) != 90 or len(graph) != 90:
        raise SystemExit("unexpected EDB record count")
    schema_by_id = {str(row["record_id"]): row for row in schemas}
    graph_by_id = {row["record_id"]: row for row in graph}
    if set(schema_by_id) != set(graph_by_id):
        raise SystemExit("graph/header record IDs differ")
    if len({row["subject_group_id"] for row in graph}) != 79:
        raise SystemExit("EDB subject-group count differs from frozen graph")
    key = KEY.read_bytes()
    if len(key) < 32:
        raise SystemExit("custodian HMAC key is invalid")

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
    excluded_groups = qtdb_lineage_groups | exposed_groups
    excluded_records = sum(
        row["subject_group_id"] in excluded_groups for row in graph
    )
    if (
        len(qtdb_lineage_groups) != 30
        or qtdb_lineage_records != 38
        or len(exposed_groups) != 1
        or len(excluded_groups) != 31
        or excluded_records != 39
    ):
        raise SystemExit("E1-D concrete lineage/exposure exclusions differ from audit")

    roster_rows = []
    schema_rows = []
    for record_id in sorted(graph_by_id):
        g = graph_by_id[record_id]
        s = schema_by_id[record_id]
        record_hmac = hmac_hex(key, b"edb-record\x00", record_id)
        group_hmac = hmac_hex(key, b"edb-subject-group\x00", g["subject_group_id"])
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
        if g["subject_group_id"] in qtdb_lineage_groups:
            reasons.append("E1D_QTDB_SOURCE_LINEAGE_POSSIBLE_METHOD_SELECTION_OVERLAP")
        if g["subject_group_id"] in exposed_groups:
            reasons.append("REVIEWER_EXPOSED_LTSTDB_HEADER_GROUP")
        eligible = not reasons
        roster_rows.append(
            {
                "record_hmac": "EDB-HMAC-SHA256:" + record_hmac,
                "subject_group_hmac": "EDB-HMAC-SHA256:" + group_hmac,
                "lead_class_hmac": "EDB-HMAC-SHA256:" + lead_class_hmac,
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
    if len(eligible_rows) != 51 or len(eligible_groups) != 48:
        raise SystemExit("EDB roster counts differ from the E1-D concrete exclusions")
    reason_counts = Counter(
        reason
        for row in roster_rows
        if row["eligible"] == "FALSE"
        for reason in row["reason"].split(";")
    )
    lead_class_counts = Counter(row["lead_class_hmac"] for row in roster_rows)
    result = {
        "external_claim_classification": "TRANSFER_EDB",
        "historical_person_level_lineage_closed": False,
        "records": len(roster_rows),
        "subject_groups": len({row["subject_group_hmac"] for row in roster_rows}),
        "eligible_records": len(eligible_rows),
        "eligible_subject_groups": len(eligible_groups),
        "excluded_records": len(roster_rows) - len(eligible_rows),
        "excluded_subject_groups": len(excluded_groups),
        "e1d_qtdb_lineage_groups_excluded": len(qtdb_lineage_groups),
        "e1d_qtdb_lineage_records_excluded": qtdb_lineage_records,
        "reviewer_exposed_groups_excluded": len(exposed_groups),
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
        "annotation_files_hashed_only": 90,
        "annotation_contents_parsed": False,
        "raw_record_ids_exported": False,
        "raw_subject_ids_exported": False,
        "raw_signal_descriptions_exported": False,
        "lead_class_exported_as_hmac_only": True,
    }
    (META / "roster_receipt_v1.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
