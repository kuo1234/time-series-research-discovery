#!/usr/bin/env python3
"""Build a privacy-preserving EDB schema/HMAC manifest inside custody."""
from __future__ import annotations

import csv
import hashlib
import hmac
import json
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
    key = KEY.read_bytes()
    if len(key) < 32:
        raise SystemExit("custodian HMAC key is invalid")

    # Signal-0 schema tokens are HMACed at ingress and never emitted as text.
    signatures = [
        (float(row["fs_hz"]), int(row["sig_len"]), str(row["signal0_schema_hmac"]))
        for row in schemas
    ]
    counts = Counter(signatures)
    if not counts:
        raise SystemExit("no header schema")
    canonical, canonical_count = counts.most_common(1)[0]
    if len(counts) > 1 and canonical_count == sorted(counts.values())[-2]:
        raise SystemExit("header schema mode is tied; fail closed")
    if canonical[0] != 250.0 or canonical[1] != 1_800_000:
        raise SystemExit("modal header schema does not meet frozen EDB contract")

    roster_rows = []
    schema_rows = []
    for record_id in sorted(graph_by_id):
        g = graph_by_id[record_id]
        s = schema_by_id[record_id]
        current = (float(s["fs_hz"]), int(s["sig_len"]), str(s["signal0_schema_hmac"]))
        schema_ok = current == canonical
        record_hmac = hmac_hex(key, b"edb-record\x00", record_id)
        group_hmac = hmac_hex(key, b"edb-subject-group\x00", g["subject_group_id"])
        reasons = ["GATE2_LABEL_MAPPING_UNVERIFIED", "GATE5_CONTENT_RIGHTS_UNVERIFIED"]
        if not schema_ok:
            reasons.append("HEADER_SIGNAL0_SCHEMA_MISMATCH")
        # The logged search preview was a database-wide aggregate with no
        # record/subject identity. Do not inherit the older graph's unsupported
        # record-level exposure flag.
        roster_rows.append(
            {
                "record_id_hmac": "EDB-HMAC-SHA256:" + record_hmac,
                "subject_group_hmac": "EDB-HMAC-SHA256:" + group_hmac,
                "header_schema_match": "YES" if schema_ok else "NO",
                "eligibility": "INELIGIBLE",
                "reason": ";".join(reasons),
            }
        )
        schema_rows.append(
            {
                "record_id_hmac": "EDB-HMAC-SHA256:" + record_hmac,
                "fs_hz": float(s["fs_hz"]),
                "sig_len": int(s["sig_len"]),
                "signal0_schema_hmac": "EDB-HMAC-SHA256:" + str(s["signal0_schema_hmac"]),
                "matches_canonical_schema": "YES" if schema_ok else "NO",
            }
        )

    with ROSTER.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "record_id_hmac",
                "subject_group_hmac",
                "header_schema_match",
                "eligibility",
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
                "record_id_hmac",
                "fs_hz",
                "sig_len",
                "signal0_schema_hmac",
                "matches_canonical_schema",
            ],
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(schema_rows)

    schema_matching_groups = {
        row["subject_group_hmac"]
        for row in roster_rows
        if row["header_schema_match"] == "YES"
    }
    header_mismatch_dimensions = {
        "sampling_rate_records": sum(float(row["fs_hz"]) != canonical[0] for row in schemas),
        "signal_length_records": sum(int(row["sig_len"]) != canonical[1] for row in schemas),
        "signal0_schema_records": sum(
            str(row["signal0_schema_hmac"]) != canonical[2] for row in schemas
        ),
    }
    result = {
        "records": len(roster_rows),
        "subject_groups": len({row["subject_group_hmac"] for row in roster_rows}),
        "canonical_schema": {
            "fs_hz": canonical[0],
            "sig_len": canonical[1],
            "signal0_schema_hmac": "EDB-HMAC-SHA256:" + canonical[2],
        },
        "schema_classes": len(counts),
        "schema_class_record_counts": sorted(counts.values(), reverse=True),
        "schema_matching_records": sum(row["matches_canonical_schema"] == "YES" for row in schema_rows),
        "schema_matching_subject_groups": len(schema_matching_groups),
        "header_mismatch_dimensions": header_mismatch_dimensions,
        "eligible_records": 0,
        "eligible_subject_groups": 0,
        "reviewer_identified_subject_groups": 0,
        "ineligibility_reasons": ["GATE2_LABEL_MAPPING_UNVERIFIED", "GATE5_CONTENT_RIGHTS_UNVERIFIED"],
        "roster_sha256": sha256(ROSTER),
        "schema_sha256": sha256(SCHEMA_OUT),
        "hmac_secret_exported": False,
        "annotation_files_hashed_only": 90,
        "annotation_contents_parsed": False,
        "raw_record_ids_exported": False,
        "raw_subject_ids_exported": False,
        "raw_signal_descriptions_exported": False,
    }
    (META / "roster_receipt_v1.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
