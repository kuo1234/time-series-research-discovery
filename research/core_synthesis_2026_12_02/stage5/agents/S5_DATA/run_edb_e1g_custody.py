#!/usr/bin/env python3
"""Custody-only E1-G classification/count audit; never creates point labels."""
from __future__ import annotations

import csv
import hashlib
import hmac
import json
import os
from pathlib import Path
import sys

from edb_e1g_contract import (
    SCAN_SCOPE,
    audit_record,
    contract_status,
    has_new_normalized_style,
    load_e1g_codebook,
)
from edb_owner_authorization import require_owner_authorization
from wfdb_st_episode_labels import Annotation, Signature


ROOT = Path.home() / "core2612/S5_DATA/edb_custody"
META = ROOT / "metadata"
KEY_PATH = ROOT / "private/e1a_hmac.key"
RECORDS_PATH = META / "RECORDS"
ROSTER_PATH = META / "edb_p5_roster_v1.csv"
ROSTER_RECEIPT_PATH = META / "roster_receipt_v1.json"
SCAN_PATH = META / "edb_st_t_vocabulary_scan_v1.json"
CODEBOOK_PATH = META / "edb_e1g_codebook_v1.json"
E1G_RECEIPT_PATH = META / "edb_e1g_classification_receipt_v1.json"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def hmac_hex(key: bytes, domain: bytes, value: str) -> str:
    return hmac.new(key, domain + value.encode("utf-8"), hashlib.sha256).hexdigest()


def atomic_write_json(path: Path, value: object) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.chmod(temporary, 0o600)
    os.replace(temporary, path)
    os.chmod(path, 0o600)


def read_annotations(record_base: Path) -> list[Annotation]:
    vendor = ROOT / "private/vendor"
    if str(vendor) not in sys.path:
        sys.path.insert(0, str(vendor))
    import wfdb

    parsed = wfdb.rdann(str(record_base), "atr")
    return [
        Annotation(
            sample=int(sample),
            symbol=str(symbol),
            chan=int(channel),
            aux_note=None if aux is None else str(aux),
        )
        for sample, symbol, channel, aux in zip(
            parsed.sample,
            parsed.symbol,
            parsed.chan,
            parsed.aux_note,
            strict=True,
        )
    ]


def run_audit() -> dict[str, object]:
    owner = require_owner_authorization(META, require_p5_gate=False)
    if (ROOT / "unsealed_p5").exists():
        raise RuntimeError("unexpected unsealed output")

    scan_bytes = SCAN_PATH.read_bytes()
    scan = json.loads(scan_bytes.decode("utf-8"))
    if (
        scan.get("schema_version") != "EDB_ST_T_VOCABULARY_SCAN_V1"
        or scan.get("scope") != SCAN_SCOPE
        or not isinstance(scan.get("signatures"), list)
    ):
        raise RuntimeError("invalid E1-E vocabulary scan")

    codebook_value = json.loads(CODEBOOK_PATH.read_text(encoding="utf-8"))
    codebook = load_e1g_codebook(codebook_value)
    if (
        codebook.status != "PENDING"
        or codebook.source_vocabulary_scan_sha256 != sha256_bytes(scan_bytes)
    ):
        raise RuntimeError("E1-G vocabulary scan hash mismatch")

    scanned_signatures: set[Signature] = set()
    for row in scan["signatures"]:
        if (
            not isinstance(row, dict)
            or not isinstance(row.get("symbol"), str)
            or not isinstance(row.get("aux_style"), str)
            or not isinstance(row.get("channel"), int)
            or isinstance(row.get("channel"), bool)
        ):
            raise RuntimeError("invalid E1-E signature inventory")
        scanned_signatures.add(
            Signature(row["symbol"], row["aux_style"], row["channel"])
        )

    roster_receipt = json.loads(ROSTER_RECEIPT_PATH.read_text(encoding="utf-8"))
    roster_bytes = ROSTER_PATH.read_bytes()
    if roster_receipt.get("roster_sha256") != sha256_bytes(roster_bytes):
        raise RuntimeError("E1-E roster receipt hash mismatch")
    with ROSTER_PATH.open(newline="", encoding="utf-8") as handle:
        roster_rows = list(csv.DictReader(handle))
    if (
        len(roster_rows) != 90
        or roster_receipt.get("records") != 90
        or roster_receipt.get("eligible_records") != 89
        or roster_receipt.get("eligible_subject_groups") != 78
    ):
        raise RuntimeError("E1-E metadata roster inventory mismatch")
    roster_by_record = {
        row["record_hmac"]: row
        for row in roster_rows
    }
    if len(roster_by_record) != 90:
        raise RuntimeError("duplicate E1-E roster record")

    key = KEY_PATH.read_bytes()
    if len(key) < 32:
        raise RuntimeError("custody HMAC key invalid")
    records = [
        line.strip()
        for line in RECORDS_PATH.read_text(encoding="ascii").splitlines()
        if line.strip()
    ]
    if len(records) != 90 or len(set(records)) != 90:
        raise RuntimeError("custody record inventory mismatch")

    eligible_count = 0
    ambiguous_excluded = 0
    unpaired_excluded = 0
    effective_groups: set[str] = set()
    new_style = False
    seen_record_hmacs: set[str] = set()

    for record_id in records:
        record_hmac = "EDB-HMAC-SHA256:" + hmac_hex(
            key, b"edb-record\x00", record_id
        )
        roster_row = roster_by_record.get(record_hmac)
        if roster_row is None:
            raise RuntimeError("custody roster mapping mismatch")
        seen_record_hmacs.add(record_hmac)
        annotations = read_annotations(ROOT / "records" / record_id)
        new_style = has_new_normalized_style(
            annotations, scanned_signatures
        ) or new_style

        if roster_row["eligible"] != "TRUE":
            continue
        eligible_count += 1
        disposition = audit_record(annotations, codebook)
        if disposition == "AMBIGUOUS":
            ambiguous_excluded += 1
        elif disposition == "UNPAIRED":
            unpaired_excluded += 1
        else:
            effective_groups.add(roster_row["subject_group_hmac"])

    if seen_record_hmacs != set(roster_by_record) or eligible_count != 89:
        raise RuntimeError("custody/roster inventory mismatch")

    status = contract_status(
        qualified_records=eligible_count,
        ambiguous_excluded_records=ambiguous_excluded,
        unpaired_excluded_records=unpaired_excluded,
        effective_subject_groups=len(effective_groups),
        new_normalized_style_observed=new_style,
        codebook=codebook,
    )

    if status == "PASS":
        codebook_value["status"] = "FROZEN"
        atomic_write_json(CODEBOOK_PATH, codebook_value)
    final_codebook_sha = hashlib.sha256(CODEBOOK_PATH.read_bytes()).hexdigest()

    result = {
        "schema_version": "EDB_E1G_CLASSIFICATION_RECEIPT_V1",
        "label_contract": status,
        "label_contract_status": status,
        "ambiguous_excluded_records": ambiguous_excluded,
        "unpaired_excluded_records": unpaired_excluded,
        "effective_subject_groups": len(effective_groups),
        "new_normalized_style_observed": new_style,
        "codebook_sha256": final_codebook_sha,
        "vocabulary_scan_sha256": sha256_bytes(scan_bytes),
        "roster_sha256": sha256_bytes(roster_bytes),
        "p5_development_gate": owner["p5_development_gate"],
        "evaluation_authorized": False,
        "pointwise_labels_generated": False,
        "record_ids_exported": False,
        "event_counts_exported": False,
        "positions_exported": False,
        "raw_aux_exported": False,
    }
    atomic_write_json(E1G_RECEIPT_PATH, result)

    # Preserve the existing metadata-only roster totals while attaching the
    # record-level E1-G aggregate decision. P5 evaluation remains unauthorized.
    roster_receipt["label_contract"] = status
    roster_receipt["label_contract_status"] = status
    roster_receipt["external_status"] = (
        "TRANSFER_EDB" if status == "PASS" else "CONFIRM_BLOCKED"
    )
    roster_receipt["effective_subject_groups"] = len(effective_groups)
    roster_receipt["e1g_ambiguous_excluded_records"] = ambiguous_excluded
    roster_receipt["e1g_unpaired_excluded_records"] = unpaired_excluded
    roster_receipt["e1g_new_normalized_style_observed"] = new_style
    roster_receipt["e1g_codebook_sha256"] = final_codebook_sha
    roster_receipt["evaluation_authorized"] = False
    roster_receipt["p5_development_gate"] = owner["p5_development_gate"]
    atomic_write_json(ROSTER_RECEIPT_PATH, roster_receipt)

    return result


def main() -> None:
    try:
        result = run_audit()
    except Exception:
        raise SystemExit(
            "E1-G custody audit failed closed; no record-level details emitted"
        ) from None
    # These are the only data-dependent values printed.
    print(json.dumps({
        "label_contract": result["label_contract"],
        "ambiguous_excluded_records": result["ambiguous_excluded_records"],
        "unpaired_excluded_records": result["unpaired_excluded_records"],
        "effective_subject_groups": result["effective_subject_groups"],
        "new_normalized_style_observed": result[
            "new_normalized_style_observed"
        ],
        "codebook_sha256": result["codebook_sha256"],
    }, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
