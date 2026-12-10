#!/usr/bin/env python3
"""Build the metadata-only, model-readable S7-EDB roster and its receipt.

The input is a custodian-side export containing opaque HMACs and metadata only.
It must not contain raw EDB IDs, labels, parser outcomes, or label-contract
diagnostics.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping


HERE = Path(__file__).resolve().parent
ROSTER_SCHEMA = "S7_EDB_MODEL_METADATA_ROSTER_V1"
RECEIPT_SCHEMA = "S7_EDB_ROSTER_RECEIPT_V1"
EXPECTED_RECORDS = 89
EXPECTED_GROUPS = 78
EXPECTED_LENGTH = 1_800_000
EXPECTED_FS_HZ = 250.0
SEGMENT_LENGTH = 40_000
SEGMENTS_PER_RECORD = 45
TOKEN_RE = re.compile(r"EDB-HMAC-SHA256:[0-9a-f]{64}\Z")

MODEL_FIELDS = (
    "record_token",
    "subject_group_token",
    "metadata_qualified",
    "signal_index",
    "sampling_hz",
    "record_length_samples",
    "segment_length_samples",
    "segment_count",
    "selection_lineage_status",
    "historical_development_exposure",
)
INPUT_FIELDS = {
    "record_token",
    "subject_group_token",
    "metadata_qualified",
    "signal_index",
    "sampling_hz",
    "record_length_samples",
    "selection_lineage_status",
    "historical_development_exposure",
}


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_custodian_payload(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    if payload.get("schema_version") != "S7_EDB_CUSTODIAN_ROSTER_EXPORT_V1":
        raise ValueError("unsupported custodian roster export")
    if set(payload) != {
        "schema_version",
        "source_sha256",
        "metadata_qualified_records",
        "metadata_qualified_groups",
        "records",
        "selection_pool_lineage_assessment",
    }:
        raise ValueError("custodian export has unexpected or non-metadata fields")
    if payload.get("metadata_qualified_records") != EXPECTED_RECORDS:
        raise ValueError("custodian export must contain 89 metadata-qualified records")
    if payload.get("metadata_qualified_groups") != EXPECTED_GROUPS:
        raise ValueError("custodian export metadata group count mismatch")
    if payload.get("selection_pool_lineage_assessment") != {
        "selection_pool_edb_derived_content": "UNKNOWN",
        "known_qtdb_derived_members_retained": 0,
        "unresolved_ltstdbs_members_retained": 6,
        "unresolved_tsb_ltdb_members_retained": 1,
    }:
        raise ValueError("selection-pool lineage assessment differs from metadata evidence")
    source_sha = payload.get("source_sha256")
    if not isinstance(source_sha, dict) or any(
        not isinstance(name, str)
        or not isinstance(digest, str)
        or not re.fullmatch(r"[0-9a-f]{64}", digest)
        for name, digest in source_sha.items()
    ):
        raise ValueError("custodian source hashes are malformed")

    rows = payload.get("records")
    if not isinstance(rows, list) or len(rows) != EXPECTED_RECORDS:
        raise ValueError("custodian export record list is malformed")
    seen_records: set[str] = set()
    seen_groups: set[str] = set()
    normalized: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict) or set(row) != INPUT_FIELDS:
            raise ValueError("custodian record contains unexpected or non-metadata fields")
        record_token = row["record_token"]
        group_token = row["subject_group_token"]
        if not isinstance(record_token, str) or not TOKEN_RE.fullmatch(record_token):
            raise ValueError("invalid opaque record token")
        if not isinstance(group_token, str) or not TOKEN_RE.fullmatch(group_token):
            raise ValueError("invalid opaque subject-group token")
        if record_token in seen_records:
            raise ValueError("duplicate record token")
        seen_records.add(record_token)
        seen_groups.add(group_token)
        if row["metadata_qualified"] is not True:
            raise ValueError("roster contains a non-qualified record")
        if row["signal_index"] != 0:
            raise ValueError("roster signal index must be zero")
        if float(row["sampling_hz"]) != EXPECTED_FS_HZ:
            raise ValueError("roster sample-rate metadata mismatch")
        if int(row["record_length_samples"]) != EXPECTED_LENGTH:
            raise ValueError("roster length metadata mismatch")
        if row["selection_lineage_status"] != "UNKNOWN":
            raise ValueError("selection-lineage status must remain UNKNOWN")
        if row["historical_development_exposure"] not in {"UNKNOWN", "EXPOSED"}:
            raise ValueError("invalid historical exposure status")
        normalized.append(
            {
                "record_token": record_token,
                "subject_group_token": group_token,
                "metadata_qualified": True,
                "signal_index": 0,
                "sampling_hz": EXPECTED_FS_HZ,
                "record_length_samples": EXPECTED_LENGTH,
                "segment_length_samples": SEGMENT_LENGTH,
                "segment_count": SEGMENTS_PER_RECORD,
                "selection_lineage_status": "UNKNOWN",
                "historical_development_exposure": row[
                    "historical_development_exposure"
                ],
            }
        )
    if len(seen_groups) != EXPECTED_GROUPS:
        raise ValueError("roster subject-group count mismatch")
    return sorted(normalized, key=lambda row: row["record_token"])


def roster_csv_bytes(rows: Iterable[Mapping[str, Any]]) -> bytes:
    from io import StringIO

    buffer = StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=MODEL_FIELDS, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    return buffer.getvalue().encode("utf-8")


def build_roster_artifacts(
    payload: Mapping[str, Any],
    *,
    input_filename: str,
    prereg_sha256: str,
    p5_exclusion_sha256: str,
    groups_manifest_sha256: str,
    dev_manifest_sha256: str,
    exposure_graph_sha256: str,
    exposure_status_sha256: str,
) -> tuple[bytes, dict[str, Any]]:
    rows = _validate_custodian_payload(payload)
    source_hashes = {
        "custodian_export": dict(payload["source_sha256"]),
        "stage7_preregistration_sha256": prereg_sha256,
        "p5_lineage_exclusion_manifest_sha256": p5_exclusion_sha256,
        "stage4_groups_manifest_sha256": groups_manifest_sha256,
        "stage4_dev_manifest_sha256": dev_manifest_sha256,
    }
    for name, digest in (
        ("preregistration", prereg_sha256),
        ("P5 exclusion", p5_exclusion_sha256),
        ("groups manifest", groups_manifest_sha256),
        ("DEV manifest", dev_manifest_sha256),
        ("exposure graph", exposure_graph_sha256),
        ("exposure status", exposure_status_sha256),
    ):
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(f"invalid {name} hash")
    source_hashes["stage5_exposure_graph_sha256"] = exposure_graph_sha256
    source_hashes["stage5_exposure_status_sha256"] = exposure_status_sha256
    roster_bytes = roster_csv_bytes(rows)
    receipt = {
        "schema_version": RECEIPT_SCHEMA,
        "roster_schema_version": ROSTER_SCHEMA,
        "input_export": input_filename,
        "input_export_sha256": sha256_bytes(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ),
        "model_roster_sha256": sha256_bytes(roster_bytes),
        "builder_sha256": sha256_file(Path(__file__)),
        "source_sha256": source_hashes,
        "metadata_qualified_records": len(rows),
        "metadata_qualified_subject_groups": len(
            {row["subject_group_token"] for row in rows}
        ),
        "sampling_hz": EXPECTED_FS_HZ,
        "record_length_samples": EXPECTED_LENGTH,
        "signal_index": 0,
        "segment_length_samples": SEGMENT_LENGTH,
        "segments_per_record": SEGMENTS_PER_RECORD,
        "selection_lineage_status": "UNKNOWN",
        "selection_pool_lineage_status": "UNKNOWN",
        "selection_pool_lineage_assessment": dict(
            payload["selection_pool_lineage_assessment"]
        ),
        "selection_pool_edb_derived_content_basis": (
            "Known QTDB-derived members are excluded; six LTSTDB-stem UCR "
            "members and one TSB-LTDB-family member remain in the 589 pool, "
            "and their record-level EDB crosswalk is unresolved."
        ),
        "historical_development_exposure_counts": {
            status: sum(
                row["historical_development_exposure"] == status for row in rows
            )
            for status in ("EXPOSED", "UNKNOWN")
        },
        "contains_label_contract_fields": False,
        "contains_label_valid_record_list": False,
        "created_at_utc": datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z"),
    }
    return roster_bytes, receipt


def _write_new(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    fd = os.open(path, flags, 0o644)
    with os.fdopen(fd, "wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--custodian-export", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=HERE)
    parser.add_argument(
        "--prereg-sha256",
        required=True,
        help="SHA-256 of PREREG_S7_EDB.md",
    )
    parser.add_argument("--p5-exclusion-sha256", required=True)
    parser.add_argument("--groups-manifest-sha256", required=True)
    parser.add_argument("--dev-manifest-sha256", required=True)
    parser.add_argument("--exposure-graph-sha256", required=True)
    parser.add_argument("--exposure-status-sha256", required=True)
    args = parser.parse_args()
    payload = json.loads(args.custodian_export.read_text(encoding="utf-8"))
    roster_bytes, receipt = build_roster_artifacts(
        payload,
        input_filename=args.custodian_export.name,
        prereg_sha256=args.prereg_sha256,
        p5_exclusion_sha256=args.p5_exclusion_sha256,
        groups_manifest_sha256=args.groups_manifest_sha256,
        dev_manifest_sha256=args.dev_manifest_sha256,
        exposure_graph_sha256=args.exposure_graph_sha256,
        exposure_status_sha256=args.exposure_status_sha256,
    )
    roster_path = args.output_dir / "s7_edb_model_metadata_roster_v1.csv"
    receipt_path = args.output_dir / "s7_edb_model_metadata_roster_receipt_v1.json"
    _write_new(roster_path, roster_bytes)
    try:
        _write_new(
            receipt_path,
            (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode("utf-8"),
        )
    except Exception:
        # The successfully-created roster is intentionally preserved; do not
        # silently replace it or attempt to roll back user-visible artifacts.
        raise
    print(
        json.dumps(
            {
                "roster": str(roster_path),
                "receipt": str(receipt_path),
                "metadata_qualified_records": receipt["metadata_qualified_records"],
                "selection_pool_edb_derived_content": receipt[
                    "selection_pool_edb_derived_content"
                ],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
