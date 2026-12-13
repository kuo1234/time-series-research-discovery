#!/usr/bin/env python3
"""Schema-only CARE audit inside custody; never reads table rows after header."""
from __future__ import annotations

import csv
import hashlib
import hmac
import json
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path.home() / "core2612/S5_DATA/care_custody"
ARCHIVE = ROOT / "raw/care_v6_package.zip"
META = ROOT / "metadata"
KEY = ROOT / "private/e1a_hmac.key"
MAX_HEADER_BYTES = 128 * 1024

IDENTITY_OR_TIME = re.compile(
    r"(^|[^a-z])(id|uuid|asset|turbine|device|farm|site|plant|time|date|timestamp|"
    r"status|state|fault|event|label|class|anomal|normal|condition|target)([^a-z]|$)",
    re.I,
)
LABEL_OR_EVENT = re.compile(r"status|state|fault|event|label|class|anomal|normal|condition|target", re.I)
TIME_FIELD = re.compile(r"timestamp|datetime|date|time", re.I)
ENTITY_FIELD = re.compile(r"(^|[^a-z])(asset|turbine|device|farm|site|plant|unit|equipment)([^a-z]|$)", re.I)
TABULAR_SUFFIXES = {".csv", ".tsv"}


def hmac_hex(key: bytes, value: bytes) -> str:
    return hmac.new(key, b"care-schema\x00" + value, hashlib.sha256).hexdigest()


def parse_header(raw: bytes, suffix: str) -> list[str]:
    text = raw.decode("utf-8-sig", errors="strict").rstrip("\r\n")
    if not text:
        return []
    delimiter = "\t" if suffix == ".tsv" else ","
    # Only the header line is passed to csv.reader; no subsequent row is read.
    return next(csv.reader([text], delimiter=delimiter))


def main() -> None:
    if not ARCHIVE.is_file() or not KEY.is_file():
        raise SystemExit("CARE package or custodian key is missing")
    key = KEY.read_bytes()
    if len(key) < 32:
        raise SystemExit("custodian HMAC key is invalid")

    with zipfile.ZipFile(ARCHIVE) as package:
        members = [item for item in package.infolist() if not item.is_dir()]
        extensions = Counter(Path(item.filename).suffix.lower() or "[none]" for item in members)
        total_uncompressed = sum(item.file_size for item in members)
        schemas: dict[tuple[str, ...], int] = defaultdict(int)
        schema_flags: dict[tuple[str, ...], dict[str, object]] = {}
        unreadable = 0
        header_bytes_read = 0
        tabular_count = 0
        for item in members:
            suffix = Path(item.filename).suffix.lower()
            if suffix not in TABULAR_SUFFIXES:
                continue
            tabular_count += 1
            with package.open(item, "r") as stream:
                raw = stream.readline(MAX_HEADER_BYTES + 1)
            if len(raw) > MAX_HEADER_BYTES:
                unreadable += 1
                continue
            header_bytes_read += len(raw)
            try:
                columns = [column.strip() for column in parse_header(raw, suffix)]
            except (UnicodeDecodeError, csv.Error):
                unreadable += 1
                continue
            # Do not treat a first data row as schema. Only accept a table
            # header with a recognizable time field and alphabetic field names;
            # otherwise retain an unsupported-header count and discard it.
            if (
                not any(TIME_FIELD.search(column) for column in columns)
                or not all(re.search(r"[A-Za-z]", column) for column in columns if column)
            ):
                unreadable += 1
                continue
            normalized = tuple(column.casefold() for column in columns if column)
            if not normalized:
                unreadable += 1
                continue
            schemas[normalized] += 1
            label_fields = [column for column in columns if LABEL_OR_EVENT.search(column)]
            time_fields = [column for column in columns if TIME_FIELD.search(column)]
            entity_fields = [column for column in columns if ENTITY_FIELD.search(column)]
            channel_fields = [column for column in columns if not IDENTITY_OR_TIME.search(column)]
            schema_flags[normalized] = {
                "column_count": len(columns),
                "label_or_event_field_count": len(label_fields),
                "timestamp_field_count": len(time_fields),
                "entity_or_farm_field_count": len(entity_fields),
                "candidate_measurement_field_count": len(channel_fields),
                # Field names only; values and all later rows remain unread.
                "candidate_measurement_field_names": channel_fields,
            }

    if not schemas:
        raise SystemExit("no CSV/TSV schema could be read")
    candidate_field_sets = [
        {
            field.casefold()
            for field in flags["candidate_measurement_field_names"]
        }
        for flags in schema_flags.values()
    ]
    common_candidate_fields = (
        set.intersection(*candidate_field_sets) if candidate_field_sets else set()
    )
    schema_rows = []
    for columns, count in sorted(schemas.items(), key=lambda item: (-item[1], len(item[0]))):
        flags = schema_flags[columns]
        signature = "\n".join(columns).encode("utf-8")
        schema_rows.append(
            {
                "schema_hmac": "CARE-HMAC-SHA256:" + hmac_hex(key, signature),
                "table_count": count,
                **flags,
            }
        )

    report = {
        "status": "SCHEMA_ONLY_COMPLETE",
        "archive_members": len(members),
        "extension_counts": dict(sorted(extensions.items())),
        "uncompressed_bytes_from_central_directory": total_uncompressed,
        "tabular_members": tabular_count,
        "csv_tsv_header_lines_read": tabular_count - unreadable,
        "header_bytes_read": header_bytes_read,
        "table_rows_read": 0,
        "common_candidate_measurement_field_count_across_schema_classes": len(common_candidate_fields),
        "schema_classes": schema_rows,
        "unreadable_or_oversized_headers": unreadable,
        "archive_member_names_exported": False,
        "archive_data_rows_opened": False,
        "label_values_or_event_positions_read": False,
        "asset_roster_or_hmac_manifest_created": False,
        "limitation": (
            "No table body, label value, event position, source ID, or member path was read. "
            "This structural pass does not establish farm/source lineage or unit independence."
        ),
    }
    META.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = META / "schema_audit_v1.json"
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": report["status"],
                "archive_members": report["archive_members"],
                "extension_counts": report["extension_counts"],
                "tabular_members": report["tabular_members"],
                "schema_classes": [
                    {key: row[key] for key in ("schema_hmac", "table_count", "column_count", "label_or_event_field_count", "timestamp_field_count", "entity_or_farm_field_count", "candidate_measurement_field_count")}
                    for row in schema_rows
                ],
                "common_candidate_measurement_field_count_across_schema_classes": len(common_candidate_fields),
                "table_rows_read": 0,
                "report_hmac": hmac_hex(key, path.read_bytes()),
                "label_values_or_event_positions_read": False,
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
