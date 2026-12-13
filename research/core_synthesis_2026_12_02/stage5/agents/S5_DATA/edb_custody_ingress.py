#!/usr/bin/env python3
"""Remote-only EDB ingress: exact WFDB files, header schema, annotation hashes.

This script intentionally never imports WFDB and never decodes .atr contents.
It downloads only RECORDS and the per-record .hea/.dat/.atr paths beneath the
fixed PhysioNet files URL. Header parsing reads only the record line and signal
definition lines; comment lines are skipped and never emitted.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import time
import urllib.request
from pathlib import Path

from edb_owner_authorization import require_owner_authorization


BASE_URL = "https://physionet.org/files/edb/1.0.0/"
ROOT = Path.home() / "core2612/S5_DATA/edb_custody"
RECORD_DIR = ROOT / "records"
META_DIR = ROOT / "metadata"
KEY_PATH = ROOT / "private/e1a_hmac.key"
USER_AGENT = "S5_DATA_E1A_metadata_custody/1.0"


def fetch(url: str, destination: Path) -> int:
    destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    part = destination.with_suffix(destination.suffix + ".part")
    offset = part.stat().st_size if part.exists() else 0
    headers = {"User-Agent": USER_AGENT}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=120) as response:
        status = getattr(response, "status", 200)
        if offset and status != 206:
            # The server did not honor Range; restart only our own partial file.
            offset = 0
        mode = "ab" if offset else "wb"
        with part.open(mode) as output:
            while True:
                block = response.read(1024 * 1024)
                if not block:
                    break
                output.write(block)
    os.replace(part, destination)
    return destination.stat().st_size


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_header_schema(record_id: str) -> dict[str, object]:
    """Read the record line and signal-0 schema line only."""
    path = RECORD_DIR / f"{record_id}.hea"
    with path.open("r", encoding="ascii", errors="strict") as handle:
        record_line = ""
        while not record_line:
            line = handle.readline()
            if not line:
                raise ValueError("missing WFDB record header line")
            if line.lstrip().startswith("#") or not line.strip():
                continue
            record_line = line.strip()
        tokens = record_line.split()
        if len(tokens) < 4:
            raise ValueError("invalid WFDB record header line")
        n_sig = int(tokens[1])
        fs = float(tokens[2].split("/")[0])
        sig_len = int(tokens[3])
        if n_sig < 1:
            raise ValueError("record has no signal 0")
        signal0_line = ""
        while not signal0_line:
            line = handle.readline()
            if not line:
                raise ValueError("missing WFDB signal 0 schema line")
            if line.lstrip().startswith("#") or not line.strip():
                continue
            signal0_line = line.strip()
    fields = signal0_line.split()
    if len(fields) < 2:
        raise ValueError("invalid WFDB signal 0 schema line")
    # Exclude the signal file path and data-derived initial-value/checksum
    # fields. Keep format/calibration fields and, when present, block size and
    # signal description. No other signal lines or trailing comments are read.
    schema_tokens = fields[1:5] + fields[7:]
    key = KEY_PATH.read_bytes()
    signal0_schema_hmac = hmac.new(
        key,
        b"edb-signal0-schema\x00" + " ".join(schema_tokens).encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    description_start = 8 if len(fields) > 8 and fields[7].isdigit() else 7
    lead_class = " ".join(fields[description_start:]).strip().casefold()
    if not lead_class:
        lead_class = "__NO_SIGNAL0_DESCRIPTION__"
    lead_class_hmac = hmac.new(
        key,
        b"edb-lead-class\x00" + lead_class.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    return {
        "record_id": record_id,
        "fs_hz": fs,
        "sig_len": sig_len,
        "signal0_schema_hmac": signal0_schema_hmac,
        "lead_class_hmac": lead_class_hmac,
    }


def main() -> None:
    require_owner_authorization(META_DIR)
    ROOT.mkdir(parents=True, exist_ok=True, mode=0o700)
    RECORD_DIR.mkdir(parents=True, exist_ok=True, mode=0o700)
    META_DIR.mkdir(parents=True, exist_ok=True, mode=0o700)
    records_path = META_DIR / "RECORDS"
    if not records_path.exists():
        fetch(BASE_URL + "RECORDS", records_path)
    records = [
        line.strip()
        for line in records_path.read_text(encoding="ascii").splitlines()
        if line.strip()
    ]
    if len(records) != 90 or any(not re.fullmatch(r"e[0-9]{4}", item) for item in records):
        raise SystemExit("RECORDS validation failed")

    annotation_hash_rows: list[dict[str, object]] = []
    file_count = 0
    total_bytes = 0
    for index, record_id in enumerate(records, start=1):
        for suffix in ("hea", "dat", "atr"):
            destination = RECORD_DIR / f"{record_id}.{suffix}"
            if not destination.exists():
                total_bytes += fetch(BASE_URL + f"{record_id}.{suffix}", destination)
            else:
                total_bytes += destination.stat().st_size
            file_count += 1
            if suffix == "atr":
                # Hash only. Do not call rdann, parse bytes, or inspect symbols.
                annotation_hash_rows.append(
                    {
                        "record_id": record_id,
                        "bytes": destination.stat().st_size,
                        "sha256": sha256(destination),
                    }
                )
        if index % 15 == 0:
            print(json.dumps({"records_completed": index, "records_total": len(records)}), flush=True)

    schemas = [read_header_schema(record_id) for record_id in records]
    schema_path = META_DIR / "header_schema_v1.json"
    schema_path.write_text(json.dumps(schemas, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    hash_path = META_DIR / "annotation_hashes.sha256.json"
    hash_path.write_text(
        json.dumps(annotation_hash_rows, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    receipt = {
        "status": "COMPLETE",
        "records": len(records),
        "wfdb_files": file_count,
        "total_file_bytes": total_bytes,
        "annotation_files_hashed_only": len(annotation_hash_rows),
        "annotation_hash_manifest_sha256": sha256(hash_path),
        "header_schema_manifest_sha256": sha256(schema_path),
        "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "annotation_contents_parsed": False,
        "header_comments_emitted": False,
    }
    (META_DIR / "ingress_receipt_v1.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(receipt, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
