#!/usr/bin/env python3
"""Remote-only CARE v6 download; archive contents are not opened here."""
from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.request
import zipfile
from pathlib import Path


RECORD_ID = 14854959
API_URL = f"https://zenodo.org/api/records/{RECORD_ID}"
ROOT = Path.home() / "core2612/S5_DATA/care_custody"
RAW = ROOT / "raw"
META = ROOT / "metadata"
USER_AGENT = "S5_DATA_E1A_metadata_custody/1.0"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    ROOT.mkdir(parents=True, exist_ok=True, mode=0o700)
    RAW.mkdir(parents=True, exist_ok=True, mode=0o700)
    META.mkdir(parents=True, exist_ok=True, mode=0o700)
    request = urllib.request.Request(API_URL, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        record = json.load(response)
    metadata = record.get("metadata", {})
    files = record.get("files", [])
    if record.get("id") != RECORD_ID or (metadata.get("license") or {}).get("id") != "cc-by-sa-4.0":
        raise SystemExit("Zenodo identity/license metadata check failed")
    if len(files) != 1 or not str(files[0].get("key", "")).lower().endswith(".zip"):
        raise SystemExit("unexpected CARE package layout")

    item = files[0]
    expected_size = int(item["size"])
    link = item.get("links", {}).get("self")
    if not link or expected_size <= 0:
        raise SystemExit("missing package link or size")
    archive = RAW / "care_v6_package.zip"
    part = RAW / "care_v6_package.zip.part"
    offset = part.stat().st_size if part.exists() else 0
    headers = {"User-Agent": USER_AGENT}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    req = urllib.request.Request(link, headers=headers)
    with urllib.request.urlopen(req, timeout=180) as response:
        status = getattr(response, "status", 200)
        if offset and status != 206:
            offset = 0
        mode = "ab" if offset else "wb"
        with part.open(mode) as output:
            copied = offset
            while True:
                block = response.read(4 * 1024 * 1024)
                if not block:
                    break
                output.write(block)
                copied += len(block)
                if copied and copied % (512 * 1024 * 1024) < len(block):
                    print(json.dumps({"downloaded_bytes": copied, "expected_bytes": expected_size}), flush=True)
    if part.stat().st_size != expected_size:
        raise SystemExit("downloaded package size does not match Zenodo metadata")
    os.replace(part, archive)
    # Read only the ZIP central directory; do not open/decompress members.
    with zipfile.ZipFile(archive) as package:
        member_count = len(package.infolist())
        uncompressed_bytes = sum(info.file_size for info in package.infolist())
    receipt = {
        "status": "COMPLETE",
        "zenodo_record_id": RECORD_ID,
        "license": "CC-BY-SA-4.0",
        "package_bytes": archive.stat().st_size,
        "package_sha256": sha256(archive),
        "zip_member_count": member_count,
        "zip_uncompressed_bytes": uncompressed_bytes,
        "archive_data_members_opened": False,
        "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (META / "ingress_receipt_v1.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(receipt, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
