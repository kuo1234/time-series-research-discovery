#!/usr/bin/env python3
"""Download public INCART files without parsing annotation contents."""
from __future__ import annotations

import csv
import hashlib
import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path


ROOT = Path.home() / "core2612/S4_DATA/confirm_incart_v1"
BASE = "https://physionet.org/files/incartdb/1.0.0"
USER_AGENT = "Stage4-S4_DATA-public-dataset-acquisition/1.0"
RECORD_RE = re.compile(rb"\bI\d{2}\b")
PATIENT_RE = re.compile(r"^\s*patient\s+(\d+)\s*$", re.IGNORECASE)
RECORD_LINE_RE = re.compile(r"^(?:I\d{2}\s*)+$")


def fetch_bytes(url: str) -> bytes:
    for attempt in range(5):
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return response.read()
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError):
            if attempt == 4:
                raise
            time.sleep(min(2**attempt, 16))
    raise RuntimeError("Public metadata request failed")


def fetch_file(url: str, destination: Path) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if not destination.is_file() or destination.stat().st_size == 0:
            raise RuntimeError("Existing download is not a nonempty regular file")
        digest = hashlib.sha256()
        with destination.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()
    temporary = destination.with_name(destination.name + ".partial")
    if temporary.exists():
        raise RuntimeError("Partial download exists; refusing to overwrite it")
    try:
        for attempt in range(5):
            digest = hashlib.sha256()
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            try:
                with urllib.request.urlopen(request, timeout=120) as response:
                    with temporary.open("xb") as output:
                        while True:
                            block = response.read(1024 * 1024)
                            if not block:
                                break
                            output.write(block)
                            digest.update(block)
                if temporary.stat().st_size == 0:
                    raise RuntimeError("Downloaded file is empty")
                temporary.replace(destination)
                return digest.hexdigest()
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError):
                temporary.unlink(missing_ok=True)
                if attempt == 4:
                    raise
                time.sleep(min(2**attempt, 16))
            except Exception:
                temporary.unlink(missing_ok=True)
                raise
    except Exception:
        raise
    raise RuntimeError("Public file request failed")


def write_or_verify(path: Path, text: str) -> None:
    if path.exists():
        if path.read_text(encoding="utf-8") != text:
            raise RuntimeError("Existing acquisition manifest differs; refusing to overwrite")
        return
    path.write_text(text, encoding="utf-8")


def record_patient_map() -> dict[str, int]:
    # Parse only the record-to-patient tokens. Other metadata lines are ignored.
    content = fetch_bytes(f"{BASE}/files-patients-diagnoses.txt?download")
    result: dict[str, int] = {}
    current_patient: int | None = None
    for raw_line in content.splitlines():
        line = raw_line.decode("utf-8", errors="ignore").strip()
        patient_match = PATIENT_RE.match(line)
        if patient_match:
            current_patient = int(patient_match.group(1))
            continue
        if current_patient is None or not RECORD_LINE_RE.fullmatch(line):
            continue
        for record in line.split():
            result[record] = current_patient
    return result


def official_records() -> list[str]:
    content = fetch_bytes(f"{BASE}/RECORDS?download")
    records = sorted({item.decode("ascii") for item in RECORD_RE.findall(content)})
    if len(records) != 75:
        raise RuntimeError("Unexpected public INCART record-list size")
    return records


def main() -> None:
    root = ROOT
    records = official_records()
    patient_map = record_patient_map()
    if set(records) != set(patient_map) or len(set(patient_map.values())) != 32:
        raise RuntimeError("Official record-to-patient metadata failed consistency checks")

    raw = root / "raw"
    annotations = root / "sealed/annotations"
    metadata = root / "metadata"
    raw.mkdir(parents=True, exist_ok=True)
    annotations.mkdir(parents=True, exist_ok=True)
    metadata.mkdir(parents=True, exist_ok=True)

    patient_map_path = metadata / "patient_map.csv"
    if patient_map_path.exists():
        with patient_map_path.open("r", encoding="utf-8", newline="") as stream:
            existing_map = {
                row["record_id"]: int(row["patient_id"])
                for row in csv.DictReader(stream)
            }
        if existing_map != patient_map:
            raise RuntimeError("Existing patient map differs; refusing to overwrite")
    else:
        with patient_map_path.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["record_id", "patient_id"])
            writer.writerows((record, patient_map[record]) for record in records)

    raw_hashes: list[str] = []
    annotation_hashes: list[str] = []
    for record in records:
        for suffix in ("hea", "dat"):
            digest = fetch_file(
                f"{BASE}/{record}.{suffix}?download",
                raw / f"{record}.{suffix}",
            )
            raw_hashes.append(f"{digest}  {record}.{suffix}")
        digest = fetch_file(
            f"{BASE}/{record}.atr?download",
            annotations / f"{record}.atr",
        )
        annotation_hashes.append(f"{digest}  {record}.atr")

    write_or_verify(raw / "file_hashes.sha256", "\n".join(raw_hashes) + "\n")
    write_or_verify(
        root / "sealed/annotation_hashes.sha256",
        "\n".join(annotation_hashes) + "\n",
    )
    manifest = {
        "source": "PhysioNet incartdb",
        "version": "1.0.0",
        "records_from_official_RECORDS": len(records),
        "patient_groups_from_official_mapping": len(set(patient_map.values())),
        "raw_files": len(raw_hashes),
        "annotation_hashes_written_to_sealed": len(annotation_hashes),
        "annotation_contents_parsed": False,
    }
    write_or_verify(
        metadata / "acquisition_manifest.json",
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
    )
    print(json.dumps(manifest, sort_keys=True))


if __name__ == "__main__":
    main()
