#!/usr/bin/env python3
"""Release the third (Label) field of the pinned MCM archive after authorization."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("NUMBA_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import numpy as np


REMOTE_ROOT = Path.home() / "core2612/S4_DATA/confirm_v1"
AUDIT = REMOTE_ROOT / "audit"
SEALED = REMOTE_ROOT / "sealed"
VALUES = REMOTE_ROOT / "values"
OUTPUT = REMOTE_ROOT / "unsealed_mcm"
SERIES_MANIFEST = AUDIT / "confirm_series_label_free_v1_verified.csv"
DATA_MANIFEST = AUDIT / "confirm_data_manifest_v1_verified.json"
SERIES_MANIFEST_SHA256 = "f7b5a825553554dc4db8c40605f0efa48042aa76aab5ce944cc96887ab16a07d"
DATA_MANIFEST_SHA256 = "0539c7cd32c868c065a788ce07832bef7f3b8dc0c3a236e984d1be5c7a21497f"
MCM_ARCHIVE_SHA256 = "f5667d2c45f806929e8a179edb07d48e43d24794244f4c95e527f4fd42c31489"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def bundle_sha256(directory: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(item for item in directory.rglob("*") if item.is_file()):
        relative = path.relative_to(directory).as_posix().encode("utf-8")
        digest.update(relative)
        digest.update(b"\0")
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                digest.update(block)
    return digest.hexdigest()


def split_csv_line(line: bytes) -> list[bytes]:
    """Split one physical CSV row without interpreting any field values."""
    fields: list[bytes] = []
    start = 0
    quoted = False
    index = 0
    while index < len(line):
        byte = line[index]
        if byte == ord('"'):
            if quoted and index + 1 < len(line) and line[index + 1] == ord('"'):
                index += 2
                continue
            quoted = not quoted
        elif byte == ord(",") and not quoted:
            fields.append(line[start:index])
            start = index + 1
        index += 1
    if quoted:
        raise ValueError("malformed CSV quoting")
    fields.append(line[start:])
    return fields


def decode_csv_field(raw: bytes) -> str:
    value = raw.strip()
    if value.startswith(b'"'):
        if not value.endswith(b'"') or len(value) < 2:
            raise ValueError("malformed quoted CSV field")
        value = value[1:-1].replace(b'""', b'"')
    elif b'"' in value:
        raise ValueError("malformed CSV field")
    return value.decode("ascii").strip()


def extract_label_column(
    stream: io.BufferedReader | io.BytesIO,
    expected_length: int | None = None,
) -> np.ndarray:
    """Read only the third-column values; first two fields are structural only."""
    header = stream.readline()
    if not header:
        raise ValueError("empty MCM member")
    header_fields = split_csv_line(header.rstrip(b"\r\n"))
    if len(header_fields) != 3 or decode_csv_field(header_fields[2]).lower() != "label":
        raise ValueError("unexpected MCM label column")

    labels = np.empty(expected_length or 0, dtype=np.uint8) if expected_length else []
    count = 0
    for line in stream:
        if not line.strip():
            continue
        fields = split_csv_line(line.rstrip(b"\r\n"))
        if len(fields) != 3:
            raise ValueError("unexpected MCM row width")
        label_text = decode_csv_field(fields[2])
        try:
            label_number = float(label_text)
        except ValueError:
            raise ValueError("non-binary MCM label") from None
        if not math.isfinite(label_number) or label_number not in (0.0, 1.0):
            raise ValueError("non-binary MCM label")
        if expected_length is not None:
            if count >= expected_length:
                raise ValueError("MCM label length mismatch")
            labels[count] = int(label_number)
        else:
            labels.append(int(label_number))
        count += 1
    if expected_length is not None and count != expected_length:
        raise ValueError("MCM label length mismatch")
    return np.asarray(labels, dtype=np.uint8)


def verify_values_file(path: Path, expected_sha256: str, expected_length: int) -> None:
    if not path.is_file() or sha256_file(path) != expected_sha256:
        raise ValueError("released MCM value file hash mismatch")
    with path.open("rb") as stream:
        header = stream.readline()
        if header.rstrip(b"\r\n") != b"Timestamp\tValue":
            raise ValueError("unexpected released MCM value header")
        row_count = sum(1 for line in stream if line.strip())
    if row_count != expected_length:
        raise ValueError("released MCM value length mismatch")


def run_unseal(
    *,
    archive_path: Path,
    series_rows: list[dict[str, str]],
    values_root: Path,
    output_dir: Path,
    expected_archive_sha256: str | None = None,
    expected_series_count: int = 60,
    extra_input_hashes: dict[str, str] | None = None,
) -> tuple[int, str, dict[str, str]]:
    """Process an archive against its label-free source/value crosswalk."""
    if output_dir.exists():
        raise RuntimeError("output already exists")
    archive_hash = sha256_file(archive_path)
    if expected_archive_sha256 and archive_hash != expected_archive_sha256:
        raise RuntimeError("MCM archive hash mismatch")

    rows_by_source: dict[str, dict[str, str]] = {}
    for row in series_rows:
        if row.get("dataset") != "Microsoft Cloud Monitoring":
            continue
        source_path = row["source_path"]
        if source_path in rows_by_source:
            raise RuntimeError("duplicate MCM source path")
        rows_by_source[source_path] = row
    if len(rows_by_source) != expected_series_count:
        raise RuntimeError("unexpected MCM series inventory")

    temporary = Path(tempfile.mkdtemp(prefix=".unsealed-mcm-", dir=str(output_dir.parent)))
    try:
        label_dir = temporary / "labels"
        label_dir.mkdir()
        crosswalk_path = temporary / "mcm_domain_map.csv"
        input_hashes = {
            "mcm_archive": archive_hash,
            **(extra_input_hashes or {}),
        }
        seen: set[str] = set()
        with zipfile.ZipFile(archive_path) as archive, crosswalk_path.open(
            "w", encoding="utf-8", newline=""
        ) as map_stream:
            writer = csv.DictWriter(
                map_stream,
                fieldnames=(
                    "series_id",
                    "domain",
                    "group_id",
                    "source_path",
                    "values_path",
                    "label_npz",
                    "point_count",
                ),
            )
            writer.writeheader()
            members = {
                info.filename: info
                for info in archive.infolist()
                if not info.is_dir() and info.filename.lower().endswith(".csv")
            }
            if set(members) != set(rows_by_source):
                raise RuntimeError("MCM archive and audit crosswalk disagree")

            for source_path in sorted(rows_by_source):
                row = rows_by_source[source_path]
                info = members[source_path]
                labels = np.empty(int(row["length"]), dtype=np.uint8)
                source_digest = hashlib.sha256()
                with archive.open(info, "r") as source_stream:
                    # Hash the raw member while parsing only the Label field.
                    class HashingReader:
                        def __init__(self, wrapped: object) -> None:
                            self.wrapped = wrapped

                        def readline(self) -> bytes:
                            data = self.wrapped.readline()  # type: ignore[attr-defined]
                            source_digest.update(data)
                            return data

                        def __iter__(self) -> "HashingReader":
                            return self

                        def __next__(self) -> bytes:
                            data = self.wrapped.readline()  # type: ignore[attr-defined]
                            if not data:
                                raise StopIteration
                            source_digest.update(data)
                            return data

                    labels = extract_label_column(
                        HashingReader(source_stream), expected_length=int(row["length"])
                    )
                if source_digest.hexdigest() != row["source_file_sha256"]:
                    raise RuntimeError("MCM source member hash mismatch")

                values_path = values_root / row["values_path"]
                verify_values_file(
                    values_path,
                    row["values_file_sha256"],
                    int(row["length"]),
                )
                input_hashes[f"value:{row['values_path']}"] = row["values_file_sha256"]
                input_hashes[f"source:{source_path}"] = source_digest.hexdigest()

                domain = row.get("domain") or row["group_id"].removeprefix("MCM_DOMAIN::")
                series_digest = hashlib.sha256(row["series_id"].encode("utf-8")).hexdigest()[:16]
                label_relative = f"labels/{series_digest}.npz"
                np.savez_compressed(
                    temporary / label_relative,
                    label=labels,
                    series_id=np.asarray(row["series_id"]),
                    domain=np.asarray(domain),
                )
                writer.writerow({
                    "series_id": row["series_id"],
                    "domain": domain,
                    "group_id": row["group_id"],
                    "source_path": source_path,
                    "values_path": row["values_path"],
                    "label_npz": label_relative,
                    "point_count": len(labels),
                })
                seen.add(source_path)

        if seen != set(rows_by_source):
            raise RuntimeError("incomplete MCM label output")
        (temporary / "input_sha256.json").write_text(
            json.dumps(input_hashes, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        file_count = sum(1 for path in temporary.rglob("*") if path.is_file())
        output_hash = bundle_sha256(temporary)
        temporary.rename(output_dir)
        return file_count, output_hash, input_hashes
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def main() -> None:
    if OUTPUT.exists():
        raise RuntimeError("output already exists")
    for path, expected in (
        (SERIES_MANIFEST, SERIES_MANIFEST_SHA256),
        (DATA_MANIFEST, DATA_MANIFEST_SHA256),
    ):
        if not path.is_file() or sha256_file(path) != expected:
            raise RuntimeError("MCM audit input hash mismatch")

    manifest = json.loads(DATA_MANIFEST.read_text(encoding="utf-8"))
    mcm_source = manifest["sources"]["mcm"]
    archive_path = REMOTE_ROOT / mcm_source["sealed_archive_path"]
    if mcm_source["sealed_archive_sha256"] != MCM_ARCHIVE_SHA256:
        raise RuntimeError("MCM archive hash differs from frozen report")

    with SERIES_MANIFEST.open("r", encoding="utf-8", newline="") as stream:
        series_rows = list(csv.DictReader(stream))
    file_count, output_hash, _ = run_unseal(
        archive_path=archive_path,
        series_rows=series_rows,
        values_root=REMOTE_ROOT,
        output_dir=OUTPUT,
        expected_archive_sha256=MCM_ARCHIVE_SHA256,
        extra_input_hashes={
            "verified_series_manifest": SERIES_MANIFEST_SHA256,
            "verified_data_manifest": DATA_MANIFEST_SHA256,
        },
    )
    print(f"files={file_count} sha256={output_hash}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"MCM unseal failed ({type(exc).__name__}); no label details emitted", file=sys.stderr)
        raise SystemExit(2) from None
