#!/usr/bin/env python3
"""Custody-side EDB signal segment exporter.

Signal access is restricted to WFDB headers and ``.dat`` signal files. The
program has no annotation-reading path and never calls ``rdann``. It is prepared
for the later authorized export but is not run as part of tool preparation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np


SAMPLE_RATE_HZ = 250.0
RECORD_LENGTH = 1_800_000
SEGMENT_LENGTH = 40_000
SEGMENT_COUNT = 45
TOKEN_RE = re.compile(r"EDB-HMAC-SHA256:([0-9a-f]{64})\Z")
RECEIPT_SCHEMA = "S7_EDB_SIGNAL_EXPORT_RECEIPT_V1"
_ACTIVE_OPEN_CAPTURE: dict[str, Any] | None = None
_OPEN_AUDIT_INSTALLED = False


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _runtime_open_hook(event: str, args: tuple[Any, ...]) -> None:
    capture = _ACTIVE_OPEN_CAPTURE
    if capture is None or event != "open" or not args:
        return
    raw_path = args[0]
    if not isinstance(raw_path, (str, bytes, os.PathLike)):
        return
    try:
        input_path = Path(os.fsdecode(raw_path))
    except (OSError, TypeError, ValueError):
        return
    if input_path.suffix.lower() == ".atr":
        capture["annotation_open_attempts"] += 1
        raise PermissionError("runtime custody guard denies WFDB annotation access")
    try:
        path = input_path.resolve()
        path.relative_to(capture["records_root"])
    except (OSError, TypeError, ValueError):
        return
    suffix = path.suffix.lower()
    if suffix not in {".hea", ".dat"}:
        return
    mode = args[1] if len(args) > 1 else None
    flags = args[2] if len(args) > 2 and isinstance(args[2], int) else 0
    if isinstance(mode, str) and any(char in mode for char in "wax+"):
        return
    if flags and flags & os.O_ACCMODE != os.O_RDONLY:
        return
    capture["opened_paths"].add(path)


def _begin_runtime_open_audit(records_root: Path) -> dict[str, Any]:
    global _ACTIVE_OPEN_CAPTURE, _OPEN_AUDIT_INSTALLED
    if _ACTIVE_OPEN_CAPTURE is not None:
        raise RuntimeError("another signal-export open audit is already active")
    if not _OPEN_AUDIT_INSTALLED:
        sys.addaudithook(_runtime_open_hook)
        _OPEN_AUDIT_INSTALLED = True
    capture = {
        "records_root": records_root.resolve(),
        "opened_paths": set(),
        "annotation_open_attempts": 0,
    }
    _ACTIVE_OPEN_CAPTURE = capture
    return capture


def _end_runtime_open_audit() -> None:
    global _ACTIVE_OPEN_CAPTURE
    _ACTIVE_OPEN_CAPTURE = None


def _runtime_open_evidence(
    capture: Mapping[str, Any],
    *,
    token_by_path: Mapping[Path, str],
    expected_headers: set[Path],
) -> dict[str, Any]:
    opened_paths = set(capture["opened_paths"])
    if not expected_headers.issubset(opened_paths):
        raise RuntimeError("runtime open audit did not observe every WFDB header")
    if capture["annotation_open_attempts"]:
        raise RuntimeError("runtime open audit observed an annotation access attempt")
    if not opened_paths.issubset(set(token_by_path)):
        raise RuntimeError("runtime open audit observed an unlisted custody signal path")
    files = []
    for path in sorted(opened_paths, key=lambda item: (token_by_path[item], item.suffix)):
        files.append(
            {
                "record_token": token_by_path[path],
                "extension": path.suffix.lower(),
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
            }
        )
    return {
        "capture_status": "RUNTIME_OPEN_AUDIT_COMPLETE",
        "mechanism": "python.audit.open",
        "annotation_open_attempt_count": 0,
        "opened_source_files": files,
        "opened_source_file_count": len(files),
    }


def token_filename(token: str) -> str:
    match = TOKEN_RE.fullmatch(token)
    if match is None:
        raise ValueError("invalid opaque record token")
    return match.group(1)


def segment_signal(signal: np.ndarray) -> list[np.ndarray]:
    values = np.asarray(signal)
    if values.ndim == 2 and values.shape[1] == 1:
        values = values[:, 0]
    if values.ndim != 1 or len(values) != RECORD_LENGTH:
        raise ValueError("signal must be the complete 1,800,000-point vector")
    if not np.isfinite(values).all():
        raise ValueError("signal contains non-finite values")
    pieces = [
        values[start : start + SEGMENT_LENGTH]
        for start in range(0, RECORD_LENGTH, SEGMENT_LENGTH)
    ]
    if len(pieces) != SEGMENT_COUNT or any(
        len(piece) != SEGMENT_LENGTH for piece in pieces
    ):
        raise AssertionError("segment geometry mismatch")
    return pieces


def _header_dat_files(header_path: Path) -> tuple[float, int, int, list[Path]]:
    """Read only the WFDB header and verify every signal file is a local .dat."""
    if header_path.suffix.lower() != ".hea" or not header_path.is_file():
        raise ValueError("record must have a .hea header")
    lines = header_path.read_text(encoding="ascii").splitlines()
    if not lines:
        raise ValueError("empty WFDB header")
    header = lines[0].split()
    if (
        len(header) < 4
        or header[0] != header_path.stem
        or "/" in header[0]
        or "+" in header[0]
    ):
        raise ValueError("malformed WFDB header line")
    try:
        signal_count = int(header[1])
        sampling_hz = float(header[2].split("/")[0])
        record_length = int(header[3])
    except (TypeError, ValueError) as exc:
        raise ValueError("invalid WFDB signal count, rate, or length") from exc
    if signal_count < 1 or len(lines) < signal_count + 1:
        raise ValueError("header has no signal specification lines")

    data_files: list[Path] = []
    for line in lines[1 : signal_count + 1]:
        fields = line.split()
        if not fields:
            raise ValueError("empty WFDB signal specification")
        filename = Path(fields[0])
        if (
            filename.is_absolute()
            or filename.name != fields[0]
            or filename.suffix.lower() != ".dat"
        ):
            raise ValueError("signal data must be a local .dat file")
        data_path = header_path.parent / filename
        if not data_path.is_file():
            raise FileNotFoundError("WFDB .dat signal file is missing")
        data_files.append(data_path)
    return sampling_hz, record_length, signal_count, data_files


def _write_npy(path: Path, values: np.ndarray) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        np.save(stream, values, allow_pickle=False)
        stream.flush()
        os.fsync(stream.fileno())
    return path.stat().st_size


def export_one_record(
    *,
    record_base: Path,
    record_token: str,
    output_dir: Path,
    wfdb_module: Any | None = None,
) -> list[dict[str, Any]]:
    """Export signal 0 into 45 exact segments; never opens annotation files."""
    digest = token_filename(record_token)
    header_path = record_base.with_suffix(".hea")
    sampling_hz, record_length, signal_count, _ = _header_dat_files(header_path)
    if sampling_hz != SAMPLE_RATE_HZ or record_length != RECORD_LENGTH:
        raise ValueError("record does not meet the frozen signal metadata contract")
    if wfdb_module is None:
        import wfdb as wfdb_module

    # rdrecord reads the .hea plus the referenced signal .dat file(s); it does
    # not read WFDB annotation files. Only channel zero is requested.
    record = wfdb_module.rdrecord(
        str(record_base),
        channels=[0],
        physical=True,
        return_res=64,
    )
    if (
        float(record.fs) != SAMPLE_RATE_HZ
        or int(record.sig_len) != RECORD_LENGTH
        or int(record.n_sig) != 1
        or record.p_signal is None
        or np.asarray(record.p_signal).shape != (RECORD_LENGTH, 1)
        or not record.units
        or not str(record.units[0]).strip()
    ):
        raise ValueError("WFDB decoded signal does not satisfy the metadata contract")
    segments = segment_signal(np.asarray(record.p_signal)[:, 0])

    records: list[dict[str, Any]] = []
    for segment_index, values in enumerate(segments):
        relative = Path(digest) / f"segment-{segment_index:02d}.npy"
        destination = output_dir / relative
        file_bytes = _write_npy(destination, values)
        records.append(
            {
                "record_token": record_token,
                "segment_index": segment_index,
                "path": relative.as_posix(),
                "sha256": sha256_file(destination),
                "bytes": file_bytes,
                "sample_count": len(values),
                "signal_index": 0,
                "sampling_hz": SAMPLE_RATE_HZ,
                "physical_unit": str(record.units[0]),
            }
        )
    return records


def write_export_receipt(
    *,
    receipt_path: Path,
    output_dir: Path,
    tool_sha256: str,
    export_rows: Iterable[Mapping[str, Any]],
    source_metadata_sha256: Mapping[str, str],
    runtime_open_evidence: Mapping[str, Any],
) -> dict[str, Any]:
    """Write a detached receipt listing and hashing every exported file."""
    if (
        output_dir.resolve() in receipt_path.resolve().parents
        or receipt_path.resolve() == output_dir.resolve()
    ):
        raise ValueError("receipt must be outside the exported signal directory")
    rows = list(export_rows)
    expected = {
        (row["record_token"], int(row["segment_index"])) for row in rows
    }
    if len(rows) != len(expected):
        raise ValueError("duplicate record/segment export entries")
    tokens = {row["record_token"] for row in rows}
    if (
        len(tokens) != 89
        or expected
        != {
            (token, segment_index)
            for token in tokens
            for segment_index in range(SEGMENT_COUNT)
        }
    ):
        raise ValueError("export receipt must cover the complete 89-by-45 grid")
    if any(
        not re.fullmatch(r"[0-9a-f]{64}", str(digest))
        for digest in [tool_sha256, *source_metadata_sha256.values()]
    ):
        raise ValueError("malformed receipt hash")
    runtime_files = runtime_open_evidence.get("opened_source_files")
    if (
        runtime_open_evidence.get("capture_status") != "RUNTIME_OPEN_AUDIT_COMPLETE"
        or runtime_open_evidence.get("mechanism") != "python.audit.open"
        or runtime_open_evidence.get("annotation_open_attempt_count") != 0
        or not isinstance(runtime_files, list)
        or runtime_open_evidence.get("opened_source_file_count") != len(runtime_files)
    ):
        raise ValueError("runtime source-file open evidence is incomplete")
    runtime_headers = set()
    runtime_data = set()
    runtime_rows = set()
    for row in runtime_files:
        if (
            not isinstance(row, dict)
            or row.get("record_token") not in tokens
            or row.get("extension") not in {".hea", ".dat"}
            or not re.fullmatch(r"[0-9a-f]{64}", str(row.get("sha256", "")))
            or not isinstance(row.get("bytes"), int)
            or row["bytes"] <= 0
        ):
            raise ValueError("runtime source-file open evidence is malformed")
        identity = (
            row["record_token"],
            row["extension"],
            row["sha256"],
            row["bytes"],
        )
        if identity in runtime_rows:
            raise ValueError("runtime source-file open evidence has duplicate entries")
        runtime_rows.add(identity)
        if row["extension"] == ".hea":
            runtime_headers.add(row["record_token"])
        else:
            runtime_data.add(row["record_token"])
    if runtime_headers != tokens or runtime_data != tokens:
        raise ValueError(
            "runtime open evidence does not include every roster header and data file"
        )

    listed_paths = {str(row["path"]) for row in rows}
    actual_paths = {
        path.relative_to(output_dir).as_posix()
        for path in output_dir.rglob("*")
        if path.is_file()
    }
    if actual_paths != listed_paths:
        raise ValueError("export directory contains missing or unlisted files")
    if any(Path(name).suffix.lower() in {".atr", ".hea"} for name in actual_paths):
        raise ValueError("export directory must contain signal segments only")

    manifest = []
    for row in sorted(rows, key=lambda item: (item["record_token"], item["segment_index"])):
        path = output_dir / str(row["path"])
        actual_sha = sha256_file(path)
        if actual_sha != row["sha256"]:
            raise ValueError("export segment changed before receipt creation")
        manifest.append(dict(row))
    receipt = {
        "schema_version": RECEIPT_SCHEMA,
        "status": "COMPLETE",
        "tool_sha256": tool_sha256,
        "source_metadata_sha256": dict(source_metadata_sha256),
        "signal_index": 0,
        "sampling_hz": SAMPLE_RATE_HZ,
        "record_length_samples": RECORD_LENGTH,
        "segment_length_samples": SEGMENT_LENGTH,
        "segments_per_record": SEGMENT_COUNT,
        "record_count": len({row["record_token"] for row in rows}),
        "segment_file_count": len(rows),
        "export_directory_files": manifest,
        "runtime_open_evidence": dict(runtime_open_evidence),
        "created_at_utc": datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z"),
    }
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    with receipt_path.open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    return receipt


def export_records(
    *,
    records: Iterable[Mapping[str, Any]],
    records_root: Path,
    output_dir: Path,
    receipt_path: Path,
    source_metadata_sha256: Mapping[str, str],
) -> dict[str, Any]:
    """Export a custody roster. This function is intentionally not run at prep."""
    records = list(records)
    if len(records) != 89:
        raise ValueError("export roster must contain 89 metadata-qualified records")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("refusing to overwrite a non-empty export directory")
    output_dir.mkdir(parents=True, exist_ok=True)
    export_rows: list[dict[str, Any]] = []
    capture = _begin_runtime_open_audit(records_root)
    token_by_path: dict[Path, str] = {}
    expected_headers: set[Path] = set()
    try:
        for row in records:
            if row.get("metadata_qualified") not in (True, "True", "TRUE"):
                raise ValueError("custody roster contains a non-qualified record")
            if (
                int(row.get("signal_index", 0)) != 0
                or float(row.get("sampling_hz", SAMPLE_RATE_HZ)) != SAMPLE_RATE_HZ
                or int(row.get("record_length_samples", RECORD_LENGTH)) != RECORD_LENGTH
            ):
                raise ValueError("custody roster signal metadata differs from the export contract")
            record_id = row.get("record_basename")
            if not isinstance(record_id, str) or not re.fullmatch(r"e[0-9]{4}", record_id):
                raise ValueError("invalid custody record basename")
            record_base = records_root / record_id
            token = str(row["record_token"])
            header_path = record_base.with_suffix(".hea").resolve()
            _, _, _, dat_paths = _header_dat_files(header_path)
            expected_headers.add(header_path)
            token_by_path[header_path] = token
            for dat_path in dat_paths:
                token_by_path[dat_path.resolve()] = token
            export_rows.extend(
                export_one_record(
                    record_base=record_base,
                    record_token=token,
                    output_dir=output_dir,
                )
            )
        runtime_open_evidence = _runtime_open_evidence(
            capture,
            token_by_path=token_by_path,
            expected_headers=expected_headers,
        )
    finally:
        _end_runtime_open_audit()
    return write_export_receipt(
        receipt_path=receipt_path,
        output_dir=output_dir,
        tool_sha256=sha256_file(Path(__file__)),
        export_rows=export_rows,
        source_metadata_sha256=source_metadata_sha256,
        runtime_open_evidence=runtime_open_evidence,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--custody-roster", type=Path, required=True)
    parser.add_argument("--records-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--source-metadata-sha256-json", type=Path, required=True)
    parser.add_argument(
        "--execute-export",
        action="store_true",
        help="explicit gate; no export is performed without this flag",
    )
    args = parser.parse_args()
    if not args.execute_export:
        raise SystemExit("refusing to export without --execute-export")
    with args.custody_roster.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    metadata_hashes = json.loads(
        args.source_metadata_sha256_json.read_text(encoding="utf-8")
    )
    receipt = export_records(
        records=rows,
        records_root=args.records_root,
        output_dir=args.output_dir,
        receipt_path=args.receipt,
        source_metadata_sha256=metadata_hashes,
    )
    print(
        json.dumps(
            {
                "status": receipt["status"],
                "record_count": receipt["record_count"],
                "segment_file_count": receipt["segment_file_count"],
                "receipt": str(args.receipt),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
