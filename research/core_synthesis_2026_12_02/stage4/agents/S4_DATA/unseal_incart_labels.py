#!/usr/bin/env python3
"""Release frozen INCART labels after the protocol has been authorized."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("NUMBA_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import numpy as np


ROOT = Path.home() / "core2612/S4_DATA/confirm_incart_v1"
OUTPUT = ROOT / "unsealed"
PROTOCOL_SHA256 = "9eef3d17773f2c130cbd66f26dc5552a29ffc67c2ef1c65ed234e6e0cc130997"
NUMERIC_MANIFEST_SHA256 = "67c3acb7ce58df7497793db9d69f80b773e57f6e116431bc32e537389c79b4fa"
NUMERIC_SERIES_SHA256 = "140366a457d8caca35751bf4392c325206067182b29e22cd6c81b24f6f134507"
SEALED_LABEL_MANIFEST_SHA256 = "42690845ae39c549e84124a85d1018b8f6675558c599dba6dc9575becc178425"
CROP_END = 77_100
TRAIN_END = 15_420
EXPECTED_FS = 257.0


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


def read_json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def input_hashes(
    *,
    protocol_path: Path,
    numeric_manifest_path: Path,
    numeric_series_path: Path,
    label_manifest_path: Path,
    usable_ids_path: Path,
    exclusions_path: Path,
) -> dict[str, str]:
    return {
        "protocol": sha256_file(protocol_path),
        "numeric_manifest": sha256_file(numeric_manifest_path),
        "numeric_series_manifest": sha256_file(numeric_series_path),
        "sealed_label_manifest": sha256_file(label_manifest_path),
        "sealed_usable_record_ids": sha256_file(usable_ids_path),
        "sealed_exclusions": sha256_file(exclusions_path),
    }


def main() -> None:
    protocol_path = Path.home() / "core2612/S4_DATA/confirm_incart_protocol_v1.md"
    numeric_manifest_path = ROOT / "metadata/numeric_manifest.json"
    numeric_series_path = ROOT / "metadata/numeric_series.jsonl"
    label_manifest_path = ROOT / "sealed/label_manifest.json"
    usable_ids_path = ROOT / "sealed/usable_record_ids.txt"
    exclusions_path = ROOT / "sealed/exclusions.json"

    if OUTPUT.exists():
        raise RuntimeError("output already exists")

    required_hashes = {
        protocol_path: PROTOCOL_SHA256,
        numeric_manifest_path: NUMERIC_MANIFEST_SHA256,
        numeric_series_path: NUMERIC_SERIES_SHA256,
        label_manifest_path: SEALED_LABEL_MANIFEST_SHA256,
    }
    for path, expected in required_hashes.items():
        if not path.is_file() or sha256_file(path) != expected:
            raise RuntimeError("input hash mismatch")
    if not usable_ids_path.is_file() or not exclusions_path.is_file():
        raise RuntimeError("sealed eligibility inputs missing")
    sealed_eligibility_hashes = {
        "sealed_usable_record_ids": sha256_file(usable_ids_path),
        "sealed_exclusions": sha256_file(exclusions_path),
    }

    numeric_manifest = read_json(numeric_manifest_path)
    if (
        numeric_manifest.get("numeric_npz_records") != 75
        or numeric_manifest.get("crop_samples") != CROP_END
        or numeric_manifest.get("fs") != EXPECTED_FS
        or numeric_manifest.get("train_end") != TRAIN_END
    ):
        raise RuntimeError("numeric manifest does not match the frozen protocol")

    numeric_series: dict[str, dict[str, object]] = {}
    for line in numeric_series_path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        record_id = str(row["record_id"])
        if record_id in numeric_series:
            raise RuntimeError("duplicate numeric record")
        numeric_series[record_id] = row

    npz_paths = sorted((ROOT / "numeric_npz").glob("I*.npz"))
    if len(npz_paths) != 75 or {path.stem for path in npz_paths} != set(numeric_series):
        raise RuntimeError("numeric archive inventory mismatch")

    sealed_manifest = read_json(label_manifest_path)
    if sealed_manifest.get("protocol_sha256") != PROTOCOL_SHA256:
        raise RuntimeError("sealed labels use a different protocol")
    sealed_entries = sealed_manifest.get("files")
    if not isinstance(sealed_entries, list):
        raise RuntimeError("invalid sealed label manifest")
    label_entries: dict[str, dict[str, str]] = {}
    for entry in sealed_entries:
        record_id = str(entry["record_id"])
        if record_id in label_entries:
            raise RuntimeError("duplicate sealed label record")
        label_entries[record_id] = entry

    usable_lines = [
        line.strip()
        for line in usable_ids_path.read_text(encoding="ascii").splitlines()
        if line.strip()
    ]
    usable_ids = set(usable_lines)
    if len(usable_ids) != len(usable_lines):
        raise RuntimeError("duplicate usable record id")
    if usable_ids != set(label_entries):
        raise RuntimeError("usable list and sealed manifest disagree")
    sealed_label_paths = sorted((ROOT / "sealed/labels").glob("*.npy"))
    if {path.stem for path in sealed_label_paths} != usable_ids:
        raise RuntimeError("sealed label inventory mismatch")

    exclusions_raw = read_json(exclusions_path)
    if not isinstance(exclusions_raw, list):
        raise RuntimeError("invalid sealed exclusions")
    exclusions: dict[str, str] = {}
    for entry in exclusions_raw:
        record_id = str(entry["record_id"])
        reason = str(entry["reason"])
        if record_id in exclusions or reason not in {
            "positive_train_prefix",
            "conversion_fail_closed",
        }:
            raise RuntimeError("invalid sealed exclusion entry")
        exclusions[record_id] = reason

    all_record_ids = set(numeric_series)
    if (
        usable_ids & set(exclusions)
        or usable_ids | set(exclusions) != all_record_ids
    ):
        raise RuntimeError("sealed eligibility does not cover numeric records")

    temporary = Path(
        tempfile.mkdtemp(prefix=".unsealed-incart-", dir=str(ROOT))
    )
    try:
        label_dir = temporary / "labels"
        label_dir.mkdir()
        eligibility_path = temporary / "eligible_records.csv"
        with eligibility_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=("record_id", "patient_id", "eligible", "exclusion_reason"),
            )
            writer.writeheader()

            for numeric_path in npz_paths:
                record_id = numeric_path.stem
                row = numeric_series[record_id]
                if sha256_file(numeric_path) != row.get("npz_sha256"):
                    raise RuntimeError("numeric NPZ hash mismatch")
                with np.load(numeric_path, allow_pickle=False) as saved:
                    values = np.asarray(saved["x"], dtype=np.float64)
                    saved_record_id = str(saved["record_id"].item())
                    patient_id = int(saved["patient_id"].item())
                    fs = float(saved["fs"].item())
                    train_end = int(saved["train_end"].item())
                if (
                    saved_record_id != record_id
                    or values.shape != (CROP_END,)
                    or fs != EXPECTED_FS
                    or train_end != TRAIN_END
                    or patient_id != int(row["patient_id"])
                ):
                    raise RuntimeError("numeric NPZ metadata mismatch")

                reason = exclusions.get(record_id, "")
                if record_id in usable_ids:
                    entry = label_entries[record_id]
                    label_path = ROOT / "sealed/labels" / f"{record_id}.npy"
                    if (
                        not label_path.is_file()
                        or sha256_file(label_path) != entry.get("label_mask_sha256")
                    ):
                        raise RuntimeError("sealed label hash mismatch")
                    labels = np.load(label_path, allow_pickle=False)
                    if (
                        labels.shape != (CROP_END,)
                        or not np.isin(labels, (0, 1)).all()
                        or bool(labels[:TRAIN_END].any())
                    ):
                        raise RuntimeError("sealed label violates eligibility protocol")
                    output_path = label_dir / f"{record_id}.npz"
                    np.savez_compressed(
                        output_path,
                        label=np.asarray(labels, dtype=np.uint8),
                        record_id=np.asarray(record_id),
                        patient_id=np.asarray(patient_id, dtype=np.int16),
                    )
                    writer.writerow({
                        "record_id": record_id,
                        "patient_id": patient_id,
                        "eligible": "true",
                        "exclusion_reason": "",
                    })
                else:
                    writer.writerow({
                        "record_id": record_id,
                        "patient_id": patient_id,
                        "eligible": "false",
                        "exclusion_reason": reason,
                    })

        hashes = input_hashes(
            protocol_path=protocol_path,
            numeric_manifest_path=numeric_manifest_path,
            numeric_series_path=numeric_series_path,
            label_manifest_path=label_manifest_path,
            usable_ids_path=usable_ids_path,
            exclusions_path=exclusions_path,
        )
        if any(
            hashes[key] != expected
            for key, expected in sealed_eligibility_hashes.items()
        ):
            raise RuntimeError("sealed eligibility inputs changed during unseal")
        hashes["numeric_npz_bundle"] = bundle_sha256(ROOT / "numeric_npz")
        hashes["sealed_label_arrays_bundle"] = bundle_sha256(ROOT / "sealed/labels")
        (temporary / "input_sha256.json").write_text(
            json.dumps(hashes, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        file_count = sum(1 for path in temporary.rglob("*") if path.is_file())
        output_hash = bundle_sha256(temporary)
        temporary.rename(OUTPUT)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise

    print(f"files={file_count} sha256={output_hash}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"INCART unseal failed ({type(exc).__name__}); no label details emitted", file=sys.stderr)
        raise SystemExit(2) from None
