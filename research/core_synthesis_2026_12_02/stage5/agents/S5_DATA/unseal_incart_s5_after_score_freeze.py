#!/usr/bin/env python3
"""Custodian-only INCART S5 label release, gated by a frozen score receipt.

This program can derive/audit the fixed roster, perform hash-only sealed
annotation checks, verify an S5-P4 score receipt, and run converter parity on
Stage 4-exposed records only. The `unseal` operation additionally requires
explicit score-freeze authorization and revalidates the receipt before release.

Do not run `unseal` before the model owner authorizes score freeze. The program
does not print annotation symbols, label values, positions, or label summaries.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import shutil
import sys
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["NUMBA_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import numpy as np


SCRIPT_PATH = Path(__file__).resolve()
REPO_ROOT = (
    SCRIPT_PATH.parents[5]
    if len(SCRIPT_PATH.parents) > 5
    else Path.home()
)
PROJECT_STAGE5_CANDIDATE = SCRIPT_PATH.parents[2] if len(SCRIPT_PATH.parents) > 2 else Path.home()
PROJECT_STAGE5 = (
    PROJECT_STAGE5_CANDIDATE
    if (PROJECT_STAGE5_CANDIDATE / "incart_s5_cohorts_v1.csv").is_file()
    else None
)
DEFAULT_ROOT = Path.home() / "core2612/S4_DATA/confirm_incart_v1"
DEFAULT_BASE_ROOT = Path.home() / "core2612"
DEFAULT_COHORT_CSV = (
    PROJECT_STAGE5 / "incart_s5_cohorts_v1.csv"
    if PROJECT_STAGE5 is not None
    else DEFAULT_BASE_ROOT / "S5_P4/inputs/incart_s5_cohorts_v1.csv"
)
DEFAULT_ROSTER = (
    PROJECT_STAGE5 / "incart_s5_unseal_roster_v1.csv"
    if PROJECT_STAGE5 is not None
    else DEFAULT_BASE_ROOT / "S5_DATA/incart_s5_unseal_roster_v1.csv"
)
DEFAULT_MCM_MANIFEST = (
    DEFAULT_BASE_ROOT / "S5_P4/external/MCM/label_free_manifest.csv"
)
PROTOCOL_PATH = (
    REPO_ROOT
    / "research/core_synthesis_2026_12_02/stage4/agents/S4_DATA/"
    "confirm_incart_protocol_v1.md"
)
S4_DATA_PROTOCOL_PATH = (
    Path.home() / "core2612/S4_DATA/confirm_incart_protocol_v1.md"
)
EXPECTED_PROTOCOL_SHA256 = (
    "9eef3d17773f2c130cbd66f26dc5552a29ffc67c2ef1c65ed234e6e0cc130997"
)
EXPECTED_COHORT_SHA256 = (
    "28f7dc593a425fdf1299466d9c3fb48835273277953af1397b308b85034f3ff6"
)
EXPECTED_ROSTER_SHA256 = (
    "393744bb11cecf786f18210ac3c79f20ab41feda30fafae2077648a03132223d"
)
EXPECTED_NUMERIC_MANIFEST_SHA256 = (
    "67c3acb7ce58df7497793db9d69f80b773e57f6e116431bc32e537389c79b4fa"
)
EXPECTED_NUMERIC_SERIES_SHA256 = (
    "140366a457d8caca35751bf4392c325206067182b29e22cd6c81b24f6f134507"
)
EXPECTED_S_RECORDS = 34
EXPECTED_P_RECORDS = 16
EXPECTED_ALL_RECORDS = 75
EXPECTED_MCM_CANDIDATES = 60
EXPECTED_MCM_SCORED = 55
EXPECTED_FS = 257.0
CROP_END = 77_100
S5_EVAL_END = 40_000
TRAIN_END = 15_420
RECORD_ID_RE = re.compile(r"^I[0-9]{2}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
GIT_COMMIT_RE = re.compile(r"^[0-9a-f]{7,40}$")
P4_METHODS = (
    "R4",
    "EGR-v2",
    "PCW_x30",
    "PCW_k3",
    "RAW_k3",
    "RAW_x30",
    "FIXED",
    "FUSE",
)
RECEIPT_SCHEMA_VERSION = "S5_P4_FREEZE_RECEIPT_V1"
REQUIRED_ARTIFACTS = {
    "egr_v2_checkpoint",
    "r4_router",
    "s5_p4_code",
    "lab_code",
    "renderer_code",
    "evaluator_code",
    "metric_code",
    "incart_cohorts_csv",
    "mcm_label_free_manifest_csv",
    "unseal_roster_csv",
}

# Exact mapping and non-beat set from Stage 4's frozen
# seal_incart_labels_v1.py. Unknown annotation codes fail closed.
AAMI_CLASS = {
    "N": "N",
    "L": "N",
    "R": "N",
    "e": "N",
    "j": "N",
    "B": "N",
    "n": "N",
    "A": "S",
    "a": "S",
    "J": "S",
    "S": "S",
    "V": "V",
    "E": "V",
    "r": "V",
    "F": "F",
    "/": "Q",
    "f": "Q",
    "Q": "Q",
    "?": "Q",
}
NONBEAT_CODES = {
    "[", "!", "]", "x", "(", ")", "p", "t", "u", "`", "'", "^", "|",
    "~", "+", "s", "T", "*", "D", "=", '"', "@",
}
POSITIVE_CLASSES = {"S", "V", "F", "Q"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def bundle_sha256(directory: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(item for item in directory.rglob("*") if item.is_file()):
        digest.update(path.relative_to(directory).as_posix().encode("utf-8"))
        digest.update(b"\0")
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                digest.update(block)
    return digest.hexdigest()


def annotation_hash_manifest(root: Path) -> Path:
    path = root / "sealed/annotation_hashes.sha256"
    if not path.is_file():
        raise RuntimeError("annotation hash manifest missing")
    return path


def parse_annotation_hash_manifest(path: Path) -> dict[str, str]:
    """Parse sha256sum-style entries; never open the referenced annotation."""
    entries: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        match = re.fullmatch(r"\s*([0-9a-fA-F]{64})\s+[* ]?(.+?)\s*", line)
        if not match:
            raise RuntimeError("malformed annotation hash manifest")
        digest, name = match.groups()
        basename = Path(name.replace("\\", "/")).name
        if not basename.endswith(".atr"):
            continue
        record_id = basename[:-4]
        if not RECORD_ID_RE.fullmatch(record_id) or record_id in entries:
            raise RuntimeError("invalid or duplicate annotation manifest entry")
        entries[record_id] = digest.lower()
    if not entries:
        raise RuntimeError("annotation hash manifest contains no annotation entries")
    return entries


def normalize_patient_id(value: Any) -> str:
    if value is None or isinstance(value, bool):
        raise RuntimeError("invalid patient identity")
    text = str(value).strip()
    if not text:
        raise RuntimeError("empty patient identity")
    try:
        return str(int(text))
    except ValueError:
        return text


def read_cohort_source(path: Path) -> list[dict[str, str]]:
    if not path.is_file() or sha256_file(path) != EXPECTED_COHORT_SHA256:
        raise RuntimeError("frozen INCART cohort CSV missing or SHA-256 mismatch")
    expected_fields = [
        "record_id",
        "patient_id",
        "eligible",
        "exclusion_reason",
        "labels_unsealed_s4",
        "cohort",
    ]
    with path.open("r", newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != expected_fields:
            raise RuntimeError("frozen INCART cohort CSV schema mismatch")
        rows = list(reader)
    if len(rows) != EXPECTED_ALL_RECORDS:
        raise RuntimeError("frozen INCART cohort must cover all 75 records")

    seen: set[str] = set()
    for row in rows:
        record_id = row["record_id"].strip()
        cohort = row["cohort"].strip()
        if (
            not RECORD_ID_RE.fullmatch(record_id)
            or record_id in seen
            or cohort not in {"INCART-S", "INCART-P", "INCART-E_or_S4noPos"}
        ):
            raise RuntimeError("invalid frozen cohort record")
        row["record_id"] = record_id
        row["patient_id"] = normalize_patient_id(row["patient_id"])
        row["cohort"] = cohort
        seen.add(record_id)
    if seen != {f"I{number:02d}" for number in range(1, EXPECTED_ALL_RECORDS + 1)}:
        raise RuntimeError("frozen cohort does not enumerate I01-I75 exactly")

    counts = Counter(row["cohort"] for row in rows)
    s_rows = [row for row in rows if row["cohort"] == "INCART-S"]
    p_rows = [row for row in rows if row["cohort"] == "INCART-P"]
    other_rows = [row for row in rows if row["cohort"] not in {"INCART-S", "INCART-P"}]
    s_patients = {row["patient_id"] for row in s_rows}
    other_patients = {row["patient_id"] for row in p_rows + other_rows}
    if (
        counts != Counter(
            {"INCART-S": EXPECTED_S_RECORDS, "INCART-P": EXPECTED_P_RECORDS, "INCART-E_or_S4noPos": 25}
        )
        or len(s_patients) != 15
        or s_patients & other_patients
    ):
        raise RuntimeError("frozen cohort sizes or patient disjointness mismatch")
    for row in rows:
        if row["cohort"] in {"INCART-S", "INCART-P"} and (
            row["eligible"] != "False"
            or row["exclusion_reason"] != "positive_train_prefix"
            or row["labels_unsealed_s4"] != "False"
        ):
            raise RuntimeError("sealed S/P cohort metadata mismatch")
        if row["cohort"] == "INCART-E_or_S4noPos" and (
            row["eligible"] != "True" or row["labels_unsealed_s4"] != "True"
        ):
            raise RuntimeError("Stage 4-exposed cohort metadata mismatch")
    return rows


def cohort_patient_id_map(path: Path) -> dict[str, str]:
    return {
        row["record_id"]: row["patient_id"]
        for row in read_cohort_source(path)
    }


def roster_bytes(cohort_rows: list[dict[str, str]]) -> bytes:
    selected = sorted(
        (row["record_id"], row["cohort"])
        for row in cohort_rows
        if row["cohort"] in {"INCART-S", "INCART-P"}
    )
    if (
        len(selected) != EXPECTED_S_RECORDS + EXPECTED_P_RECORDS
        or sum(cohort == "INCART-S" for _, cohort in selected) != EXPECTED_S_RECORDS
        or sum(cohort == "INCART-P" for _, cohort in selected) != EXPECTED_P_RECORDS
    ):
        raise RuntimeError("derived roster must contain exactly S+P")
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(("record_id", "cohort"))
    writer.writerows(selected)
    return output.getvalue().encode("utf-8")


def derive_or_validate_roster(
    cohort_csv: Path,
    roster_path: Path,
    *,
    create: bool = False,
) -> tuple[list[dict[str, str]], str]:
    cohort_rows = read_cohort_source(cohort_csv)
    expected_bytes = roster_bytes(cohort_rows)
    expected_sha = hashlib.sha256(expected_bytes).hexdigest()
    if expected_sha != EXPECTED_ROSTER_SHA256:
        raise RuntimeError("derived roster differs from the frozen roster SHA-256")
    if create:
        if roster_path.exists():
            if roster_path.read_bytes() != expected_bytes:
                raise RuntimeError("existing roster differs; refusing overwrite")
        else:
            roster_path.parent.mkdir(parents=True, exist_ok=True)
            roster_path.write_bytes(expected_bytes)
    if not roster_path.is_file() or roster_path.read_bytes() != expected_bytes:
        raise RuntimeError("roster does not exactly match frozen S+P derivation")
    if sha256_file(roster_path) != EXPECTED_ROSTER_SHA256:
        raise RuntimeError("roster SHA-256 mismatch")
    roster_rows = [
        {"record_id": record_id, "cohort": cohort}
        for record_id, cohort in sorted(
            (row["record_id"], row["cohort"])
            for row in cohort_rows
            if row["cohort"] in {"INCART-S", "INCART-P"}
        )
    ]
    return roster_rows, EXPECTED_ROSTER_SHA256


def check_frozen_protocol(root: Path) -> None:
    choices = [
        path
        for path in (PROTOCOL_PATH, S4_DATA_PROTOCOL_PATH)
        if path.is_file()
    ]
    if not choices:
        raise RuntimeError("frozen Stage 4 protocol file missing")
    for path in choices:
        if sha256_file(path) != EXPECTED_PROTOCOL_SHA256:
            raise RuntimeError("frozen Stage 4 protocol hash mismatch")


def hash_check_target_annotations(
    root: Path,
    rows: list[dict[str, str]],
    manifest_path: Path,
) -> dict[str, Any]:
    expected_hashes = parse_annotation_hash_manifest(manifest_path)
    annotation_dir = root / "sealed/annotations"
    cohort_counts = {"INCART-S": 0, "INCART-P": 0}
    for row in rows:
        record_id = row["record_id"]
        cohort_counts[row["cohort"]] += 1
        expected = expected_hashes.get(record_id)
        annotation_path = annotation_dir / f"{record_id}.atr"
        if expected is None or not annotation_path.is_file():
            raise RuntimeError("listed sealed annotation missing from hash manifest or directory")
        if sha256_file(annotation_path) != expected:
            raise RuntimeError("sealed annotation SHA-256 mismatch")
    if cohort_counts != {
        "INCART-S": EXPECTED_S_RECORDS,
        "INCART-P": EXPECTED_P_RECORDS,
    }:
        raise RuntimeError("frozen roster cohort counts do not match preregistration")
    return {
        "record_count": len(rows),
        "incart_s_records": cohort_counts["INCART-S"],
        "incart_p_records": cohort_counts["INCART-P"],
        "annotation_hash_manifest_sha256": sha256_file(manifest_path),
        "matched_annotation_files_hash_verified": len(rows),
        "annotation_contents_parsed": False,
    }


def hash_check_all_manifest_annotations(
    root: Path,
    manifest_path: Path,
) -> dict[str, Any]:
    """Verify the complete sealed .atr inventory using hashes only."""
    expected_hashes = parse_annotation_hash_manifest(manifest_path)
    annotation_dir = root / "sealed/annotations"
    actual_paths = {
        path.stem: path
        for path in annotation_dir.glob("*.atr")
        if path.is_file()
    }
    if (
        len(expected_hashes) != EXPECTED_ALL_RECORDS
        or set(actual_paths) != set(expected_hashes)
    ):
        raise RuntimeError("sealed annotation inventory and hash manifest disagree")
    for record_id, annotation_path in actual_paths.items():
        if sha256_file(annotation_path) != expected_hashes[record_id]:
            raise RuntimeError("sealed annotation SHA-256 mismatch")
    return {
        "record_count": len(actual_paths),
        "annotation_hash_manifest_sha256": sha256_file(manifest_path),
        "matched_annotation_files_hash_verified": len(actual_paths),
        "annotation_contents_parsed": False,
    }


def annotation_to_mask(
    samples: Any,
    symbols: Any,
    record_length: int,
) -> np.ndarray:
    """Pure implementation of Stage 4's frozen AAMI interval conversion."""
    samples = np.asarray(samples, dtype=np.int64)
    symbols = list(symbols)
    if int(record_length) <= 0:
        raise ValueError("invalid record length")
    if samples.ndim != 1 or len(samples) != len(symbols):
        raise RuntimeError("annotation structure invalid")

    beats: list[tuple[int, bool]] = []
    for sample, symbol in zip(samples.tolist(), symbols):
        if symbol in NONBEAT_CODES:
            continue
        class_name = AAMI_CLASS.get(symbol)
        if class_name is None:
            raise RuntimeError("unknown annotation code; fail closed")
        if 0 <= sample < record_length:
            beats.append((sample, class_name in POSITIVE_CLASSES))
    beats.sort(key=lambda item: item[0])
    if not beats:
        raise RuntimeError("no mapped beats; fail closed")

    labels = np.zeros(CROP_END, dtype=np.uint8)
    for index, (sample, is_positive) in enumerate(beats):
        left = 0 if index == 0 else (beats[index - 1][0] + sample) // 2
        right = (
            record_length
            if index + 1 == len(beats)
            else (sample + beats[index + 1][0]) // 2
        )
        if is_positive:
            start = max(0, min(CROP_END, left))
            stop = max(0, min(CROP_END, right))
            if stop > start:
                labels[start:stop] = 1
    return labels


def convert_record_to_frozen_mask(
    root: Path,
    record_id: str,
    record_length: int,
) -> np.ndarray:
    """Read one explicitly allowlisted annotation and apply the frozen converter."""
    wfdb = import_wfdb(root)
    annotation_path = root / "sealed/annotations" / f"{record_id}.atr"
    ann = wfdb.rdann(str(annotation_path.with_suffix("")), "atr")
    return annotation_to_mask(ann.sample, ann.symbol, record_length)


def import_wfdb(root: Path) -> Any:
    vendor = str(root / "vendor")
    if vendor not in sys.path:
        sys.path.insert(0, vendor)
    try:
        import pandas as pd
        future_options = getattr(pd.options, "future", None)
        if future_options is not None and hasattr(future_options, "infer_string"):
            future_options.infer_string = False
        import wfdb
    except ImportError as exc:
        raise RuntimeError("WFDB dependency unavailable") from exc
    return wfdb


def get_record_length(root: Path, record_id: str) -> int:
    wfdb = import_wfdb(root)
    header = wfdb.rdheader(str(root / "raw" / record_id))
    return int(header.sig_len)


def command_audit(args: argparse.Namespace) -> None:
    root = args.root.expanduser().resolve()
    roster_path = args.record_list.expanduser().resolve()
    cohort_csv = args.cohort_csv.expanduser().resolve()
    if not root.is_dir():
        raise RuntimeError("S4_DATA root or frozen roster unavailable")
    rows, roster_sha256 = derive_or_validate_roster(cohort_csv, roster_path)
    manifest_path = annotation_hash_manifest(root)
    result = hash_check_target_annotations(root, rows, manifest_path)
    result["status"] = "PASS_HASH_ONLY"
    result["record_list_sha256"] = roster_sha256
    result["protocol_sha256"] = EXPECTED_PROTOCOL_SHA256
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    print(
        "sealed-audit-pass "
        f"records={result['record_count']} "
        f"S={result['incart_s_records']} P={result['incart_p_records']} "
        f"list_sha256={result['record_list_sha256']} "
        f"annotation_manifest_sha256={result['annotation_hash_manifest_sha256']}"
    )


def command_derive_roster(args: argparse.Namespace) -> None:
    cohort_csv = args.cohort_csv.expanduser().resolve()
    roster_path = args.output.expanduser().resolve()
    _, roster_sha256 = derive_or_validate_roster(
        cohort_csv,
        roster_path,
        create=True,
    )
    print(
        f"roster-pass records={EXPECTED_S_RECORDS + EXPECTED_P_RECORDS} "
        f"S={EXPECTED_S_RECORDS} P={EXPECTED_P_RECORDS} sha256={roster_sha256}"
    )


def command_audit_manifest(args: argparse.Namespace) -> None:
    root = args.root.expanduser().resolve()
    if not root.is_dir():
        raise RuntimeError("S4_DATA root unavailable")
    manifest_path = annotation_hash_manifest(root)
    result = hash_check_all_manifest_annotations(root, manifest_path)
    result["status"] = "PASS_HASH_ONLY_COMPLETE_MANIFEST"
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    print(
        "sealed-audit-pass "
        f"records={result['record_count']} "
        f"manifest_sha256={result['annotation_hash_manifest_sha256']}"
    )


def command_verify_receipt(args: argparse.Namespace) -> None:
    result = validate_score_receipt(
        receipt_path=args.receipt.expanduser().resolve(),
        expected_receipt_sha256=args.receipt_sha256,
        base_root=args.base_root.expanduser().resolve(),
        cohort_csv=args.cohort_csv.expanduser().resolve(),
        roster_path=args.record_list.expanduser().resolve(),
        mcm_manifest_path=args.mcm_manifest.expanduser().resolve(),
    )
    print(
        "receipt-pass "
        f"rows={result['score_rows']} "
        f"incart={result['incart_records']} mcm={result['mcm_records']} "
        f"roster_sha256={result['roster_sha256']} "
        f"receipt_sha256={result['receipt_sha256']}"
    )


def read_stage4_reference(path: Path, record_id: str, patient_id: str) -> np.ndarray:
    with np.load(path, allow_pickle=False) as saved:
        if not {"label", "record_id", "patient_id"}.issubset(saved.files):
            raise RuntimeError("Stage 4 reference NPZ schema mismatch")
        labels = np.asarray(saved["label"])
        saved_id = str(saved["record_id"].item())
        saved_patient = normalize_patient_id(saved["patient_id"].item())
    if (
        saved_id != record_id
        or saved_patient != patient_id
        or labels.shape != (CROP_END,)
        or not np.isin(labels, (0, 1)).all()
    ):
        raise RuntimeError("Stage 4 reference identity or label encoding mismatch")
    return labels.astype(np.uint8, copy=False)


def validate_exposed_conversions(
    root: Path,
    cohort_csv: Path,
    only_record_id: str | None = None,
) -> int:
    cohort_rows = read_cohort_source(cohort_csv)
    exposed = {
        row["record_id"]: row["patient_id"]
        for row in cohort_rows
        if row["labels_unsealed_s4"] == "True"
    }
    if len(exposed) != 25:
        raise RuntimeError("frozen cohort must identify all 25 Stage 4-exposed records")
    if only_record_id is not None and only_record_id not in exposed:
        raise RuntimeError("dry-run record is not Stage 4-exposed")

    label_dir = root / "unsealed/labels"
    if not label_dir.is_dir():
        raise RuntimeError("Stage 4 released labels unavailable")
    label_paths = {
        path.stem: path
        for path in label_dir.glob("*.npz")
        if path.is_file()
    }
    if set(label_paths) != set(exposed):
        raise RuntimeError("Stage 4 released-label inventory differs from frozen exposed cohort")

    selected_ids = [only_record_id] if only_record_id else sorted(exposed)
    for record_id in selected_ids:
        record_length = get_record_length(root, record_id)
        converted = convert_record_to_frozen_mask(root, record_id, record_length)
        reference = read_stage4_reference(
            label_paths[record_id], record_id, exposed[record_id]
        )
        if converted.shape != (CROP_END,) or not np.array_equal(
            converted[:S5_EVAL_END], reference[:S5_EVAL_END]
        ):
            raise RuntimeError("annotation conversion differs from Stage 4 label prefix")
    return len(selected_ids)


def command_dry_run(args: argparse.Namespace) -> None:
    root = args.root.expanduser().resolve()
    cohort_csv = args.cohort_csv.expanduser().resolve()
    count = validate_exposed_conversions(root, cohort_csv, args.record_id)
    print(f"dry-run-pass annotation-conversion-pointwise records={count}")


def command_validate_exposed(args: argparse.Namespace) -> None:
    root = args.root.expanduser().resolve()
    cohort_csv = args.cohort_csv.expanduser().resolve()
    count = validate_exposed_conversions(root, cohort_csv)
    print(f"exposed-conversion-parity-pass records={count}")


def read_numeric_series(root: Path) -> dict[str, dict[str, Any]]:
    numeric_manifest_path = root / "metadata/numeric_manifest.json"
    path = root / "metadata/numeric_series.jsonl"
    if (
        not numeric_manifest_path.is_file()
        or not path.is_file()
        or sha256_file(numeric_manifest_path) != EXPECTED_NUMERIC_MANIFEST_SHA256
        or sha256_file(path) != EXPECTED_NUMERIC_SERIES_SHA256
    ):
        raise RuntimeError("numeric series manifest missing")
    rows: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        row = json.loads(line)
        record_id = str(row.get("record_id", ""))
        if not RECORD_ID_RE.fullmatch(record_id) or record_id in rows:
            raise RuntimeError("numeric series manifest ID invalid or duplicated")
        rows[record_id] = row
    return rows


def validate_numeric_record(
    root: Path,
    record_id: str,
    series_rows: dict[str, dict[str, Any]],
) -> tuple[int, str]:
    numeric_path = root / "numeric_npz" / f"{record_id}.npz"
    row = series_rows.get(record_id)
    if row is None or not numeric_path.is_file():
        raise RuntimeError("numeric record missing")
    numeric_hash = sha256_file(numeric_path)
    if numeric_hash != row.get("npz_sha256"):
        raise RuntimeError("numeric NPZ SHA-256 mismatch")
    with np.load(numeric_path, allow_pickle=False) as saved:
        values = np.asarray(saved["x"])
        stored_record_id = str(saved["record_id"].item())
        patient_id = int(saved["patient_id"].item())
        fs = float(saved["fs"].item())
        train_end = int(saved["train_end"].item())
    if (
        values.shape != (CROP_END,)
        or stored_record_id != record_id
        or fs != EXPECTED_FS
        or train_end != TRAIN_END
        or patient_id != int(row["patient_id"])
    ):
        raise RuntimeError("numeric NPZ metadata mismatch")
    return patient_id, numeric_hash


def save_s5_label(
    output_path: Path,
    labels: np.ndarray,
    record_id: str,
    patient_id: int,
) -> str:
    """Write one S5 label file; verify only its schema, identity, and length."""
    if labels.shape != (S5_EVAL_END,) or labels.dtype != np.uint8:
        raise RuntimeError("S5 label output shape or dtype mismatch")
    np.savez_compressed(
        output_path,
        label=labels,
        record_id=np.asarray(record_id),
        patient_id=np.asarray(patient_id, dtype=np.int16),
    )
    with np.load(output_path, allow_pickle=False) as saved:
        if set(saved.files) != {"label", "record_id", "patient_id"}:
            raise RuntimeError("S5 label output schema mismatch")
        saved_labels = saved["label"]
        saved_record_id = str(saved["record_id"].item())
        saved_patient_id = int(saved["patient_id"].item())
        if (
            saved_labels.shape != (S5_EVAL_END,)
            or saved_labels.dtype != np.uint8
            or saved_record_id != record_id
            or saved_patient_id != patient_id
        ):
            raise RuntimeError("S5 label output format, length, or identity mismatch")
    return sha256_file(output_path)


def reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise RuntimeError("duplicate key in score freeze receipt")
        result[key] = value
    return result


def load_receipt_json(path: Path) -> dict[str, Any]:
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError("score freeze receipt missing or empty")
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=reject_duplicate_json_keys,
            parse_constant=lambda _: (_ for _ in ()).throw(
                RuntimeError("non-standard JSON constant")
            ),
        )
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise RuntimeError("score freeze receipt JSON is invalid") from exc
    if not isinstance(value, dict):
        raise RuntimeError("score freeze receipt must be a JSON object")
    return value


def read_mcm_scored_inventory(path: Path) -> dict[str, dict[str, Any]]:
    required = {"series_id", "domain", "point_count", "status"}
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError("frozen MCM label-free manifest missing or empty")
    with path.open("r", newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise RuntimeError("MCM manifest is missing required columns")
        rows = list(reader)
    if len(rows) != EXPECTED_MCM_CANDIDATES:
        raise RuntimeError("MCM manifest candidate count mismatch")
    all_ids: set[str] = set()
    expected: dict[str, dict[str, Any]] = {}
    domains: set[str] = set()
    for row in rows:
        record_id = row["series_id"].strip()
        domain = row["domain"].strip()
        if not record_id or not domain or record_id in all_ids:
            raise RuntimeError("MCM manifest contains empty or duplicate identity")
        all_ids.add(record_id)
        domains.add(domain)
        try:
            point_count = int(row["point_count"])
        except (TypeError, ValueError) as exc:
            raise RuntimeError("MCM manifest point_count is invalid") from exc
        if point_count <= 0:
            raise RuntimeError("MCM manifest point_count must be positive")
        status = row["status"].strip()
        if status == "prepared":
            if point_count < 240:
                raise RuntimeError("prepared MCM score is shorter than its frozen minimum")
            expected[record_id] = {"domain": domain, "length": point_count}
        elif status not in {
            "ineligible_short",
            "ineligible_nonfinite",
            "ineligible_degenerate",
            "no_valid_reference",
        }:
            raise RuntimeError("MCM manifest has an unknown status")
    if len(domains) != 9 or len(expected) != EXPECTED_MCM_SCORED:
        raise RuntimeError("MCM manifest must define exactly 55 scored records in 9 domains")
    return expected


def rooted_file(base_root: Path, raw_path: Any) -> Path:
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise RuntimeError("receipt artifact/score path is empty")
    base = base_root.expanduser().resolve(strict=True)
    candidate = Path(raw_path).expanduser()
    resolved = (candidate if candidate.is_absolute() else base / candidate).resolve(strict=True)
    try:
        resolved.relative_to(base)
    except ValueError as exc:
        raise RuntimeError("receipt path escapes the score root") from exc
    if not resolved.is_file() or resolved.stat().st_size == 0:
        raise RuntimeError("receipt references a missing or empty file")
    return resolved


def read_score_array(path: Path, array_key: Any) -> np.ndarray:
    try:
        loaded = np.load(path, allow_pickle=False)
        if isinstance(loaded, np.ndarray):
            if array_key not in (None, ""):
                raise RuntimeError("Numpy score file must not declare an array key")
            values = loaded
        else:
            if not isinstance(array_key, str) or not array_key:
                loaded.close()
                raise RuntimeError("NPZ score row must declare an array key")
            with loaded:
                if array_key not in loaded.files:
                    raise RuntimeError("score array key is missing")
                values = np.asarray(loaded[array_key])
    except (OSError, ValueError, EOFError) as exc:
        raise RuntimeError("score file cannot be loaded") from exc
    values = np.asarray(values)
    if (
        values.ndim != 1
        or values.dtype.kind not in "fiu"
        or values.size == 0
        or not np.isfinite(values).all()
    ):
        raise RuntimeError("score array must be nonempty, numeric, 1-D, and finite")
    return values


def validate_score_receipt(
    *,
    receipt_path: Path,
    expected_receipt_sha256: str,
    base_root: Path,
    cohort_csv: Path,
    roster_path: Path,
    mcm_manifest_path: Path,
) -> dict[str, Any]:
    expected_receipt_sha256 = expected_receipt_sha256.lower()
    if not SHA256_RE.fullmatch(expected_receipt_sha256):
        raise RuntimeError("receipt SHA-256 argument is malformed")
    if not receipt_path.is_file() or receipt_path.stat().st_size == 0:
        raise RuntimeError("score freeze receipt missing or empty")
    if sha256_file(receipt_path) != expected_receipt_sha256:
        raise RuntimeError("score freeze receipt SHA-256 mismatch")

    receipt = load_receipt_json(receipt_path)
    required_top = {
        "schema_version",
        "cohort_sha256",
        "roster_sha256",
        "score_files",
        "artifact_sha256",
    }
    if set(receipt) != required_top:
        raise RuntimeError("score freeze receipt fields do not match the fixed schema")
    if receipt["schema_version"] != RECEIPT_SCHEMA_VERSION:
        raise RuntimeError("unsupported score freeze receipt schema")

    cohort_rows = read_cohort_source(cohort_csv)
    _, roster_sha256 = derive_or_validate_roster(cohort_csv, roster_path)
    if (
        receipt["cohort_sha256"] != EXPECTED_COHORT_SHA256
        or receipt["roster_sha256"] != roster_sha256
    ):
        raise RuntimeError("receipt cohort/roster SHA-256 does not match frozen inputs")
    mcm_inventory = read_mcm_scored_inventory(mcm_manifest_path)

    artifacts = receipt["artifact_sha256"]
    if not isinstance(artifacts, dict) or set(artifacts) != REQUIRED_ARTIFACTS:
        raise RuntimeError("receipt artifact SHA map does not match the fixed schema")
    artifact_paths = {
        "incart_cohorts_csv": cohort_csv,
        "unseal_roster_csv": roster_path,
        "mcm_label_free_manifest_csv": mcm_manifest_path,
    }
    for name, entry in artifacts.items():
        if not isinstance(name, str) or not isinstance(entry, dict):
            raise RuntimeError("receipt artifact entry schema is invalid")
        if set(entry) != {"path", "sha256"}:
            raise RuntimeError("receipt artifact entry does not match the fixed schema")
        expected_sha = entry["sha256"]
        if not isinstance(expected_sha, str) or not SHA256_RE.fullmatch(expected_sha.lower()):
            raise RuntimeError("receipt artifact SHA-256 is malformed")
        path = rooted_file(base_root, entry["path"])
        if sha256_file(path) != expected_sha.lower():
            raise RuntimeError("receipt artifact SHA-256 mismatch")
        if name in artifact_paths and path != artifact_paths[name].expanduser().resolve(strict=True):
            raise RuntimeError("receipt points to a different frozen cohort artifact")
    if (
        artifacts["incart_cohorts_csv"]["sha256"].lower() != EXPECTED_COHORT_SHA256
        or artifacts["unseal_roster_csv"]["sha256"].lower() != roster_sha256
    ):
        raise RuntimeError("receipt cohort artifact SHA-256 mismatch")

    expected_patients = {
        row["record_id"]: row["patient_id"] for row in cohort_rows
    }
    expected_cohorts = {
        row["record_id"]: row["cohort"] for row in cohort_rows
    }
    score_rows = receipt["score_files"]
    if not isinstance(score_rows, list) or not score_rows:
        raise RuntimeError("receipt score_files must be a nonempty array")
    expected_keys = {
        (dataset, record_id, method)
        for dataset, record_ids in (
            ("INCART", set(expected_patients)),
            ("MCM", set(mcm_inventory)),
        )
        for record_id in record_ids
        for method in P4_METHODS
    }
    seen_keys: set[tuple[str, str, str]] = set()
    rows_by_file: dict[Path, list[dict[str, Any]]] = {}
    for row in score_rows:
        if not isinstance(row, dict):
            raise RuntimeError("receipt score row must be an object")
        required_fields = {
            "dataset", "record_id", "method", "path", "sha256", "length", "finite"
        }
        if not required_fields.issubset(row):
            raise RuntimeError("receipt score row is missing required fields")
        dataset = row["dataset"]
        record_id = row["record_id"]
        method = row["method"]
        if (
            dataset not in {"INCART", "MCM"}
            or not isinstance(record_id, str)
            or not record_id
            or method not in P4_METHODS
        ):
            raise RuntimeError("receipt score identity is invalid")
        key = (dataset, record_id, method)
        if key in seen_keys:
            raise RuntimeError("duplicate record-method score row")
        seen_keys.add(key)
        if type(row["length"]) is not int or row["length"] <= 0:
            raise RuntimeError("receipt score length is missing or invalid")
        if row["finite"] is not True:
            raise RuntimeError("receipt does not attest finite scores")
        if not isinstance(row["sha256"], str) or not SHA256_RE.fullmatch(row["sha256"].lower()):
            raise RuntimeError("receipt score SHA-256 is malformed")

        if dataset == "INCART":
            if set(row) not in (
                required_fields | {"patient_id", "cohort"},
                required_fields | {"patient_id", "cohort", "array_key"},
            ):
                raise RuntimeError("INCART score row does not match the fixed schema")
            if record_id not in expected_patients:
                raise RuntimeError("unexpected INCART record in score receipt")
            if (
                "patient_id" not in row
                or normalize_patient_id(row["patient_id"]) != expected_patients[record_id]
                or row.get("cohort") != expected_cohorts[record_id]
                or row["length"] != S5_EVAL_END
            ):
                raise RuntimeError("INCART score patient/cohort/length mismatch")
        else:
            if set(row) not in (
                required_fields | {"domain"},
                required_fields | {"domain", "array_key"},
            ):
                raise RuntimeError("MCM score row does not match the fixed schema")
            if record_id not in mcm_inventory:
                raise RuntimeError("unexpected MCM record in score receipt")
            if (
                "domain" not in row
                or row["domain"] != mcm_inventory[record_id]["domain"]
                or row["length"] != mcm_inventory[record_id]["length"]
            ):
                raise RuntimeError("MCM score domain/length mismatch")

        path = rooted_file(base_root, row["path"])
        row["path"] = str(path)
        rows_by_file.setdefault(path, []).append(row)

    if seen_keys != expected_keys or len(score_rows) != len(expected_keys):
        raise RuntimeError("receipt record-method set is not the exact frozen universe")

    for path, file_rows in rows_by_file.items():
        expected_hashes = {row["sha256"].lower() for row in file_rows}
        if len(expected_hashes) != 1 or sha256_file(path) not in expected_hashes:
            raise RuntimeError("score file SHA-256 mismatch")
        for row in file_rows:
            values = read_score_array(path, row.get("array_key"))
            if len(values) != row["length"]:
                raise RuntimeError("score array length does not match receipt")
    return {
        "status": "PASS_RECEIPT",
        "score_rows": len(score_rows),
        "incart_records": len(expected_patients),
        "mcm_records": len(mcm_inventory),
        "methods_per_record": len(P4_METHODS),
        "cohort_sha256": EXPECTED_COHORT_SHA256,
        "roster_sha256": roster_sha256,
        "receipt_sha256": expected_receipt_sha256,
        "receipt_contents_parsed": True,
        "score_files_rehashed": len(rows_by_file),
        "score_arrays_finite_and_length_checked": len(score_rows),
    }


def command_unseal(args: argparse.Namespace) -> None:
    root = args.root.expanduser().resolve()
    cohort_csv = args.cohort_csv.expanduser().resolve()
    roster_path = args.record_list.expanduser().resolve()
    receipt_path = args.receipt.expanduser().resolve()
    base_root = args.base_root.expanduser().resolve()
    mcm_manifest_path = args.mcm_manifest.expanduser().resolve()
    output_dir = root / "unsealed_s5"

    if not root.is_dir():
        raise RuntimeError("S4_DATA root or frozen roster unavailable")
    if output_dir.exists():
        raise RuntimeError("S5 output already exists; refusing to overwrite")
    if not args.confirm_score_freeze:
        raise RuntimeError("explicit score-freeze authorization flag required")

    expected_list_hash = args.record_list_sha256.lower()
    expected_receipt_hash = args.receipt_sha256.lower()
    if not SHA256_RE.fullmatch(expected_list_hash) or not SHA256_RE.fullmatch(expected_receipt_hash):
        raise RuntimeError("expected SHA-256 argument malformed")
    if not GIT_COMMIT_RE.fullmatch(args.receipt_github_commit):
        raise RuntimeError("GitHub receipt commit identifier malformed")

    rows, roster_sha256 = derive_or_validate_roster(cohort_csv, roster_path)
    cohort_patient_ids = cohort_patient_id_map(cohort_csv)
    if roster_sha256 != expected_list_hash:
        raise RuntimeError("frozen record-list SHA-256 mismatch")
    check_frozen_protocol(root)

    # Mandatory receipt validation happens before reading any sealed labels.
    receipt_result = validate_score_receipt(
        receipt_path=receipt_path,
        expected_receipt_sha256=expected_receipt_hash,
        base_root=base_root,
        cohort_csv=cohort_csv,
        roster_path=roster_path,
        mcm_manifest_path=mcm_manifest_path,
    )
    manifest_path = annotation_hash_manifest(root)
    initial_annotation_manifest_hash = sha256_file(manifest_path)
    annotation_hashes = parse_annotation_hash_manifest(manifest_path)
    for row in rows:
        record_id = row["record_id"]
        annotation_path = root / "sealed/annotations" / f"{record_id}.atr"
        if (
            record_id not in annotation_hashes
            or not annotation_path.is_file()
            or sha256_file(annotation_path) != annotation_hashes[record_id]
        ):
            raise RuntimeError("requested sealed annotation hash verification failed")
    numeric_series = read_numeric_series(root)
    for row in rows:
        if row["record_id"] not in numeric_series:
            raise RuntimeError("requested record not present in frozen numeric inventory")

    os.umask(0o077)
    temporary = Path(tempfile.mkdtemp(prefix=".unsealed-s5-", dir=str(root)))
    try:
        label_dir = temporary / "labels"
        label_dir.mkdir(mode=0o700)
        output_hashes: dict[str, str] = {}
        for row in rows:
            record_id = row["record_id"]
            patient_id, numeric_hash = validate_numeric_record(
                root, record_id, numeric_series
            )
            if normalize_patient_id(patient_id) != cohort_patient_ids[record_id]:
                raise RuntimeError("numeric patient ID differs from frozen cohort")
            record_length = get_record_length(root, record_id)
            full_mask = convert_record_to_frozen_mask(root, record_id, record_length)
            labels = full_mask[:S5_EVAL_END].copy()
            if labels.shape != (S5_EVAL_END,):
                raise RuntimeError("S5 label crop length mismatch")
            output_path = label_dir / f"{record_id}.npz"
            output_hashes[f"labels/{record_id}.npz"] = save_s5_label(
                output_path,
                labels,
                record_id,
                patient_id,
            )
            # Recheck the label-free numeric input remained byte-identical.
            if sha256_file(root / "numeric_npz" / f"{record_id}.npz") != numeric_hash:
                raise RuntimeError("numeric NPZ changed during unseal")

        if sha256_file(roster_path) != expected_list_hash:
            raise RuntimeError("frozen record list changed during unseal")
        if sha256_file(receipt_path) != expected_receipt_hash:
            raise RuntimeError("score freeze receipt changed during unseal")
        receipt_result = validate_score_receipt(
            receipt_path=receipt_path,
            expected_receipt_sha256=expected_receipt_hash,
            base_root=base_root,
            cohort_csv=cohort_csv,
            roster_path=roster_path,
            mcm_manifest_path=mcm_manifest_path,
        )
        if sha256_file(manifest_path) != initial_annotation_manifest_hash:
            raise RuntimeError("annotation hash manifest changed during unseal")
        for row in rows:
            record_id = row["record_id"]
            if sha256_file(root / "sealed/annotations" / f"{record_id}.atr") != (
                annotation_hashes[record_id]
            ):
                raise RuntimeError("sealed annotation changed during unseal")

        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        cohort_counts = {
            "INCART-S": sum(row["cohort"] == "INCART-S" for row in rows),
            "INCART-P": sum(row["cohort"] == "INCART-P" for row in rows),
        }
        ledger_entry = {
            "event": "INCART_S5_LABEL_UNSEAL",
            "unseal_completed_at_utc": now,
            "record_list_sha256": expected_list_hash,
            "score_freeze_receipt_sha256": expected_receipt_hash,
            "receipt_github_commit": args.receipt_github_commit,
            "score_rows_reverified": receipt_result["score_rows"],
            "cohort_sha256": EXPECTED_COHORT_SHA256,
            "annotation_hash_manifest_sha256": initial_annotation_manifest_hash,
            "protocol_sha256": EXPECTED_PROTOCOL_SHA256,
            "record_count": len(rows),
            "cohort_record_counts": cohort_counts,
            "label_length": S5_EVAL_END,
            "label_file_sha256": output_hashes,
            "label_contents_logged": False,
        }
        (temporary / "ledger.jsonl").write_text(
            json.dumps(ledger_entry, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        temporary.rename(output_dir)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise

    print(
        f"INCART-S5 unseal complete records={len(rows)} "
        f"record_list_sha256={expected_list_hash} "
        f"receipt_sha256={expected_receipt_hash}"
    )


def add_root_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)


def add_frozen_input_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--cohort-csv", type=Path, default=DEFAULT_COHORT_CSV)
    parser.add_argument("--record-list", type=Path, default=DEFAULT_ROSTER)


def add_receipt_arguments(parser: argparse.ArgumentParser) -> None:
    add_frozen_input_arguments(parser)
    parser.add_argument("--base-root", type=Path, default=DEFAULT_BASE_ROOT)
    parser.add_argument("--mcm-manifest", type=Path, default=DEFAULT_MCM_MANIFEST)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--receipt-sha256", required=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    derive = subparsers.add_parser(
        "derive-roster",
        help="derive the frozen 34-S plus 16-P two-column roster",
    )
    derive.add_argument("--cohort-csv", type=Path, default=DEFAULT_COHORT_CSV)
    derive.add_argument("--output", type=Path, default=DEFAULT_ROSTER)
    derive.set_defaults(func=command_derive_roster)

    audit = subparsers.add_parser(
        "audit",
        help="validate the fixed S+P roster and hash its 50 sealed annotations",
    )
    add_root_argument(audit)
    add_frozen_input_arguments(audit)
    audit.add_argument("--output-json", type=Path)
    audit.set_defaults(func=command_audit)

    audit_manifest = subparsers.add_parser(
        "audit-manifest",
        help="hash-only audit of every sealed annotation listed in the manifest",
    )
    add_root_argument(audit_manifest)
    audit_manifest.add_argument("--output-json", type=Path)
    audit_manifest.set_defaults(func=command_audit_manifest)

    verify_receipt = subparsers.add_parser(
        "verify-receipt",
        help="verify the full INCART/MCM score-freeze receipt and all artifacts",
    )
    add_receipt_arguments(verify_receipt)
    verify_receipt.set_defaults(func=command_verify_receipt)

    dry_run = subparsers.add_parser(
        "dry-run",
        help="run annotation conversion on one Stage 4-exposed record and compare",
    )
    add_root_argument(dry_run)
    dry_run.add_argument("--cohort-csv", type=Path, default=DEFAULT_COHORT_CSV)
    dry_run.add_argument("--record-id", required=True)
    dry_run.set_defaults(func=command_dry_run)

    validate_exposed = subparsers.add_parser(
        "validate-exposed-conversions",
        help="run converter parity over all 25 Stage 4-exposed INCART records",
    )
    add_root_argument(validate_exposed)
    validate_exposed.add_argument("--cohort-csv", type=Path, default=DEFAULT_COHORT_CSV)
    validate_exposed.set_defaults(func=command_validate_exposed)

    unseal = subparsers.add_parser(
        "unseal",
        help="release fixed S+P only after full score receipt/cohort verification",
    )
    add_root_argument(unseal)
    add_receipt_arguments(unseal)
    unseal.add_argument("--record-list-sha256", required=True)
    unseal.add_argument("--receipt-github-commit", required=True)
    unseal.add_argument(
        "--confirm-score-freeze",
        action="store_true",
        help="confirm receipt is frozen and committed/pushed to GitHub",
    )
    unseal.set_defaults(func=command_unseal)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    try:
        args.func(args)
    except Exception as exc:
        # Never print exception text: it may contain paths, IDs, or annotation
        # parser details. Failure is fail-closed and emits no labels.
        print(
            f"INCART-S5 {args.command} failed ({type(exc).__name__}); "
            "no label details emitted",
            file=sys.stderr,
        )
        raise SystemExit(2) from None


if __name__ == "__main__":
    main()
