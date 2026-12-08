#!/usr/bin/env python3
"""Custodian-only INCART S5 label release, gated by frozen score manifest SHA.

This program has three separate operations:
  * audit: hash-only verification of sealed annotation files listed in a frozen
    record roster. It never parses .atr or label-array contents.
  * dry-run: verify the 40,000-point crop and NPZ serialization against one
    already-unsealed Stage 4 label. It never accesses sealed annotations.
  * unseal: only after the operator supplies the frozen record-list SHA and a
    score-manifest SHA that matches the existing manifest byte-for-byte.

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
DEFAULT_ROOT = Path.home() / "core2612/S4_DATA/confirm_incart_v1"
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
EXPECTED_NUMERIC_MANIFEST_SHA256 = (
    "67c3acb7ce58df7497793db9d69f80b773e57f6e116431bc32e537389c79b4fa"
)
EXPECTED_NUMERIC_SERIES_SHA256 = (
    "140366a457d8caca35751bf4392c325206067182b29e22cd6c81b24f6f134507"
)
EXPECTED_S_RECORDS = 34
EXPECTED_P_RECORDS = 16
EXPECTED_ALL_RECORDS = 75
EXPECTED_FS = 257.0
CROP_END = 77_100
S5_EVAL_END = 40_000
TRAIN_END = 15_420
RECORD_ID_RE = re.compile(r"^I[0-9]{2}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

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


def read_frozen_roster(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["record_id", "cohort"]:
            raise RuntimeError("record roster must have record_id,cohort columns")
        rows = list(reader)
    if not rows:
        raise RuntimeError("record roster is empty")
    seen: set[str] = set()
    for row in rows:
        record_id = row["record_id"].strip()
        cohort = row["cohort"].strip()
        if (
            not RECORD_ID_RE.fullmatch(record_id)
            or cohort not in {"INCART-S", "INCART-P"}
            or record_id in seen
        ):
            raise RuntimeError("invalid or duplicate record roster entry")
        row["record_id"] = record_id
        row["cohort"] = cohort
        seen.add(record_id)
    return rows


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


def convert_record_to_frozen_mask(
    root: Path,
    record_id: str,
    record_length: int,
) -> np.ndarray:
    """Stage 4 frozen WFDB/AAMI conversion; caller controls whether release is allowed."""
    try:
        sys.path.insert(0, str(root / "vendor"))
        import wfdb
    except ImportError as exc:
        raise RuntimeError("WFDB dependency unavailable") from exc

    annotation_path = root / "sealed/annotations" / f"{record_id}.atr"
    ann = wfdb.rdann(str(annotation_path.with_suffix("")), "atr")
    samples = np.asarray(ann.sample, dtype=np.int64)
    symbols = list(ann.symbol)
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


def get_record_length(root: Path, record_id: str) -> int:
    try:
        sys.path.insert(0, str(root / "vendor"))
        import wfdb
    except ImportError as exc:
        raise RuntimeError("WFDB dependency unavailable") from exc
    header = wfdb.rdheader(str(root / "raw" / record_id))
    return int(header.sig_len)


def command_audit(args: argparse.Namespace) -> None:
    root = args.root.expanduser().resolve()
    roster_path = args.record_list.expanduser().resolve()
    if not root.is_dir() or not roster_path.is_file():
        raise RuntimeError("S4_DATA root or frozen roster unavailable")
    rows = read_frozen_roster(roster_path)
    manifest_path = annotation_hash_manifest(root)
    result = hash_check_target_annotations(root, rows, manifest_path)
    result["status"] = "PASS_HASH_ONLY"
    result["record_list_sha256"] = sha256_file(roster_path)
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


def command_dry_run(args: argparse.Namespace) -> None:
    root = args.root.expanduser().resolve()
    reference_dir = root / "unsealed/labels"
    if not reference_dir.is_dir():
        raise RuntimeError("Stage 4 unsealed reference labels unavailable")
    if not RECORD_ID_RE.fullmatch(args.record_id):
        raise RuntimeError("dry-run requires exactly one valid Stage 4 record ID")
    candidates = [
        path for path in reference_dir.glob(f"{args.record_id}.*")
        if path.suffix == ".npz"
    ]
    if len(candidates) != 1:
        raise RuntimeError("dry-run reference is missing or ambiguous")
    reference_path = candidates[0]
    record_id = reference_path.stem
    with np.load(reference_path, allow_pickle=False) as saved:
        if not {"label", "record_id", "patient_id"}.issubset(saved.files):
            raise RuntimeError("Stage 4 reference NPZ schema mismatch")
        reference = np.asarray(saved["label"])
        reference_id = str(saved["record_id"].item())
        patient_id = int(saved["patient_id"].item())
    if reference_id != record_id:
        raise RuntimeError("Stage 4 reference record ID mismatch")
    if (
        reference.shape != (CROP_END,)
        or not np.isin(reference, (0, 1)).all()
    ):
        raise RuntimeError("Stage 4 reference label shape or encoding mismatch")
    cropped = reference[:S5_EVAL_END].copy()
    if cropped.shape != (S5_EVAL_END,):
        raise RuntimeError("Stage 4 reference is too short for the S5 crop")

    # Exercise S5's NPZ serialization and compare every point against the
    # already-unsealed Stage 4 reference. Do not access sealed annotations.
    buffer = io.BytesIO()
    np.savez_compressed(
        buffer,
        label=cropped,
        record_id=np.asarray(record_id),
        patient_id=np.asarray(patient_id, dtype=np.int16),
    )
    buffer.seek(0)
    with np.load(buffer, allow_pickle=False) as saved:
        serialized = np.asarray(saved["label"])
        serialized_id = str(saved["record_id"].item())
        serialized_patient_id = int(saved["patient_id"].item())
    if (
        serialized_id != record_id
        or serialized_patient_id != patient_id
        or serialized.shape != (S5_EVAL_END,)
        or not np.array_equal(serialized, reference[:S5_EVAL_END])
    ):
        raise RuntimeError("dry-run S5 crop differs pointwise from Stage 4 labels")
    print("dry-run-pass stage4-label-prefix-and-s5-npz-match")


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


def command_unseal(args: argparse.Namespace) -> None:
    root = args.root.expanduser().resolve()
    roster_path = args.record_list.expanduser().resolve()
    score_manifest_path = args.score_manifest.expanduser().resolve()
    output_dir = root / "unsealed_s5"

    if not root.is_dir() or not roster_path.is_file():
        raise RuntimeError("S4_DATA root or frozen roster unavailable")
    if not score_manifest_path.is_file():
        raise RuntimeError("score freeze manifest missing")
    if output_dir.exists():
        raise RuntimeError("S5 output already exists; refusing to overwrite")
    if not args.confirm_score_freeze:
        raise RuntimeError("explicit score-freeze authorization flag required")

    expected_list_hash = args.record_list_sha256.lower()
    expected_score_hash = args.score_manifest_sha256.lower()
    if not SHA256_RE.fullmatch(expected_list_hash) or not SHA256_RE.fullmatch(
        expected_score_hash
    ):
        raise RuntimeError("expected SHA-256 argument malformed")

    if sha256_file(roster_path) != expected_list_hash:
        raise RuntimeError("frozen record-list SHA-256 mismatch")
    if sha256_file(score_manifest_path) != expected_score_hash:
        raise RuntimeError("score freeze manifest SHA-256 mismatch")
    check_frozen_protocol(root)

    rows = read_frozen_roster(roster_path)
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
        for row in rows:
            record_id = row["record_id"]
            patient_id, numeric_hash = validate_numeric_record(
                root, record_id, numeric_series
            )
            record_length = get_record_length(root, record_id)
            full_mask = convert_record_to_frozen_mask(root, record_id, record_length)
            labels = full_mask[:S5_EVAL_END].copy()
            if labels.shape != (S5_EVAL_END,):
                raise RuntimeError("S5 label crop length mismatch")
            output_path = label_dir / f"{record_id}.npz"
            np.savez_compressed(
                output_path,
                label=labels,
                record_id=np.asarray(record_id),
                patient_id=np.asarray(patient_id, dtype=np.int16),
            )
            # Recheck the label-free numeric input remained byte-identical.
            if sha256_file(root / "numeric_npz" / f"{record_id}.npz") != numeric_hash:
                raise RuntimeError("numeric NPZ changed during unseal")

        if sha256_file(roster_path) != expected_list_hash:
            raise RuntimeError("frozen record list changed during unseal")
        if sha256_file(score_manifest_path) != expected_score_hash:
            raise RuntimeError("score freeze manifest changed during unseal")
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
            "score_freeze_manifest_sha256": expected_score_hash,
            "annotation_hash_manifest_sha256": initial_annotation_manifest_hash,
            "protocol_sha256": EXPECTED_PROTOCOL_SHA256,
            "record_count": len(rows),
            "cohort_record_counts": cohort_counts,
            "label_length": S5_EVAL_END,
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
        f"score_manifest_sha256={expected_score_hash}"
    )


def add_root_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    audit = subparsers.add_parser(
        "audit",
        help="hash-only audit of the 34 INCART-S and 16 INCART-P roster entries",
    )
    add_root_argument(audit)
    audit.add_argument("--record-list", type=Path, required=True)
    audit.add_argument("--output-json", type=Path)
    audit.set_defaults(func=command_audit)

    audit_manifest = subparsers.add_parser(
        "audit-manifest",
        help="hash-only audit of every sealed annotation listed in the manifest",
    )
    add_root_argument(audit_manifest)
    audit_manifest.add_argument("--output-json", type=Path)
    audit_manifest.set_defaults(func=command_audit_manifest)

    dry_run = subparsers.add_parser(
        "dry-run",
        help="verify the S5 crop/NPZ against one already-unsealed Stage 4 mask",
    )
    add_root_argument(dry_run)
    dry_run.add_argument("--record-id", required=True)
    dry_run.set_defaults(func=command_dry_run)

    unseal = subparsers.add_parser(
        "unseal",
        help="release only frozen IDs after a matching score-manifest SHA gate",
    )
    add_root_argument(unseal)
    unseal.add_argument("--record-list", type=Path, required=True)
    unseal.add_argument("--record-list-sha256", required=True)
    unseal.add_argument("--score-manifest", type=Path, required=True)
    unseal.add_argument("--score-manifest-sha256", required=True)
    unseal.add_argument(
        "--confirm-score-freeze",
        action="store_true",
        help="explicitly acknowledge the score manifest is frozen",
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
