#!/usr/bin/env python3
"""Custodian-only EDB P5 label release, gated by a GitHub-frozen score receipt.

This tool is intentionally fail-closed. It requires Owner authorization, a
passing P5 development gate, the exact eligible roster, the pushed receipt
SHA/commit, all frozen score files, and the frozen complete ST/T signature
codebook before it reads any .atr. Unit tests use synthetic inputs only.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import hmac
import json
import os
import re
import shutil
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["NUMBA_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import numpy as np

from wfdb_st_episode_labels import (
    Annotation,
    EpisodeStructureError,
    LabelContractBlocked,
    SignatureCodebook,
    episode_labels,
    load_codebook_object,
)
from edb_owner_authorization import require_owner_authorization


DEFAULT_ROOT = Path.home() / "core2612/S5_DATA/edb_custody"
DEFAULT_ROSTER = DEFAULT_ROOT / "metadata/edb_p5_roster_v1.csv"
DEFAULT_SCORE_ROOT = Path.home() / "core2612/S5_DATA/edb_p5_score_freeze"
DEFAULT_RECEIPT = DEFAULT_SCORE_ROOT / "edb_p5_freeze_receipt_v1.json"
DEFAULT_CODEBOOK = DEFAULT_ROOT / "metadata/edb_st_t_codebook_v1.json"
OUTPUT_DIRNAME = "unsealed_p5"
RECORD_COUNT = 90
SUBJECT_GROUP_COUNT = 79
RECORD_LENGTH = 1_800_000
SEGMENT_LENGTH = 40_000
SEGMENT_COUNT = 45
SAMPLE_RATE_HZ = 250.0
MIN_INDEPENDENT_GROUPS = 30
EXTERNAL_CLAIM_CLASSIFICATION = "TRANSFER_EDB"
HMAC_PREFIX = "EDB-HMAC-SHA256:"
HMAC_RE = re.compile(r"^EDB-HMAC-SHA256:([0-9a-f]{64})$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
GIT_COMMIT_RE = re.compile(r"^[0-9a-f]{7,40}$")
GIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
RAW_RECORD_ID_RE = re.compile(r"(?i)(?:^|[^a-z0-9])e[0-9]{4}(?:[^a-z0-9]|$)")
ROSTER_FIELDS = (
    "record_hmac",
    "subject_group_hmac",
    "lead_class_hmac",
    "e1b_validation_receipt_sha256",
    "e1b_validation_status",
    "e1b_validation_evidence",
    "label_contract_status",
    "current_training_lineage",
    "current_training_evidence",
    "historical_development_exposure",
    "historical_exposure_evidence",
    "eligible",
    "reason",
)
P5_METHODS = (
    "EGR-old",
    "RR-gate-only",
    "RR-shuffle",
    "EGR-RR",
    "APP",
    "PCW_x30",
    "RAW_x30",
    "PCW_k3",
    "RAW_k3",
    "FIXED",
    "FUSE2",
    "TD-k3",
    "LBO-k3",
)
RECEIPT_FIELDS = {
    "schema_version",
    "dataset",
    "record_length",
    "segment_length",
    "segment_count",
    "roster_sha256",
    "annotation_codebook_sha256",
    "converter_sha256",
    "unseal_tool_sha256",
    "methods",
    "score_files",
}
RECEIPT_SCHEMA_VERSION = "EDB_P5_SCORE_FREEZE_RECEIPT_V2"


class RecordReject(Exception):
    """A record-level, non-identifying fail-closed exclusion category."""

    def __init__(
        self,
        category: str,
        *,
        recognized_target_marker: bool | None = None,
    ):
        super().__init__(category)
        self.category = category
        self.recognized_target_marker = recognized_target_marker


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def hmac_hex(key: bytes, domain: bytes, value: str) -> str:
    return hmac.new(
        key,
        domain + value.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise RuntimeError("duplicate JSON key")
        result[key] = value
    return result


def load_json_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=reject_duplicate_json_keys,
            parse_constant=lambda _: (_ for _ in ()).throw(
                RuntimeError("invalid JSON constant")
            ),
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError("invalid or missing JSON artifact") from exc
    if not isinstance(value, dict):
        raise RuntimeError("JSON artifact must be an object")
    return value


def _lead_class_hmac_from_signal_line(signal_line: str, key: bytes) -> str:
    fields = signal_line.split()
    if len(fields) < 2:
        raise ValueError("invalid signal line")
    description_start = 8 if len(fields) > 8 and fields[7].isdigit() else 7
    lead_class = " ".join(fields[description_start:]).strip().casefold()
    if not lead_class:
        lead_class = "__NO_SIGNAL0_DESCRIPTION__"
    return hmac_hex(key, b"edb-lead-class\x00", lead_class)


def read_signal0_header(
    path: Path,
    key: bytes,
    expected_record_id: str | None = None,
) -> tuple[str, float, int]:
    """Read only the record line and signal-0 line; never read comments."""
    try:
        with path.open("r", encoding="ascii", errors="strict") as stream:
            record_line = ""
            while not record_line:
                line = stream.readline()
                if not line:
                    raise ValueError("missing record line")
                if line.lstrip().startswith("#") or not line.strip():
                    continue
                record_line = line.strip()
            record_fields = record_line.split()
            if len(record_fields) < 4:
                raise ValueError("invalid record line")
            header_id = Path(record_fields[0]).name
            if header_id.endswith(".hea"):
                header_id = header_id[:-4]
            if expected_record_id is not None and header_id != expected_record_id:
                raise ValueError("record line identity mismatch")
            if int(record_fields[1]) < 1:
                raise ValueError("record has no signal 0")
            fs_hz = float(record_fields[2].split("/")[0])
            sig_len = int(record_fields[3])
            signal_line = ""
            while not signal_line:
                line = stream.readline()
                if not line:
                    raise ValueError("missing signal-0 line")
                if line.lstrip().startswith("#") or not line.strip():
                    continue
                signal_line = line.strip()
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise RecordReject("HEADER_STRUCTURE_FAILURE") from exc
    try:
        lead_hmac = _lead_class_hmac_from_signal_line(signal_line, key)
    except ValueError as exc:
        raise RecordReject("HEADER_STRUCTURE_FAILURE") from exc
    return lead_hmac, fs_hz, sig_len


def read_custody_index(
    root: Path,
    key: bytes,
    *,
    enforce_formal_counts: bool = True,
    expected_length: int = RECORD_LENGTH,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    meta = root / "metadata"
    records_path = meta / "RECORDS"
    graph_path = root / "inputs/edb_subject_graph_v1.csv"
    schema_path = meta / "header_schema_v1.json"
    e1b_validation_path = meta / "e1b_signal_validation_v1.json"
    codebook_path = meta / "edb_st_t_codebook_v1.json"
    vocabulary_scan_path = meta / "edb_st_t_vocabulary_scan_v1.json"
    if not all(path.is_file() for path in (
        records_path,
        graph_path,
        schema_path,
        e1b_validation_path,
        codebook_path,
        vocabulary_scan_path,
    )):
        raise RuntimeError("custody metadata inventory missing")
    try:
        e1b_validation = json.loads(e1b_validation_path.read_text(encoding="utf-8"))
        codebook = json.loads(codebook_path.read_text(encoding="utf-8"))
        vocabulary_scan = json.loads(vocabulary_scan_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError("E1-B/ST-T validation metadata invalid") from exc
    if (
        e1b_validation.get("schema_version") != "EDB_E1B_SIGNAL_VALIDATION_V1"
        or e1b_validation.get("label_contract_status") != "COVERAGE_COMPLETE"
        or codebook.get("status") != "FROZEN"
        or vocabulary_scan.get("contract_status") != "COVERAGE_COMPLETE"
        or e1b_validation.get("header_schema_sha256")
        != sha256_file(schema_path)
        or e1b_validation.get("codebook_sha256") != sha256_file(codebook_path)
        or e1b_validation.get("vocabulary_scan_sha256")
        != sha256_file(vocabulary_scan_path)
    ):
        raise RuntimeError("LABEL_CONTRACT_BLOCKED or E1-B validation hash mismatch")

    record_ids = [
        line.strip()
        for line in records_path.read_text(encoding="ascii").splitlines()
        if line.strip()
    ]
    if (
        (enforce_formal_counts and len(record_ids) != RECORD_COUNT)
        or len(set(record_ids)) != len(record_ids)
        or any(
            not record_id
            or "/" in record_id
            or "\\" in record_id
            or (enforce_formal_counts and not re.fullmatch(r"e[0-9]{4}", record_id))
            for record_id in record_ids
        )
    ):
        raise RuntimeError("custody record inventory mismatch")

    with graph_path.open(newline="", encoding="utf-8-sig") as stream:
        graph_rows = list(csv.DictReader(stream))
    if len(graph_rows) != len(record_ids):
        raise RuntimeError("custody subject graph mismatch")
    graph_by_id = {row.get("record_id", ""): row for row in graph_rows}
    if len(graph_by_id) != len(record_ids) or set(graph_by_id) != set(record_ids):
        raise RuntimeError("custody graph/record inventory mismatch")
    exposure_counts = Counter(row.get("reviewer_exposure", "") for row in graph_rows)
    if enforce_formal_counts and exposure_counts != Counter(
        {"NO_SPECIFIC_UNIT_IDENTIFIED": 89, "YES_REVIEWER_PREVIEW": 1}
    ):
        raise RuntimeError("custody exposure metadata differs from frozen E1")
    if not enforce_formal_counts and any(
        value not in {"NO_SPECIFIC_UNIT_IDENTIFIED", "YES_REVIEWER_PREVIEW"}
        for value in exposure_counts
    ):
        raise RuntimeError("synthetic custody exposure metadata invalid")
    exposed_groups = {
        row["subject_group_id"]
        for row in graph_rows
        if row["reviewer_exposure"] == "YES_REVIEWER_PREVIEW"
    }
    if (
        (enforce_formal_counts and len(exposed_groups) != 1)
        or (not enforce_formal_counts and len(exposed_groups) > 1)
    ):
        raise RuntimeError("custody exposure-group count mismatch")
    validation_rows = e1b_validation.get("records")
    if not isinstance(validation_rows, list) or len(validation_rows) != len(record_ids):
        raise RuntimeError("E1-B validation/custody record inventory mismatch")
    validation_by_hmac = {
        row.get("record_hmac"): row
        for row in validation_rows
        if isinstance(row, dict)
    }
    if len(validation_by_hmac) != len(record_ids):
        raise RuntimeError("E1-B validation HMAC inventory mismatch")
    e1b_validation_sha = sha256_file(e1b_validation_path)
    qtdb_lineage_groups = {
        row["subject_group_id"]
        for row in graph_rows
        if (
            "CONFIRMED_EDB_RECORD_DERIVED_INTO_QTDB"
            in row.get("qtdb_relation", "")
            or "SAME_SUBJECT_AS_QTDB_DERIVED_RECORD"
            in row.get("qtdb_relation", "")
        )
    }
    qtdb_lineage_records = sum(
        row.get("subject_group_id") in qtdb_lineage_groups for row in graph_rows
    )
    if enforce_formal_counts and (
        len(qtdb_lineage_groups) != 30
        or qtdb_lineage_records != 38
        or len(exposed_groups) != 1
    ):
        raise RuntimeError("custody E1-D evidence inventory differs from audit")

    try:
        schema_rows = json.loads(schema_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError("custody header schema manifest invalid") from exc
    if not isinstance(schema_rows, list) or len(schema_rows) != len(record_ids):
        raise RuntimeError("custody header schema inventory mismatch")
    schema_by_id = {
        str(row.get("record_id", "")): row
        for row in schema_rows
        if isinstance(row, dict)
    }
    if len(schema_by_id) != len(record_ids) or set(schema_by_id) != set(record_ids):
        raise RuntimeError("custody schema/record inventory mismatch")

    expected_rows: list[dict[str, Any]] = []
    private_by_record_hmac: dict[str, dict[str, Any]] = {}
    for record_id in record_ids:
        graph = graph_by_id[record_id]
        schema = schema_by_id[record_id]
        subject_id = graph.get("subject_group_id", "")
        if not subject_id:
            raise RuntimeError("custody subject identity missing")
        record_hmac = HMAC_PREFIX + hmac_hex(key, b"edb-record\x00", record_id)
        group_hmac = HMAC_PREFIX + hmac_hex(
            key, b"edb-subject-group\x00", subject_id
        )
        lead_hex = str(schema.get("lead_class_hmac", ""))
        if not SHA256_RE.fullmatch(lead_hex):
            raise RuntimeError("custody lead-class HMAC missing")
        lead_hmac = HMAC_PREFIX + lead_hex
        validation = validation_by_hmac.get(record_hmac)
        if validation is None:
            raise RuntimeError("E1-B validation lacks a roster record")
        try:
            fs_hz = float(schema["fs_hz"])
            sig_len = int(schema["sig_len"])
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError("custody header dimensions invalid") from exc
        training_status = "UNKNOWN"
        training_evidence = (
            "NO_EDB_SUBJECT_TO_P5_TRAINING_GROUP_CROSSWALK; "
            "FROZEN_P5_MANIFEST_IDENTIFIES_SOURCE_GROUPS_ONLY"
        )
        if graph["reviewer_exposure"] == "YES_REVIEWER_PREVIEW":
            exposure_status = "EXPOSED"
            exposure_evidence = (
                "REVIEWER_PREVIEW_CONFIRMED_IN_E1D_GRAPH_AND_R1"
            )
        elif subject_id in qtdb_lineage_groups:
            exposure_status = "UNKNOWN"
            exposure_evidence = (
                "EDB_QTDB_LINEAGE_CONFIRMED_BUT_EXACT_USED_UCR_ROOT_AND_"
                "METHOD_USE_JOIN_UNRESOLVED"
            )
        else:
            exposure_status = "UNKNOWN"
            exposure_evidence = (
                "STAGE3_STAGE4_SOURCE_FAMILY_PERSON_LEVEL_JOIN_UNCLOSED; "
                "VERIFIED_UNEXPOSED_NOT_ESTABLISHED"
            )
        reasons = []
        if fs_hz != SAMPLE_RATE_HZ:
            reasons.append("SAMPLING_RATE_MISMATCH")
        if sig_len != expected_length:
            reasons.append("SIGNAL_LENGTH_MISMATCH")
        e1b_ok = (
            validation.get("signal0_format_decoded") is True
            and validation.get("physical_units_decoded") is True
            and validation.get("episode_channel_matches_signal0") is True
            and validation.get("sampling_rate_hz") == SAMPLE_RATE_HZ
            and validation.get("signal_length_samples") == expected_length
            and fs_hz == SAMPLE_RATE_HZ
            and sig_len == expected_length
        )
        if not e1b_ok:
            reasons.append("E1B_SIGNAL0_DECODE_OR_CHANNEL_VALIDATION_FAILED")
        e1b_status = "PASS" if e1b_ok else "FAIL"
        e1b_evidence = (
            "SIGNAL0_FORMAT_PHYSICAL_UNITS_RATE_LENGTH_AND_TARGET_CHANNEL_CHECKED"
        )
        if training_status == "OVERLAP":
            reasons.append("E1D_CURRENT_TRAINING_LINEAGE_OVERLAP")
        if exposure_status == "EXPOSED":
            reasons.append("REVIEWER_EXPOSED_LTSTDB_HEADER_GROUP")
        eligible = not reasons
        public_row = {
            "record_hmac": record_hmac,
            "subject_group_hmac": group_hmac,
            "lead_class_hmac": lead_hmac,
            "e1b_validation_receipt_sha256": e1b_validation_sha,
            "e1b_validation_status": e1b_status,
            "e1b_validation_evidence": e1b_evidence,
            "label_contract_status": "COVERAGE_COMPLETE",
            "current_training_lineage": training_status,
            "current_training_evidence": training_evidence,
            "historical_development_exposure": exposure_status,
            "historical_exposure_evidence": exposure_evidence,
            "eligible": "TRUE" if eligible else "FALSE",
            "reason": ";".join(reasons) if reasons else "NONE",
        }
        expected_rows.append(public_row)
        private_by_record_hmac[record_hmac] = {
            "record_id": record_id,
            "subject_group_hmac": group_hmac,
            "lead_class_hmac": lead_hmac,
            "current_training_lineage": training_status,
            "historical_development_exposure": exposure_status,
            "eligible": eligible,
        }

    if enforce_formal_counts and (
        len({row["subject_group_hmac"] for row in expected_rows})
        != SUBJECT_GROUP_COUNT
    ):
        raise RuntimeError("custody subject-group count mismatch")
    return expected_rows, private_by_record_hmac


def load_and_validate_roster(
    *,
    root: Path,
    roster_path: Path,
    key: bytes,
    expected_sha256: str,
    enforce_formal_counts: bool = True,
    expected_length: int = RECORD_LENGTH,
) -> tuple[list[dict[str, str]], dict[str, dict[str, Any]], str]:
    expected_sha256 = expected_sha256.lower()
    if not SHA256_RE.fullmatch(expected_sha256):
        raise RuntimeError("roster SHA-256 argument malformed")
    if not roster_path.is_file() or sha256_file(roster_path) != expected_sha256:
        raise RuntimeError("frozen roster missing or SHA-256 mismatch")

    with roster_path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != list(ROSTER_FIELDS):
            raise RuntimeError("roster schema mismatch")
        rows = list(reader)
    if any(set(row) != set(ROSTER_FIELDS) for row in rows):
        raise RuntimeError("roster row schema mismatch")
    expected_rows, private_index = read_custody_index(
        root,
        key,
        enforce_formal_counts=enforce_formal_counts,
        expected_length=expected_length,
    )
    expected_by_hmac = {row["record_hmac"]: row for row in expected_rows}
    actual_by_hmac: dict[str, dict[str, str]] = {}
    for row in rows:
        for field in ("record_hmac", "subject_group_hmac", "lead_class_hmac"):
            if not HMAC_RE.fullmatch(row[field]):
                raise RuntimeError("roster HMAC field malformed")
        if row["record_hmac"] in actual_by_hmac:
            raise RuntimeError("duplicate roster record HMAC")
        actual_by_hmac[row["record_hmac"]] = row
    if set(actual_by_hmac) != set(expected_by_hmac):
        raise RuntimeError("roster record universe differs from custody inventory")
    for record_hmac, expected in expected_by_hmac.items():
        if actual_by_hmac[record_hmac] != expected:
            raise RuntimeError("roster row differs from frozen custody metadata")

    eligible_rows = [row for row in rows if row["eligible"] == "TRUE"]
    if any(row["eligible"] not in {"TRUE", "FALSE"} for row in rows):
        raise RuntimeError("roster eligibility value invalid")
    if enforce_formal_counts and (
        len(rows) != RECORD_COUNT
        or len({row["subject_group_hmac"] for row in rows}) != SUBJECT_GROUP_COUNT
    ):
        raise RuntimeError("roster counts differ from formal E1")
    if any(
        row["current_training_lineage"]
        not in {"VERIFIED_DISJOINT", "OVERLAP", "UNKNOWN"}
        or row["historical_development_exposure"]
        not in {"VERIFIED_UNEXPOSED", "EXPOSED", "UNKNOWN"}
        for row in rows
    ):
        raise RuntimeError("roster E1-E status value invalid")
    return rows, private_index, expected_sha256


def load_codebook(path: Path, expected_sha256: str) -> SignatureCodebook:
    if not SHA256_RE.fullmatch(expected_sha256.lower()):
        raise RuntimeError("annotation-codebook SHA-256 argument malformed")
    if not path.is_file() or sha256_file(path) != expected_sha256.lower():
        raise RuntimeError("frozen ST/T codebook missing or SHA mismatch")
    value = load_json_object(path)
    try:
        codebook = load_codebook_object(value)
    except ValueError as exc:
        raise RuntimeError("ST/T codebook schema or rule invalid") from exc
    if not codebook.frozen:
        raise RuntimeError("LABEL_CONTRACT_BLOCKED")
    return codebook


def parse_annotation_hashes(
    root: Path,
    *,
    expected_count: int = RECORD_COUNT,
    enforce_record_ids: bool = True,
) -> tuple[dict[str, str], Path, str]:
    path = root / "metadata/annotation_hashes.sha256.json"
    if not path.is_file():
        raise RuntimeError("annotation hash manifest missing")
    digest = sha256_file(path)
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError("annotation hash manifest invalid") from exc
    if not isinstance(rows, list) or len(rows) != expected_count:
        raise RuntimeError("annotation hash inventory mismatch")
    result: dict[str, str] = {}
    for row in rows:
        if (
            not isinstance(row, dict)
            or not isinstance(row.get("record_id"), str)
            or not row["record_id"]
            or (
                enforce_record_ids
                and not re.fullmatch(r"e[0-9]{4}", row["record_id"])
            )
            or "/" in row["record_id"]
            or "\\" in row["record_id"]
            or not isinstance(row.get("sha256"), str)
            or not SHA256_RE.fullmatch(row["sha256"])
            or row["record_id"] in result
        ):
            raise RuntimeError("annotation hash entry invalid")
        result[row["record_id"]] = row["sha256"]
    return result, path, digest


def load_receipt(path: Path, expected_sha256: str) -> dict[str, Any]:
    expected_sha256 = expected_sha256.lower()
    if not SHA256_RE.fullmatch(expected_sha256):
        raise RuntimeError("receipt SHA-256 argument malformed")
    if not path.is_file() or sha256_file(path) != expected_sha256:
        raise RuntimeError("frozen score receipt missing or SHA-256 mismatch")
    value = load_json_object(path)
    if set(value) != RECEIPT_FIELDS:
        raise RuntimeError("score receipt schema mismatch")
    if (
        value["schema_version"] != RECEIPT_SCHEMA_VERSION
        or value["dataset"] != "EDB"
    ):
        raise RuntimeError("score receipt identity/version mismatch")
    return value


def verify_github_receipt(
    *,
    repository: str,
    path: str,
    commit: str,
    expected_sha256: str,
) -> str:
    """Fetch the exact receipt at a published GitHub commit and hash its bytes."""
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository):
        raise RuntimeError("GitHub repository identifier malformed")
    if (
        not path
        or path.startswith("/")
        or "\\" in path
        or ".." in Path(path).parts
    ):
        raise RuntimeError("GitHub receipt path malformed")
    if not GIT_COMMIT_RE.fullmatch(commit):
        raise RuntimeError("GitHub receipt commit identifier malformed")
    if not SHA256_RE.fullmatch(expected_sha256.lower()):
        raise RuntimeError("GitHub receipt SHA-256 argument malformed")

    base_url = f"https://api.github.com/repos/{repository}"
    headers = {
        "User-Agent": "tsrd-edb-score-freeze-verifier/1.0",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    commit_request = urllib.request.Request(
        f"{base_url}/commits/{urllib.parse.quote(commit, safe='')}",
        headers={**headers, "Accept": "application/vnd.github+json"},
    )
    try:
        with urllib.request.urlopen(commit_request, timeout=30) as response:
            commit_payload = json.loads(response.read().decode("utf-8"))
    except (
        OSError,
        UnicodeDecodeError,
        json.JSONDecodeError,
        urllib.error.URLError,
    ) as exc:
        raise RuntimeError("GitHub-frozen receipt could not be verified") from exc
    if (
        not isinstance(commit_payload, dict)
        or not isinstance(commit_payload.get("sha"), str)
        or not GIT_SHA_RE.fullmatch(commit_payload["sha"])
        or not commit_payload["sha"].startswith(commit.lower())
    ):
        raise RuntimeError("GitHub reference did not resolve to the expected commit")

    encoded_path = urllib.parse.quote(path, safe="/")
    receipt_url = (
        f"{base_url}/contents/{encoded_path}"
        f"?ref={urllib.parse.quote(commit_payload['sha'], safe='')}"
    )
    receipt_request = urllib.request.Request(
        receipt_url,
        headers={**headers, "Accept": "application/vnd.github.raw+json"},
    )
    try:
        with urllib.request.urlopen(receipt_request, timeout=30) as response:
            remote_bytes = response.read()
    except (OSError, urllib.error.URLError) as exc:
        raise RuntimeError("GitHub-frozen receipt could not be verified") from exc
    remote_sha256 = hashlib.sha256(remote_bytes).hexdigest()
    if remote_sha256 != expected_sha256.lower():
        raise RuntimeError("GitHub receipt SHA-256 mismatch")
    return remote_sha256


def _score_file_path(score_root: Path, relative: Any) -> Path:
    if not isinstance(relative, str) or not relative.strip():
        raise RuntimeError("score path missing")
    if RAW_RECORD_ID_RE.search(relative):
        raise RuntimeError("score path contains a raw record identifier")
    try:
        root = score_root.resolve(strict=True)
        candidate = Path(relative)
        resolved = (
            candidate if candidate.is_absolute() else root / candidate
        ).resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise RuntimeError("score artifact missing or path invalid") from exc
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise RuntimeError("score path escapes frozen score root") from exc
    if not resolved.is_file() or resolved.stat().st_size == 0:
        raise RuntimeError("score artifact missing or empty")
    return resolved


def read_score_array(path: Path, array_key: Any) -> np.ndarray:
    try:
        loaded = np.load(path, allow_pickle=False)
        if isinstance(loaded, np.ndarray):
            if array_key not in (None, ""):
                raise RuntimeError("NPY score must not declare an array key")
            values = loaded
        else:
            if not isinstance(array_key, str) or not array_key:
                loaded.close()
                raise RuntimeError("NPZ score requires an array key")
            with loaded:
                if array_key not in loaded.files:
                    raise RuntimeError("score array key missing")
                values = np.asarray(loaded[array_key])
    except (OSError, ValueError, EOFError) as exc:
        raise RuntimeError("score array cannot be loaded") from exc
    values = np.asarray(values)
    if (
        values.ndim != 1
        or values.dtype.kind not in "fiu"
        or values.size == 0
        or not np.isfinite(values).all()
    ):
        raise RuntimeError("score array must be nonempty, 1-D, numeric, and finite")
    return values


def validate_score_receipt(
    *,
    receipt_path: Path,
    expected_receipt_sha256: str,
    score_root: Path,
    roster_rows: list[dict[str, str]],
    expected_roster_sha256: str,
    codebook_path: Path,
    expected_codebook_sha256: str,
    expected_length: int = RECORD_LENGTH,
    segment_length: int = SEGMENT_LENGTH,
    segment_count: int = SEGMENT_COUNT,
    converter_path: Path | None = None,
    unseal_tool_path: Path | None = None,
) -> dict[str, Any]:
    receipt = load_receipt(receipt_path, expected_receipt_sha256)
    if (
        expected_length <= 0
        or segment_length <= 0
        or segment_count <= 0
        or segment_length * segment_count != expected_length
    ):
        raise RuntimeError("record/segment dimensions are inconsistent")
    if (
        type(receipt["record_length"]) is not int
        or receipt["record_length"] != expected_length
        or type(receipt["segment_length"]) is not int
        or receipt["segment_length"] != segment_length
        or type(receipt["segment_count"]) is not int
        or receipt["segment_count"] != segment_count
    ):
        raise RuntimeError("score receipt fixed-segment contract mismatch")
    if (
        receipt["roster_sha256"] != expected_roster_sha256.lower()
        or not SHA256_RE.fullmatch(str(receipt["roster_sha256"]))
    ):
        raise RuntimeError("score receipt roster SHA-256 mismatch")
    if (
        receipt["annotation_codebook_sha256"] != expected_codebook_sha256.lower()
        or not SHA256_RE.fullmatch(
            str(receipt["annotation_codebook_sha256"])
        )
        or not codebook_path.is_file()
        or sha256_file(codebook_path) != expected_codebook_sha256.lower()
    ):
        raise RuntimeError("score receipt ST/T codebook SHA-256 mismatch")
    converter_path = converter_path or Path(__file__).with_name(
        "wfdb_st_episode_labels.py"
    )
    unseal_tool_path = unseal_tool_path or Path(__file__).resolve()
    for key, path in (
        ("converter_sha256", converter_path),
        ("unseal_tool_sha256", unseal_tool_path),
    ):
        expected = receipt[key]
        if (
            not isinstance(expected, str)
            or not SHA256_RE.fullmatch(expected)
            or not path.is_file()
            or sha256_file(path) != expected
        ):
            raise RuntimeError("score receipt code artifact SHA-256 mismatch")
    if receipt["methods"] != list(P5_METHODS):
        raise RuntimeError("score receipt method universe mismatch")

    eligible = {
        row["record_hmac"]: row
        for row in roster_rows
        if row["eligible"] == "TRUE"
    }
    expected_keys = {
        (record_hmac, segment_index, method)
        for record_hmac in eligible
        for segment_index in range(segment_count)
        for method in P5_METHODS
    }
    score_rows = receipt["score_files"]
    if not isinstance(score_rows, list) or not score_rows:
        raise RuntimeError("score receipt has no score rows")
    seen: set[tuple[str, int, str]] = set()
    hashes_by_path: dict[Path, str] = {}
    for row in score_rows:
        row_fields = {
            "record_hmac",
            "subject_group_hmac",
            "lead_class_hmac",
            "segment_index",
            "start_sample",
            "end_sample",
            "method",
            "path",
            "array_key",
            "sha256",
            "length",
            "finite",
        }
        if not isinstance(row, dict) or set(row) != row_fields:
            raise RuntimeError("score row schema mismatch")
        record_hmac = row["record_hmac"]
        segment_index = row["segment_index"]
        method = row["method"]
        if (
            not isinstance(record_hmac, str)
            or not HMAC_RE.fullmatch(record_hmac)
            or record_hmac not in eligible
            or type(segment_index) is not int
            or not 0 <= segment_index < segment_count
            or method not in P5_METHODS
        ):
            raise RuntimeError("score row identity invalid")
        identity = (record_hmac, segment_index, method)
        if identity in seen:
            raise RuntimeError("duplicate record-segment-method score row")
        seen.add(identity)
        roster_row = eligible[record_hmac]
        if (
            row["subject_group_hmac"] != roster_row["subject_group_hmac"]
            or row["lead_class_hmac"] != roster_row["lead_class_hmac"]
        ):
            raise RuntimeError("score row roster covariates mismatch")
        if (
            type(row["start_sample"]) is not int
            or row["start_sample"] != segment_index * segment_length
            or type(row["end_sample"]) is not int
            or row["end_sample"] != (segment_index + 1) * segment_length
            or
            type(row["length"]) is not int
            or row["length"] != segment_length
            or row["finite"] is not True
            or not isinstance(row["sha256"], str)
            or not SHA256_RE.fullmatch(row["sha256"])
        ):
            raise RuntimeError("score row length/finiteness/hash attestation invalid")
        path = _score_file_path(score_root, row["path"])
        prior = hashes_by_path.setdefault(path, row["sha256"])
        if prior != row["sha256"]:
            raise RuntimeError("score file has inconsistent declared hashes")
        if sha256_file(path) != row["sha256"]:
            raise RuntimeError("score file SHA-256 mismatch")
        values = read_score_array(path, row["array_key"])
        if len(values) != segment_length:
            raise RuntimeError("score array length mismatch")

    if seen != expected_keys or len(score_rows) != len(expected_keys):
        raise RuntimeError(
            "score receipt does not cover the exact record-segment-method universe"
        )
    return {
        "status": "PASS_RECEIPT",
        "score_rows": len(score_rows),
        "record_count": len(eligible),
        "segment_count": segment_count,
        "segment_length": segment_length,
        "methods_per_record": len(P5_METHODS),
        "methods_per_segment": len(P5_METHODS),
        "score_files_rehashed": len(hashes_by_path),
        "roster_sha256": expected_roster_sha256.lower(),
        "receipt_sha256": expected_receipt_sha256.lower(),
        "annotation_codebook_sha256": expected_codebook_sha256.lower(),
    }


def load_aux_annotations(
    wfdb_root: Path,
    record_id: str,
) -> list[Annotation]:
    vendor = wfdb_root / "private/vendor"
    if vendor.is_dir() and str(vendor) not in sys.path:
        sys.path.insert(0, str(vendor))
    try:
        import wfdb

        annotation = wfdb.rdann(
            str((wfdb_root / "records" / record_id).with_suffix("")),
            "atr",
        )
        samples = list(annotation.sample)
        symbols = list(annotation.symbol)
        channels = list(annotation.chan)
        aux_notes = list(annotation.aux_note)
    except Exception as exc:
        raise RecordReject("ANNOTATION_PARSE_FAILURE") from exc
    if not (len(samples) == len(symbols) == len(channels) == len(aux_notes)):
        raise RecordReject("ANNOTATION_STRUCTURE_FAILURE")
    result = []
    for sample, symbol, channel, note in zip(samples, symbols, channels, aux_notes):
        try:
            result.append(
                Annotation(
                    sample=int(sample),
                    symbol=str(symbol),
                    chan=int(channel),
                    aux_note=None if note is None else str(note),
                )
            )
        except (TypeError, ValueError) as exc:
            raise RecordReject("ANNOTATION_STRUCTURE_FAILURE") from exc
    return result


def strict_convert_record(
    annotations: list[Annotation],
    *,
    record_length: int,
    codebook: SignatureCodebook,
) -> tuple[np.ndarray, bool]:
    """Convert by exact symbol × normalized aux style × channel contract."""
    try:
        labels, diagnostics = episode_labels(
            record_length,
            annotations,
            codebook=codebook,
        )
    except LabelContractBlocked as exc:
        raise RecordReject(
            "LABEL_CONTRACT_BLOCKED",
            recognized_target_marker=exc.recognized_target_marker,
        ) from exc
    except EpisodeStructureError as exc:
        raise RecordReject(
            exc.category,
            recognized_target_marker=exc.recognized_target_marker,
        ) from exc
    except Exception as exc:
        raise RecordReject("EPISODE_CONVERSION_FAILURE") from exc
    output = np.asarray(labels, dtype=np.uint8)
    if output.shape != (record_length,) or not np.isin(output, (0, 1)).all():
        raise RecordReject("EPISODE_CONVERSION_FAILURE")
    return output, diagnostics.recognized_target_marker


def verify_output_npz(
    path: Path,
    *,
    record_hmac: str,
    subject_group_hmac: str,
    lead_class_hmac: str,
    segment_index: int,
    start_sample: int,
    end_sample: int,
    expected_length: int,
) -> None:
    try:
        with np.load(path, allow_pickle=False) as saved:
            if set(saved.files) != {
                "label",
                "record_hmac",
                "subject_group_hmac",
                "lead_class_hmac",
                "fs_hz",
                "segment_index",
                "start_sample",
                "end_sample",
            }:
                raise RuntimeError("output schema mismatch")
            labels = saved["label"]
            saved_record = str(saved["record_hmac"].item())
            saved_group = str(saved["subject_group_hmac"].item())
            saved_lead = str(saved["lead_class_hmac"].item())
            fs_hz = float(saved["fs_hz"].item())
            saved_segment_index = int(saved["segment_index"].item())
            saved_start_sample = int(saved["start_sample"].item())
            saved_end_sample = int(saved["end_sample"].item())
    except (OSError, ValueError, EOFError) as exc:
        raise RuntimeError("output NPZ invalid") from exc
    if (
        labels.shape != (expected_length,)
        or labels.dtype != np.uint8
        or saved_record != record_hmac
        or saved_group != subject_group_hmac
        or saved_lead != lead_class_hmac
        or fs_hz != SAMPLE_RATE_HZ
        or saved_segment_index != segment_index
        or saved_start_sample != start_sample
        or saved_end_sample != end_sample
        or end_sample - start_sample != expected_length
    ):
        raise RuntimeError("output NPZ schema/identity mismatch")


def run_unseal(
    *,
    root: Path,
    roster_path: Path,
    expected_roster_sha256: str,
    score_root: Path,
    receipt_path: Path,
    expected_receipt_sha256: str,
    receipt_github_commit: str,
    codebook_path: Path,
    expected_codebook_sha256: str,
    confirm_score_freeze: bool,
    annotation_reader: Callable[[Path, str], list[Annotation]] | None = None,
    github_repository: str | None = None,
    github_receipt_path: str | None = None,
    github_receipt_verifier: Callable[[str, str], str] | None = None,
    expected_length: int = RECORD_LENGTH,
    segment_length: int = SEGMENT_LENGTH,
    segment_count: int = SEGMENT_COUNT,
    min_independent_groups: int = MIN_INDEPENDENT_GROUPS,
    enforce_formal_roster_counts: bool = True,
) -> dict[str, Any]:
    root = root.expanduser().resolve()
    roster_path = roster_path.expanduser().resolve()
    score_root = score_root.expanduser().resolve()
    receipt_path = receipt_path.expanduser().resolve()
    codebook_path = codebook_path.expanduser().resolve()
    if not root.is_dir():
        raise RuntimeError("EDB custody root missing")
    require_owner_authorization(root / "metadata")
    if not confirm_score_freeze:
        raise RuntimeError("explicit score-freeze confirmation required")
    if not GIT_COMMIT_RE.fullmatch(receipt_github_commit):
        raise RuntimeError("GitHub receipt commit identifier malformed")
    if (
        expected_length <= 0
        or segment_length <= 0
        or segment_count <= 0
        or segment_length * segment_count != expected_length
        or min_independent_groups <= 0
    ):
        raise RuntimeError("invalid release dimensions")
    if enforce_formal_roster_counts and (
        expected_length != RECORD_LENGTH
        or segment_length != SEGMENT_LENGTH
        or segment_count != SEGMENT_COUNT
    ):
        raise RuntimeError("formal E1-C dimensions cannot be overridden")
    output_dir = root / OUTPUT_DIRNAME
    if output_dir.exists():
        raise RuntimeError("unsealed output already exists; refusing overwrite")

    key_path = root / "private/e1a_hmac.key"
    if not key_path.is_file():
        raise RuntimeError("custodian HMAC key missing")
    key = key_path.read_bytes()
    if len(key) < 32:
        raise RuntimeError("custodian HMAC key invalid")

    roster_rows, private_index, roster_sha = load_and_validate_roster(
        root=root,
        roster_path=roster_path,
        key=key,
        expected_sha256=expected_roster_sha256,
        enforce_formal_counts=enforce_formal_roster_counts,
        expected_length=expected_length,
    )
    eligible_rows = [row for row in roster_rows if row["eligible"] == "TRUE"]
    codebook = load_codebook(codebook_path, expected_codebook_sha256)
    converter_path = Path(__file__).with_name("wfdb_st_episode_labels.py")

    if github_receipt_verifier is None:
        if not github_repository or not github_receipt_path:
            raise RuntimeError("GitHub repository and frozen receipt path are required")

        def github_receipt_verifier(commit: str, sha256: str) -> str:
            return verify_github_receipt(
                repository=github_repository,
                path=github_receipt_path,
                commit=commit,
                expected_sha256=sha256,
            )

    receipt_result = validate_score_receipt(
        receipt_path=receipt_path,
        expected_receipt_sha256=expected_receipt_sha256,
        score_root=score_root,
        roster_rows=roster_rows,
        expected_roster_sha256=roster_sha,
        codebook_path=codebook_path,
        expected_codebook_sha256=expected_codebook_sha256,
        expected_length=expected_length,
        segment_length=segment_length,
        segment_count=segment_count,
        converter_path=converter_path,
        unseal_tool_path=Path(__file__).resolve(),
    )
    github_receipt_sha = github_receipt_verifier(
        receipt_github_commit,
        expected_receipt_sha256.lower(),
    )
    if github_receipt_sha != expected_receipt_sha256.lower():
        raise RuntimeError("GitHub-frozen receipt SHA-256 mismatch")
    annotation_hashes, annotation_manifest_path, initial_manifest_sha = (
        parse_annotation_hashes(
            root,
            expected_count=len(private_index),
            enforce_record_ids=enforce_formal_roster_counts,
        )
    )
    if set(annotation_hashes) != {
        item["record_id"] for item in private_index.values()
    }:
        raise RuntimeError("annotation hash manifest/custody record inventory mismatch")
    reader = annotation_reader or (
        lambda path, record_id: load_aux_annotations(root, record_id)
    )

    os.umask(0o077)
    temporary = Path(tempfile.mkdtemp(prefix=".unsealed-p5-", dir=str(root)))
    try:
        label_dir = temporary / "labels"
        label_dir.mkdir(mode=0o700)
        outputs: list[dict[str, Any]] = []
        record_label_diagnostics: list[dict[str, Any]] = []
        exclusions: Counter[str] = Counter()
        parsed_annotation_hashes: dict[str, str] = {}
        released_record_hmacs: set[str] = set()
        group_by_released_record: dict[str, str] = {}
        for row in eligible_rows:
            record_hmac = row["record_hmac"]
            private = private_index[record_hmac]
            record_id = private["record_id"]
            annotation_path = root / "records" / f"{record_id}.atr"
            recognized_target_marker: bool | None = None
            try:
                expected_annotation_sha = annotation_hashes.get(record_id)
                if expected_annotation_sha is None:
                    raise RecordReject("ANNOTATION_HASH_MISSING")
                if not annotation_path.is_file():
                    raise RecordReject("ANNOTATION_FILE_MISSING")
                actual_annotation_sha = sha256_file(annotation_path)
                if actual_annotation_sha != expected_annotation_sha:
                    raise RecordReject("ANNOTATION_HASH_MISMATCH")
                header_path = root / "records" / f"{record_id}.hea"
                actual_lead_hmac, fs_hz, sig_len = read_signal0_header(
                    header_path, key, expected_record_id=record_id
                )
                if fs_hz != SAMPLE_RATE_HZ:
                    raise RecordReject("SAMPLING_RATE_MISMATCH")
                if sig_len != expected_length:
                    raise RecordReject("SIGNAL_LENGTH_MISMATCH")
                if actual_lead_hmac != row["lead_class_hmac"].removeprefix(HMAC_PREFIX):
                    raise RecordReject("HEADER_LEAD_CLASS_HMAC_MISMATCH")
                annotations = reader(annotation_path, record_id)
                labels, recognized_target_marker = strict_convert_record(
                    annotations,
                    record_length=expected_length,
                    codebook=codebook,
                )
            except RecordReject as exc:
                exclusions[exc.category] += 1
                record_label_diagnostics.append(
                    {
                        "record_hmac": record_hmac,
                        "recognized_target_marker": (
                            exc.recognized_target_marker
                            if exc.recognized_target_marker is not None
                            else recognized_target_marker
                        ),
                        "conversion_status": exc.category,
                    }
                )
                continue

            opaque_stem = record_hmac.removeprefix(HMAC_PREFIX)
            record_label_diagnostics.append(
                {
                    "record_hmac": record_hmac,
                    "recognized_target_marker": recognized_target_marker,
                    "conversion_status": "CONVERTED",
                }
            )
            for segment_index in range(segment_count):
                start_sample = segment_index * segment_length
                end_sample = start_sample + segment_length
                output_path = (
                    label_dir
                    / f"record_{opaque_stem}_segment_{segment_index:02d}.npz"
                )
                np.savez_compressed(
                    output_path,
                    label=labels[start_sample:end_sample],
                    record_hmac=np.asarray(record_hmac),
                    subject_group_hmac=np.asarray(row["subject_group_hmac"]),
                    lead_class_hmac=np.asarray(row["lead_class_hmac"]),
                    fs_hz=np.asarray(SAMPLE_RATE_HZ, dtype=np.float64),
                    segment_index=np.asarray(segment_index, dtype=np.int64),
                    start_sample=np.asarray(start_sample, dtype=np.int64),
                    end_sample=np.asarray(end_sample, dtype=np.int64),
                )
                verify_output_npz(
                    output_path,
                    record_hmac=record_hmac,
                    subject_group_hmac=row["subject_group_hmac"],
                    lead_class_hmac=row["lead_class_hmac"],
                    segment_index=segment_index,
                    start_sample=start_sample,
                    end_sample=end_sample,
                    expected_length=segment_length,
                )
                outputs.append(
                    {
                        "record_hmac": record_hmac,
                        "subject_group_hmac": row["subject_group_hmac"],
                        "lead_class_hmac": row["lead_class_hmac"],
                        "segment_index": segment_index,
                        "start_sample": start_sample,
                        "end_sample": end_sample,
                        "path": f"labels/{output_path.name}",
                        "sha256": sha256_file(output_path),
                    }
                )
            released_record_hmacs.add(record_hmac)
            group_by_released_record[record_hmac] = row["subject_group_hmac"]
            parsed_annotation_hashes[record_id] = actual_annotation_sha

        released_groups = set(group_by_released_record.values())
        if len(released_groups) < min_independent_groups:
            raise RuntimeError(
                "fewer than the required independent groups remain after record exclusions"
            )

        if sha256_file(roster_path) != roster_sha:
            raise RuntimeError("roster changed during label release")
        if sha256_file(receipt_path) != expected_receipt_sha256.lower():
            raise RuntimeError("score receipt changed during label release")
        if sha256_file(codebook_path) != expected_codebook_sha256.lower():
            raise RuntimeError("ST/T codebook changed during label release")
        if sha256_file(annotation_manifest_path) != initial_manifest_sha:
            raise RuntimeError("annotation hash manifest changed during label release")
        for record_id, expected_sha in parsed_annotation_hashes.items():
            if sha256_file(root / "records" / f"{record_id}.atr") != expected_sha:
                raise RuntimeError("sealed annotation changed during label release")
        receipt_result = validate_score_receipt(
            receipt_path=receipt_path,
            expected_receipt_sha256=expected_receipt_sha256,
            score_root=score_root,
            roster_rows=roster_rows,
            expected_roster_sha256=roster_sha,
            codebook_path=codebook_path,
            expected_codebook_sha256=expected_codebook_sha256,
            expected_length=expected_length,
            segment_length=segment_length,
            segment_count=segment_count,
            converter_path=converter_path,
            unseal_tool_path=Path(__file__).resolve(),
        )
        github_receipt_sha = github_receipt_verifier(
            receipt_github_commit,
            expected_receipt_sha256.lower(),
        )
        if github_receipt_sha != expected_receipt_sha256.lower():
            raise RuntimeError("GitHub-frozen receipt SHA-256 changed during release")

        ledger_entry = {
            "event": "EDB_P5_LABEL_UNSEAL",
            "external_claim_classification": EXTERNAL_CLAIM_CLASSIFICATION,
            "external_claim_scope": "cross-dataset transfer; not independent confirmation",
            "unseal_completed_at_utc": datetime.now(timezone.utc).isoformat(
                timespec="seconds"
            ),
            "roster_sha256": roster_sha,
            "score_freeze_receipt_sha256": expected_receipt_sha256.lower(),
            "receipt_github_commit": receipt_github_commit,
            "receipt_github_repository": github_repository,
            "receipt_github_path": github_receipt_path,
            "receipt_github_sha256_reverified": github_receipt_sha,
            "score_rows_reverified": receipt_result["score_rows"],
            "record_segment_method_matrix": {
                "records": receipt_result["record_count"],
                "segments_per_record": segment_count,
                "methods_per_segment": len(P5_METHODS),
                "rows": receipt_result["score_rows"],
            },
            "annotation_codebook_sha256": expected_codebook_sha256.lower(),
            "annotation_hash_manifest_sha256": initial_manifest_sha,
            "eligible_input_records": len(eligible_rows),
            "released_records": len(released_record_hmacs),
            "released_subject_groups": len(released_groups),
            "released_segments": len(outputs),
            "excluded_records_by_reason": dict(sorted(exclusions.items())),
            "label_length_per_segment": segment_length,
            "segment_count_per_record": segment_count,
            "record_length": expected_length,
            "segment_eligibility_checked_at_unseal": False,
            "segment_eligibility_policy": (
                "evaluation excludes no-positive/no-negative segments jointly "
                "across all methods and counts them"
            ),
            "label_files": outputs,
            "record_label_diagnostics": record_label_diagnostics,
            "label_contents_logged": False,
            "raw_record_ids_logged": False,
            "annotation_symbols_or_positions_logged": False,
        }
        (temporary / "ledger.jsonl").write_text(
            json.dumps(ledger_entry, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        temporary.rename(output_dir)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise

    return {
        "status": "UNSEALED",
        "external_claim_classification": EXTERNAL_CLAIM_CLASSIFICATION,
        "eligible_input_records": len(eligible_rows),
        "released_records": len(released_record_hmacs),
        "released_subject_groups": len(released_groups),
        "released_segments": len(outputs),
        "excluded_records_by_reason": dict(sorted(exclusions.items())),
        "roster_sha256": roster_sha,
        "receipt_sha256": expected_receipt_sha256.lower(),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--roster", type=Path, default=DEFAULT_ROSTER)
    parser.add_argument("--roster-sha256", required=True)
    parser.add_argument("--score-root", type=Path, default=DEFAULT_SCORE_ROOT)
    parser.add_argument("--receipt", type=Path, default=DEFAULT_RECEIPT)
    parser.add_argument("--receipt-sha256", required=True)
    parser.add_argument("--receipt-github-commit", required=True)
    parser.add_argument("--github-repository", required=True, help="owner/repository")
    parser.add_argument(
        "--github-receipt-path",
        required=True,
        help="receipt path within the repository at the frozen commit",
    )
    parser.add_argument("--codebook", type=Path, default=DEFAULT_CODEBOOK)
    parser.add_argument("--codebook-sha256", required=True)
    parser.add_argument(
        "--confirm-score-freeze",
        action="store_true",
        help="attest that the exact frozen receipt was pushed to GitHub",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    try:
        result = run_unseal(
            root=args.root,
            roster_path=args.roster,
            expected_roster_sha256=args.roster_sha256,
            score_root=args.score_root,
            receipt_path=args.receipt,
            expected_receipt_sha256=args.receipt_sha256,
            receipt_github_commit=args.receipt_github_commit,
            github_repository=args.github_repository,
            github_receipt_path=args.github_receipt_path,
            codebook_path=args.codebook,
            expected_codebook_sha256=args.codebook_sha256,
            confirm_score_freeze=args.confirm_score_freeze,
        )
    except Exception as exc:
        print(
            f"EDB-P5 unseal failed ({type(exc).__name__}); "
            "no record IDs, annotation details, or labels emitted",
            file=sys.stderr,
        )
        raise SystemExit(2) from None
    print(
        "EDB-P5 unseal complete "
        f"eligible_input_records={result['eligible_input_records']} "
        f"released_records={result['released_records']} "
        f"released_subject_groups={result['released_subject_groups']} "
        f"released_segments={result['released_segments']} "
        f"excluded_records_by_reason={json.dumps(result['excluded_records_by_reason'], sort_keys=True)} "
        f"roster_sha256={result['roster_sha256']} "
        f"receipt_sha256={result['receipt_sha256']}"
    )


if __name__ == "__main__":
    main()
