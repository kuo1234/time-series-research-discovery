#!/usr/bin/env python3
"""Formal Stage 7 EDB preflight and one-time custody unseal orchestrator.

No label receipt is read and no converter is called until the DEV, authorization,
freeze, readiness, GitHub-push, one-time-ledger, and complete score preflight
gates have passed. This module is intentionally not executed during preparation.
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import importlib.util
import json
import math
import os
import re
import stat
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

import edb_s7_label_converter as converter
import s7_edb_custody_evaluator as evaluator
import derive_s7_edb_dev_group_differences as dev_group_derivation
import s7_edb_custody_permission_check as permission_check
import s7_edb_system_selector as system_selector


HERE = Path(__file__).resolve().parent
ORCHESTRATOR_SCHEMA = "S7_EDB_UNSEAL_ORCHESTRATOR_RECEIPT_V1"
ELIGIBILITY_SCHEMA = "S7_EDB_PREUNSEAL_ELIGIBILITY_V1"
FINAL_FREEZE_SCHEMA = "S7_EDB_FINAL_FREEZE_RECEIPT_V1"
READINESS_SCHEMA = "S7_EDB_READY_TO_SCORE_REVIEW_V1"
SANITIZED_CHAIN_SCHEMA = "S7_EDB_SANITIZED_RECEIPT_CHAIN_V1"
PUSH_ATTESTATION_SCHEMA = "S7_EDB_SCORE_PUSH_ATTESTATION_V1"
EXPECTED_RECORDS = 89
EXPECTED_GROUPS = 78
SEGMENT_COUNT = 45
SEGMENT_LENGTH = 40_000
EXPECTED_AUDIT_EXCLUDED_RECORDS = 11
EXPECTED_AUDIT_EFFECTIVE_GROUPS = 62
MAX_SCORE_FAILURE_FRACTION = 0.02
SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
GIT_SHA_RE = re.compile(r"[0-9a-f]{40,64}\Z")


class PrelabelGateError(RuntimeError):
    """A fail-closed condition found before any label input was opened."""


class PostlabelIntegrityError(RuntimeError):
    """A frozen input changed after the authorized one-time label access."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PrelabelGateError(f"invalid required JSON receipt: {path.name}") from exc
    if not isinstance(value, dict):
        raise PrelabelGateError(f"receipt root is not an object: {path.name}")
    return value


def _require_sha(value: object, where: str) -> str:
    if not isinstance(value, str) or not SHA256_RE.fullmatch(value):
        raise PrelabelGateError(f"invalid SHA-256 at {where}")
    return value


def _read_roster(path: Path, *, require_production: bool = True) -> dict[str, str]:
    groups = evaluator._read_roster(path, require_production=require_production)
    if require_production and (
        len(groups) != EXPECTED_RECORDS or len(set(groups.values())) != EXPECTED_GROUPS
    ):
        raise PrelabelGateError("metadata roster does not contain 89 records / 78 groups")
    return groups


def _validate_io_roots_outside_custody(
    *,
    custody_root: Path,
    signal_root: Path,
    score_root: Path,
) -> dict[str, Path]:
    """Resolve roots canonically so symlinks and ``..`` cannot bypass custody."""
    try:
        custody = custody_root.expanduser().resolve(strict=True)
        signal = signal_root.expanduser().resolve(strict=True)
        score = score_root.expanduser().resolve(strict=True)
    except OSError as exc:
        raise PrelabelGateError("custody/signal/score root cannot be canonically resolved") from exc
    if not custody.is_dir() or not signal.is_dir() or not score.is_dir():
        raise PrelabelGateError("custody/signal/score roots must be existing directories")
    for name, root in (("signal_root", signal), ("score_root", score)):
        if root == custody or root.is_relative_to(custody):
            raise PrelabelGateError(f"{name} resolves inside the custody root")
    if (
        signal == score
        or signal.is_relative_to(score)
        or score.is_relative_to(signal)
    ):
        raise PrelabelGateError("signal_root and score_root must be distinct non-overlapping roots")
    return {
        "custody_root": custody,
        "signal_root": signal,
        "score_root": score,
    }


def _group_pair_digest(roster_groups: Mapping[str, str]) -> str:
    payload = "".join(
        f"{token}\t{roster_groups[token]}\n" for token in sorted(roster_groups)
    ).encode("utf-8")
    return sha256_bytes(payload)


def _receipt_file_map(
    receipt: Mapping[str, Any],
    *,
    key: str,
    record_tokens: Iterable[str],
    segment_count: int = SEGMENT_COUNT,
) -> dict[tuple[str, int], Mapping[str, Any]]:
    entries = evaluator._receipt_entries(
        receipt,
        schema=(
            evaluator.SIGNAL_RECEIPT_SCHEMA
            if key == "export_directory_files"
            else evaluator.SCORE_RECEIPT_SCHEMA
        ),
        list_key=key,
    ) if key == "export_directory_files" else None
    if entries is not None:
        return entries
    raw = receipt.get(key)
    if not isinstance(raw, list):
        raise PrelabelGateError(f"receipt has no {key} entries")
    result: dict[tuple[str, int], Mapping[str, Any]] = {}
    for row in raw:
        if not isinstance(row, dict):
            raise PrelabelGateError("malformed score segment entry")
        token = row.get("record_token")
        evaluator._opaque_digest(token)
        segment = row.get("segment_index")
        if not isinstance(segment, int) or isinstance(segment, bool):
            raise PrelabelGateError("invalid score segment index")
        pair = (token, segment)
        if pair in result:
            raise PrelabelGateError("duplicate score segment")
        result[pair] = row
    expected = {
        (token, segment)
        for token in record_tokens
        for segment in range(segment_count)
    }
    if set(result) != expected:
        raise PrelabelGateError("score receipt does not cover the complete 89-by-45 grid")
    return result


def _actual_file_inventory(root: Path) -> set[str]:
    if not root.is_dir():
        raise PrelabelGateError(f"input directory is missing: {root.name}")
    return {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file()
    }


def _validate_signal_receipt(
    receipt: Mapping[str, Any],
    *,
    signal_root: Path,
    record_tokens: Iterable[str],
    expected_records: int = EXPECTED_RECORDS,
    segment_count: int = SEGMENT_COUNT,
    segment_length: int = SEGMENT_LENGTH,
) -> dict[tuple[str, int], Mapping[str, Any]]:
    record_token_set = set(record_tokens)
    if (
        receipt.get("schema_version") != evaluator.SIGNAL_RECEIPT_SCHEMA
        or receipt.get("status") != "COMPLETE"
        or receipt.get("signal_index") != 0
        or receipt.get("sampling_hz") != 250
        or receipt.get("record_length_samples") != segment_length * segment_count
        or receipt.get("segment_length_samples") != segment_length
        or receipt.get("segments_per_record") != segment_count
        or receipt.get("record_count") != expected_records
        or receipt.get("segment_file_count") != expected_records * segment_count
    ):
        raise PrelabelGateError("signal-export receipt metadata is not complete/frozen")
    open_evidence = receipt.get("runtime_open_evidence")
    opened_files = (
        open_evidence.get("opened_source_files")
        if isinstance(open_evidence, dict)
        else None
    )
    if (
        not isinstance(open_evidence, dict)
        or open_evidence.get("capture_status") != "RUNTIME_OPEN_AUDIT_COMPLETE"
        or open_evidence.get("mechanism") != "python.audit.open"
        or open_evidence.get("annotation_open_attempt_count") != 0
        or not isinstance(opened_files, list)
        or open_evidence.get("opened_source_file_count") != len(opened_files)
    ):
        raise PrelabelGateError("runtime source-file open evidence is absent or incomplete")
    header_tokens = set()
    data_tokens = set()
    runtime_rows = set()
    for row in opened_files:
        if (
            not isinstance(row, dict)
            or row.get("record_token") not in record_token_set
            or row.get("extension") not in {".hea", ".dat"}
            or not SHA256_RE.fullmatch(str(row.get("sha256", "")))
            or not isinstance(row.get("bytes"), int)
            or row["bytes"] <= 0
        ):
            raise PrelabelGateError("runtime source-file open evidence is malformed")
        identity = (
            row["record_token"],
            row["extension"],
            row["sha256"],
            row["bytes"],
        )
        if identity in runtime_rows:
            raise PrelabelGateError("runtime source-file open evidence has duplicates")
        runtime_rows.add(identity)
        if row["extension"] == ".hea":
            header_tokens.add(row["record_token"])
        else:
            data_tokens.add(row["record_token"])
    if header_tokens != record_token_set or data_tokens != record_token_set:
        raise PrelabelGateError(
            "runtime open evidence does not cover every roster header and data file"
        )
    entries = _receipt_file_map(
        receipt,
        key="export_directory_files",
        record_tokens=record_token_set,
        segment_count=segment_count,
    )
    expected_keys = {
        (token, segment)
        for token in record_token_set
        for segment in range(segment_count)
    }
    if set(entries) != expected_keys:
        raise PrelabelGateError("signal manifest does not cover the exact roster segment grid")
    listed: set[str] = set()
    for (token, segment), descriptor in entries.items():
        path_name = descriptor.get("path")
        if not isinstance(path_name, str) or Path(path_name).suffix.lower() != ".npy":
            raise PrelabelGateError("signal manifest contains a non-segment file")
        if path_name in listed:
            raise PrelabelGateError("signal manifest repeats a file path")
        listed.add(path_name)
        if (
            descriptor.get("signal_index") != 0
            or float(descriptor.get("sampling_hz", -1)) != 250.0
            or descriptor.get("sample_count") != segment_length
            or not SHA256_RE.fullmatch(str(descriptor.get("sha256", "")))
        ):
            raise PrelabelGateError("signal manifest entry violates the export contract")
        values = evaluator._read_npy(
            evaluator._safe_relative(signal_root, path_name),
            descriptor["sha256"],
        )
        if len(values) != segment_length or not np.isfinite(values).all():
            raise PrelabelGateError("exported signal segment is invalid")
        if descriptor.get("bytes") != evaluator._safe_relative(signal_root, path_name).stat().st_size:
            raise PrelabelGateError("signal segment byte count differs from receipt")
    if listed != _actual_file_inventory(signal_root):
        raise PrelabelGateError("signal export directory has missing or unlisted files")
    return entries


def validate_score_preflight(
    *,
    score_receipt: Mapping[str, Any],
    signal_receipt: Mapping[str, Any],
    roster_groups: Mapping[str, str],
    score_root: Path,
    signal_root: Path,
    final_arm: str,
    leave_one_out_arms: Sequence[str],
    expected_records: int = EXPECTED_RECORDS,
    segment_count: int = SEGMENT_COUNT,
    segment_length: int = SEGMENT_LENGTH,
) -> dict[str, Any]:
    """Read and verify every score/signal segment; never accepts label inputs."""
    tokens = tuple(roster_groups)
    if (
        score_receipt.get("schema_version") != evaluator.SCORE_RECEIPT_SCHEMA
        or score_receipt.get("status") != "FROZEN"
        or score_receipt.get("signal_index") != 0
    ):
        raise PrelabelGateError("score receipt is not a frozen signal-0 receipt")
    arms = score_receipt.get("allowed_arms")
    expected_arms = ["B0", final_arm, *leave_one_out_arms]
    if (
        not isinstance(arms, list)
        or arms != expected_arms
        or len(arms) > 5
        or score_receipt.get("primary_contrast")
        != {"reference_arm": "B0", "contrast_arm": final_arm}
    ):
        raise PrelabelGateError("score receipt arms differ from the frozen final bundle")
    signal_map = _validate_signal_receipt(
        signal_receipt,
        signal_root=signal_root,
        record_tokens=tokens,
        expected_records=expected_records,
        segment_count=segment_count,
        segment_length=segment_length,
    )
    score_map = _receipt_file_map(
        score_receipt,
        key="segments",
        record_tokens=tokens,
        segment_count=segment_count,
    )

    failed_by_arm = {arm: 0 for arm in arms}
    nonfinite_entries = 0
    score_file_paths: set[str] = set()
    for (token, segment), row in score_map.items():
        base_fields = {
            "record_token",
            "segment_index",
            "window_length",
            "source_segment_sha256",
            "scores",
        }
        if frozenset(row) not in {
            frozenset(base_fields),
            frozenset(base_fields | {"failed_arms"}),
        }:
            raise PrelabelGateError("score entry has unexpected or missing fields")
        if row["source_segment_sha256"] != signal_map[(token, segment)]["sha256"]:
            raise PrelabelGateError("score entry is not bound to its exported signal")
        window = row.get("window_length")
        if not isinstance(window, int) or isinstance(window, bool) or not 1 <= window <= segment_length:
            raise PrelabelGateError("score receipt has an invalid window length")
        arm_files = row.get("scores")
        failed_arms = row.get("failed_arms", [])
        if (
            not isinstance(arm_files, dict)
            or not isinstance(failed_arms, list)
            or len(failed_arms) != len(set(failed_arms))
            or any(arm not in arms for arm in failed_arms)
            or set(arm_files) & set(failed_arms)
            or set(arm_files) | set(failed_arms) != set(arms)
        ):
            raise PrelabelGateError("score entry has an unlisted or missing arm")
        for arm in failed_arms:
            failed_by_arm[arm] += 1
        for arm in arms:
            if arm in failed_arms:
                continue
            descriptor = arm_files[arm]
            if (
                not isinstance(descriptor, dict)
                or set(descriptor) != {"path", "sha256"}
                or not isinstance(descriptor["path"], str)
                or not SHA256_RE.fullmatch(str(descriptor["sha256"]))
            ):
                raise PrelabelGateError("score file descriptor is malformed")
            if descriptor["path"] in score_file_paths:
                raise PrelabelGateError("score receipt reuses a score file")
            score_file_paths.add(descriptor["path"])
            values = evaluator._read_npy(
                evaluator._safe_relative(score_root, descriptor["path"]),
                descriptor["sha256"],
            )
            if len(values) != segment_length:
                raise PrelabelGateError("score segment has the wrong length")
            if not np.isfinite(values).all():
                nonfinite_entries += 1
            # Array parsing/hash failures are fail-closed, not counted toward
            # the soft score-failure allowance.

    if score_file_paths != _actual_file_inventory(score_root):
        raise PrelabelGateError("score directory has missing or unlisted files")
    total_per_arm = expected_records * segment_count
    failed_fractions = {
        arm: failed_by_arm[arm] / total_per_arm for arm in arms
    }
    if nonfinite_entries:
        raise PrelabelGateError(
            f"score preflight found {nonfinite_entries} arm-segments with non-finite values"
        )
    if any(fraction > MAX_SCORE_FAILURE_FRACTION for fraction in failed_fractions.values()):
        raise PrelabelGateError(
            f"score preflight per-arm failure fraction exceeds 2%: {failed_fractions}"
        )
    return {
        "record_count": expected_records,
        "segment_count": expected_records * segment_count,
        "arm_count": len(arms),
        "arm_segment_count": total_per_arm * len(arms),
        "nonfinite_arm_segments": nonfinite_entries,
        "failed_arm_segments_by_arm": failed_by_arm,
        "failed_arm_segment_fraction_by_arm": failed_fractions,
        "score_receipt_sha256": score_receipt.get("_local_sha256"),
        "signal_receipt_sha256": signal_receipt.get("_local_sha256"),
    }


def _git_root(path: Path) -> Path:
    result = subprocess.run(
        ["git", "-C", str(path), "rev-parse", "--show-toplevel"],
        check=True,
        capture_output=True,
        text=True,
    )
    return Path(result.stdout.strip()).resolve()


def _parse_utc(value: object, where: str) -> datetime:
    if not isinstance(value, str):
        raise PrelabelGateError(f"{where} is not a UTC timestamp")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise PrelabelGateError(f"{where} is not a UTC timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise PrelabelGateError(f"{where} is not a UTC timestamp")
    return parsed.astimezone(timezone.utc)


def _validate_push_attestation(
    attestation: Mapping[str, Any],
    *,
    repository: Path,
    score_receipt_path: Path,
    local_bytes: bytes,
) -> tuple[str, str, datetime]:
    if (
        attestation.get("schema_version") != PUSH_ATTESTATION_SCHEMA
        or set(attestation)
        != {
            "schema_version",
            "score_receipt_path",
            "score_receipt_sha256",
            "github_commit_sha",
            "attested_at_utc",
        }
    ):
        raise PrelabelGateError("external score push attestation is malformed")
    commit = attestation.get("github_commit_sha")
    receipt_path = attestation.get("score_receipt_path")
    if not isinstance(commit, str) or not GIT_SHA_RE.fullmatch(commit):
        raise PrelabelGateError("push attestation lacks a valid GitHub commit SHA")
    if (
        not isinstance(receipt_path, str)
        or "\\" in receipt_path
        or not receipt_path
        or any(part in {"", ".", ".."} for part in receipt_path.split("/"))
    ):
        raise PrelabelGateError("push attestation GitHub path is unsafe")
    try:
        local_relative = score_receipt_path.resolve().relative_to(
            repository.resolve()
        ).as_posix()
    except ValueError as exc:
        raise PrelabelGateError("score receipt is outside the GitHub repository") from exc
    if local_relative != receipt_path:
        raise PrelabelGateError("local and attested score receipt paths differ")
    expected_digest = _require_sha(
        attestation.get("score_receipt_sha256"), "push attestation score receipt"
    )
    if sha256_bytes(local_bytes) != expected_digest:
        raise PrelabelGateError("push attestation does not bind the local score receipt")
    attested_at = _parse_utc(attestation.get("attested_at_utc"), "push attestation time")
    return commit, receipt_path, attested_at


def verify_github_pushed_receipt(
    *,
    repository: Path,
    score_receipt_path: Path,
    push_attestation: Mapping[str, Any],
    local_bytes: bytes,
    additional_files: Mapping[str, bytes] | None = None,
    opener: Callable[..., Any] = urllib.request.urlopen,
) -> dict[str, str]:
    """Verify external attestation, commit ancestry, time, path, and GitHub bytes."""
    commit, receipt_path, attested_at = _validate_push_attestation(
        push_attestation,
        repository=repository,
        score_receipt_path=score_receipt_path,
        local_bytes=local_bytes,
    )
    remote = subprocess.run(
        ["git", "-C", str(repository), "remote", "get-url", "origin"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    scp_match = re.fullmatch(r"(?:[^@/:]+@)?github\.com:([^/]+)/(.+)", remote)
    parsed_remote = urllib.parse.urlsplit(remote) if "://" in remote else None
    if scp_match:
        owner, repo_name = scp_match.groups()
    elif parsed_remote is not None and parsed_remote.hostname == "github.com":
        parts = parsed_remote.path.strip("/").removesuffix(".git").split("/")
        owner, repo_name = (parts if len(parts) == 2 else (None, None))
    else:
        owner, repo_name = None, None
    if (
        not owner
        or not repo_name
        or not re.fullmatch(r"[A-Za-z0-9_.-]+", owner)
        or not re.fullmatch(r"[A-Za-z0-9_.-]+", repo_name)
    ):
        raise PrelabelGateError("origin is not a GitHub repository")
    owner_repo = f"{owner}/{repo_name}"
    api_root = f"https://api.github.com/repos/{owner_repo}"
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "S7-EDB-unseal-orchestrator",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"

    def get_json(url: str) -> dict[str, Any]:
        request = urllib.request.Request(url, headers=headers)
        try:
            with opener(request, timeout=30) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
            raise PrelabelGateError("GitHub receipt verification failed") from exc
        if not isinstance(payload, dict):
            raise PrelabelGateError("GitHub API returned a malformed response")
        return payload

    commit_data = get_json(f"{api_root}/commits/{commit}")
    actual_commit = commit_data.get("sha")
    if actual_commit != commit:
        raise PrelabelGateError("GitHub commit SHA differs from the frozen receipt")
    try:
        commit_time = _parse_utc(
            commit_data["commit"]["committer"]["date"], "GitHub commit time"
        )
    except (KeyError, TypeError) as exc:
        raise PrelabelGateError("GitHub commit has no committer timestamp") from exc
    if commit_time > attested_at or commit_time > datetime.now(timezone.utc):
        raise PrelabelGateError("score receipt commit time is after its push attestation")
    repository_data = get_json(api_root)
    branch = repository_data.get("default_branch")
    if not isinstance(branch, str) or not branch:
        raise PrelabelGateError("GitHub repository has no default branch")
    compare = get_json(f"{api_root}/compare/{commit}...{urllib.parse.quote(branch, safe='')}")
    if compare.get("status") not in {"ahead", "identical"}:
        raise PrelabelGateError("score receipt commit is not reachable from GitHub default branch")

    content_headers = dict(headers)
    content_headers["Accept"] = "application/vnd.github.raw+json"

    def fetch_committed_file(path: str) -> bytes:
        content_url = (
            f"{api_root}/contents/{urllib.parse.quote(path, safe='/')}"
            f"?ref={urllib.parse.quote(commit, safe='')}"
        )
        request = urllib.request.Request(content_url, headers=content_headers)
        try:
            with opener(request, timeout=30) as response:
                return response.read()
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise PrelabelGateError(
                f"cannot fetch committed file from GitHub: {path}"
            ) from exc

    github_bytes = fetch_committed_file(receipt_path)
    remote_receipt_read_at = datetime.now(timezone.utc)
    if github_bytes != local_bytes:
        raise PrelabelGateError("local score receipt differs from GitHub-pushed bytes")
    verified_files = {receipt_path: sha256_bytes(github_bytes)}
    for path, expected_bytes in sorted((additional_files or {}).items()):
        if (
            not isinstance(path, str)
            or "\\" in path
            or any(part in {"", ".", ".."} for part in path.split("/"))
        ):
            raise PrelabelGateError("additional GitHub-bound file path is unsafe")
        remote_bytes = fetch_committed_file(path)
        if remote_bytes != expected_bytes:
            raise PrelabelGateError(f"local prerequisite differs from pushed bytes: {path}")
        verified_files[path] = sha256_bytes(remote_bytes)
    return {
        "repository": owner_repo,
        "commit_sha": commit,
        "commit_time_utc": commit_time.isoformat(timespec="seconds").replace(
            "+00:00", "Z"
        ),
        "default_branch": branch,
        "receipt_path": receipt_path,
        "receipt_sha256": sha256_bytes(github_bytes),
        "verified_files_sha256": json.dumps(verified_files, sort_keys=True),
        "remote_receipt_read_at_utc": remote_receipt_read_at.isoformat(
            timespec="microseconds"
        ).replace("+00:00", "Z"),
    }


def _same_remote_github_binding(
    before: Mapping[str, Any], after: Mapping[str, Any]
) -> bool:
    """Compare immutable GitHub evidence while allowing the second read time to advance."""
    time_key = "remote_receipt_read_at_utc"
    before_stable = {key: value for key, value in before.items() if key != time_key}
    after_stable = {key: value for key, value in after.items() if key != time_key}
    if before_stable != after_stable:
        return False
    try:
        before_time = _parse_utc(before.get(time_key), "initial GitHub receipt read time")
        after_time = _parse_utc(after.get(time_key), "final GitHub receipt read time")
    except PrelabelGateError:
        return False
    return after_time >= before_time


def verify_github_amendment_push(
    *,
    repository: Path,
    push_attestation: Mapping[str, Any],
    local_files: Mapping[str, bytes],
    opener: Callable[..., Any] = urllib.request.urlopen,
) -> dict[str, str]:
    """Verify a separately pushed evaluator fix and its exact amendment artifacts."""
    if (
        push_attestation.get("schema_version")
        != "S7_EDB_EVALUATOR_AMENDMENT_PUSH_V1"
        or not isinstance(push_attestation.get("github_commit_sha"), str)
        or not GIT_SHA_RE.fullmatch(push_attestation["github_commit_sha"])
        or not isinstance(push_attestation.get("files_sha256"), Mapping)
        or set(push_attestation)
        != {
            "schema_version",
            "github_commit_sha",
            "attested_at_utc",
            "files_sha256",
        }
    ):
        raise PrelabelGateError("evaluator amendment push attestation is malformed")
    commit = push_attestation["github_commit_sha"]
    attested_at = _parse_utc(
        push_attestation.get("attested_at_utc"), "evaluator push attestation time"
    )
    listed = push_attestation["files_sha256"]
    expected_hashes = {path: sha256_bytes(data) for path, data in local_files.items()}
    if dict(listed) != expected_hashes:
        raise PrelabelGateError("evaluator amendment push attestation file hashes differ")
    remote = subprocess.run(
        ["git", "-C", str(repository), "remote", "get-url", "origin"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    scp_match = re.fullmatch(r"(?:[^@/:]+@)?github\.com:([^/]+)/(.+)", remote)
    parsed_remote = urllib.parse.urlsplit(remote) if "://" in remote else None
    if scp_match:
        owner, repo_name = scp_match.groups()
    elif parsed_remote is not None and parsed_remote.hostname == "github.com":
        parts = parsed_remote.path.strip("/").removesuffix(".git").split("/")
        owner, repo_name = (parts if len(parts) == 2 else (None, None))
    else:
        owner, repo_name = None, None
    if (
        not owner
        or not repo_name
        or not re.fullmatch(r"[A-Za-z0-9_.-]+", owner)
        or not re.fullmatch(r"[A-Za-z0-9_.-]+", repo_name)
    ):
        raise PrelabelGateError("origin is not a GitHub repository")
    api_root = f"https://api.github.com/repos/{owner}/{repo_name}"
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "S7-EDB-amendment-verifier",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"

    def request_bytes(url: str, *, raw: bool = False) -> bytes:
        request_headers = dict(headers)
        if raw:
            request_headers["Accept"] = "application/vnd.github.raw+json"
        request = urllib.request.Request(url, headers=request_headers)
        try:
            with opener(request, timeout=30) as response:
                return response.read()
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise PrelabelGateError("GitHub evaluator-amendment verification failed") from exc

    try:
        commit_data = json.loads(
            request_bytes(f"{api_root}/commits/{commit}").decode("utf-8")
        )
        repository_data = json.loads(request_bytes(api_root).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PrelabelGateError("GitHub returned malformed amendment metadata") from exc
    if not isinstance(commit_data, dict) or commit_data.get("sha") != commit:
        raise PrelabelGateError("GitHub amendment commit SHA differs")
    try:
        commit_time = _parse_utc(
            commit_data["commit"]["committer"]["date"],
            "GitHub evaluator amendment commit time",
        )
    except (KeyError, TypeError) as exc:
        raise PrelabelGateError("GitHub amendment commit has no timestamp") from exc
    branch = repository_data.get("default_branch") if isinstance(repository_data, dict) else None
    if not isinstance(branch, str) or not branch:
        raise PrelabelGateError("GitHub repository has no default branch")
    compare_url = (
        f"{api_root}/compare/{commit}...{urllib.parse.quote(branch, safe='')}"
    )
    try:
        compare = json.loads(request_bytes(compare_url).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PrelabelGateError("GitHub amendment ancestry response is malformed") from exc
    if not isinstance(compare, dict) or compare.get("status") not in {"ahead", "identical"}:
        raise PrelabelGateError("evaluator amendment commit is not on GitHub default branch")
    verified = {}
    for path, expected_bytes in sorted(local_files.items()):
        if (
            not isinstance(path, str)
            or path.startswith("/")
            or "\\" in path
            or any(part in {"", ".", ".."} for part in path.split("/"))
        ):
            raise PrelabelGateError("evaluator amendment artifact path is unsafe")
        url = (
            f"{api_root}/contents/{urllib.parse.quote(path, safe='/')}"
            f"?ref={urllib.parse.quote(commit, safe='')}"
        )
        remote_bytes = request_bytes(url, raw=True)
        if remote_bytes != expected_bytes:
            raise PrelabelGateError(
                f"local evaluator amendment artifact differs from GitHub: {path}"
            )
        verified[path] = sha256_bytes(remote_bytes)
    remote_read_at = datetime.now(timezone.utc)
    if (
        commit_time > attested_at
        or attested_at > remote_read_at
        or commit_time > remote_read_at
    ):
        raise PrelabelGateError(
            "evaluator amendment remote read/attestation timing is inconsistent"
        )
    return {
        "commit_sha": commit,
        "commit_time_utc": commit_time.isoformat(timespec="seconds").replace(
            "+00:00", "Z"
        ),
        "commit_time_utc": commit_time.isoformat(timespec="seconds").replace(
            "+00:00", "Z"
        ),
        "attested_at_utc": attested_at.isoformat(timespec="seconds").replace(
            "+00:00", "Z"
        ),
        "remote_receipt_read_at_utc": remote_read_at.isoformat(
            timespec="microseconds"
        ).replace("+00:00", "Z"),
        "default_branch": branch,
        "verified_files_sha256": json.dumps(verified, sort_keys=True),
    }


def _verify_dependency_hashes(
    dependencies: object,
    *,
    repository: Path,
    allowed_changed_dependency: tuple[Path, str] | None = None,
) -> dict[str, str]:
    if not isinstance(dependencies, list) or not dependencies:
        raise PrelabelGateError("final freeze has no dependency inventory")
    verified: dict[str, str] = {}
    for item in dependencies:
        if not isinstance(item, dict) or set(item) != {"path", "sha256"}:
            raise PrelabelGateError("malformed frozen dependency entry")
        relative = item["path"]
        expected = _require_sha(item["sha256"], f"dependency {relative}")
        if not isinstance(relative, str) or Path(relative).is_absolute() or ".." in Path(relative).parts:
            raise PrelabelGateError("unsafe frozen dependency path")
        path = (repository / relative).resolve()
        if not path.is_relative_to(repository.resolve()) or not path.is_file():
            raise PrelabelGateError("frozen dependency is absent or outside repository")
        actual = sha256_file(path)
        freeze_binding = actual
        if actual != expected:
            allowed = False
            if allowed_changed_dependency is not None:
                allowed_path, allowed_sha256 = allowed_changed_dependency
                allowed = (
                    path.resolve() == allowed_path.resolve()
                    and actual == allowed_sha256
                )
            if not allowed:
                raise PrelabelGateError(f"frozen dependency changed: {relative}")
            freeze_binding = expected
        if relative in verified:
            raise PrelabelGateError("duplicate frozen dependency path")
        # The returned inventory remains the original freeze binding.
        verified[relative] = freeze_binding
    return verified


def _validate_sanitized_chain(
    sanitized_chain: Mapping[str, Any],
    *,
    chain_bytes: bytes,
    model_roster_sha256: str,
    model_roster_receipt_sha256: str,
    group_pair_digest_sha256: str,
) -> None:
    if (
        sanitized_chain.get("schema_version") != SANITIZED_CHAIN_SCHEMA
        or sanitized_chain.get("status") != "COMPLETE"
    ):
        raise PrelabelGateError("sanitized custody receipt chain is incomplete")
    previous = sanitized_chain.get("historical_prechecks")
    if previous != [
        {
            "attempt": 1,
            "result": "FAILED_BEFORE_FROZEN_AUDIT_ENTRY",
            "reason": "WRAPPER_FIELD_NAME_MISMATCH",
            "classification_result_produced": False,
        },
        {
            "attempt": 2,
            "result": "FAILED_BEFORE_FROZEN_AUDIT_ENTRY",
            "reason": "RECEIPT_CHAIN_MISMATCH",
            "classification_result_produced": False,
            "atr_access_status": "UNABLE_TO_DETERMINE",
        },
    ]:
        raise PrelabelGateError("sanitized chain rewrote or omitted historical precheck outcomes")
    audit = sanitized_chain.get("successful_audit")
    audit_tools = sanitized_chain.get("audit_tools")
    if (
        not isinstance(audit, dict)
        or not isinstance(audit.get("completed_at_utc"), str)
        or not re.fullmatch(
            r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z",
            audit["completed_at_utc"],
        )
        or not isinstance(audit_tools, dict)
        or not SHA256_RE.fullmatch(
            str(audit_tools.get("custody_wrapper_sha256", ""))
        )
        or not SHA256_RE.fullmatch(str(audit.get("unique_ledger_entry_sha256", "")))
        or not SHA256_RE.fullmatch(str(audit.get("audit_summary_sha256", "")))
        or audit.get("rule_audit_rerun") is not False
        or audit.get("status") != "PASS"
        or audit.get("successful_audit_ledger_entry_count") != 1
    ):
        raise PrelabelGateError("sanitized chain lacks the unique successful audit ledger/time")
    required_hashes = (
        ("header_derivation", "old_ingress_header_schema_manifest_sha256"),
        ("header_derivation", "new_rebuilt_header_schema_sha256"),
        ("header_derivation", "producer_sha256"),
        ("header_derivation", "configuration_sha256"),
        ("input_inventory", "records_inventory_sha256"),
        ("input_inventory", "annotation_hash_manifest_sha256"),
        ("roster_binding", "model_metadata_roster_sha256"),
        ("roster_binding", "model_roster_receipt_sha256"),
        ("roster_binding", "sorted_record_group_pair_digest_sha256"),
        ("audit_tools", "frozen_audit_runner_sha256"),
        ("audit_tools", "frozen_codebook_sha256"),
        ("audit_tools", "frozen_annotation_core_sha256"),
        ("audit_tools", "frozen_converter_sha256"),
        ("audit_tools", "custody_wrapper_sha256"),
    )
    for section, key in required_hashes:
        value = sanitized_chain.get(section, {}).get(key)
        if not isinstance(value, str) or not SHA256_RE.fullmatch(value):
            raise PrelabelGateError(f"sanitized chain lacks valid {section}.{key}")
    audit_summary_path = HERE / "s7_edb_audit_summary_v1.json"
    audit_summary_bytes = audit_summary_path.read_bytes()
    if (
        sha256_bytes(audit_summary_bytes) != audit["audit_summary_sha256"]
        or _read_json(audit_summary_path).get("audit_status") != "PASS"
    ):
        raise PrelabelGateError("sanitized chain does not bind the frozen audit summary")
    if (
        sanitized_chain["roster_binding"]["model_metadata_roster_sha256"]
        != model_roster_sha256
        or sanitized_chain["roster_binding"]["model_roster_receipt_sha256"]
        != model_roster_receipt_sha256
        or sanitized_chain["roster_binding"]["sorted_record_group_pair_digest_sha256"]
        != group_pair_digest_sha256
    ):
        raise PrelabelGateError("sanitized receipt chain does not bind the current roster/groups")
    try:
        parsed_bytes = json.loads(chain_bytes)
    except (TypeError, json.JSONDecodeError) as exc:
        raise PrelabelGateError("sanitized chain bytes are malformed") from exc
    if not isinstance(parsed_bytes, dict) or parsed_bytes != dict(sanitized_chain):
        raise PrelabelGateError("sanitized chain bytes differ from parsed receipt")


def _validate_prelabel_contract(
    *,
    eligibility: Mapping[str, Any],
    final_freeze: Mapping[str, Any],
    authorization: Mapping[str, Any],
    readiness: Mapping[str, Any],
    sanitized_chain: Mapping[str, Any],
    phase1_result: Mapping[str, Any],
    phase1_result_path: Path,
    phase1_result_bytes: bytes,
    phase1_result_sha256: str,
    phase2_result: Mapping[str, Any],
    phase2_result_path: Path,
    phase2_result_bytes: bytes,
    phase2_result_sha256: str,
    phase3_result: Mapping[str, Any],
    phase3_result_path: Path,
    phase3_result_bytes: bytes,
    phase3_result_sha256: str,
    phase3_incart_transfer: Mapping[str, Any],
    phase3_incart_transfer_path: Path,
    phase3_incart_transfer_bytes: bytes,
    phase3_incart_transfer_sha256: str,
    system_selection: Mapping[str, Any],
    system_selection_path: Path,
    system_selection_bytes: bytes,
    system_selection_sha256: str,
    dev_group_differences: Mapping[str, Any],
    dev_group_differences_path: Path,
    dev_group_differences_bytes: bytes,
    dev_group_differences_sha256: str,
    mdd_receipt: Mapping[str, Any],
    mdd_receipt_path: Path,
    mdd_receipt_bytes: bytes,
    mdd_receipt_sha256: str,
    eligibility_path: Path,
    eligibility_bytes: bytes,
    readiness_path: Path,
    readiness_bytes: bytes,
    sanitized_chain_path: Path,
    sanitized_chain_bytes: bytes,
    eligibility_sha256: str,
    readiness_sha256: str,
    sanitized_chain_sha256: str,
    custody_root: Path,
    evaluator_defect_new_sha256: str | None,
    push_attestation: Mapping[str, Any],
    repository: Path,
    orchestrator_path: Path,
    evaluator_path: Path,
    converter_path: Path,
    authorization_path: Path,
    score_receipt: Mapping[str, Any],
    score_receipt_path: Path,
    score_receipt_bytes: bytes,
    signal_receipt: Mapping[str, Any],
    signal_receipt_sha256: str,
    harness_dir: Path,
    final_freeze_sha256: str,
    model_roster_sha256: str,
    model_roster_receipt_sha256: str,
    group_pair_digest_sha256: str,
    github_verifier: Callable[..., Mapping[str, str]],
    additional_github_files: Mapping[str, bytes] | None = None,
) -> dict[str, Any]:
    if eligibility.get("schema_version") != ELIGIBILITY_SCHEMA:
        raise PrelabelGateError("unsupported DEV eligibility receipt")
    first = eligibility.get("first_complete_dev_run")
    if (
        not isinstance(first, dict)
        or first.get("complete") is not True
        or first.get("run_ordinal") != 1
        or first.get("all_expected_folds_complete") is not True
        or first.get("classification")
        not in {
            "COMBINATION_EFFECTIVE",
            "POSITIVE_SMALL",
            "NO_ZERO_SHOT_GAIN",
            "HARMFUL",
        }
        or not first.get("run_id")
        or not SHA256_RE.fullmatch(str(first.get("runner_sha256", "")))
    ):
        raise PrelabelGateError("first complete DEV decision did not qualify")
    if (
        phase1_result.get("schema") != "s7-a4-phase1-result-v1"
        or phase1_result.get("outer", {}).get("summary", {}).get("decision")
        != first.get("classification")
    ):
        raise PrelabelGateError("DEV classification differs from the bound Phase 1 result")
    if sha256_bytes(phase1_result_bytes) != phase1_result_sha256:
        raise PrelabelGateError("Phase 1 result bytes differ from their frozen SHA-256")
    if sha256_bytes(phase2_result_bytes) != phase2_result_sha256:
        raise PrelabelGateError("Phase 2 result bytes differ from their frozen SHA-256")
    if (
        sha256_bytes(phase3_result_bytes) != phase3_result_sha256
        or sha256_bytes(phase3_incart_transfer_bytes)
        != phase3_incart_transfer_sha256
    ):
        raise PrelabelGateError("Phase 3 result bytes differ from their frozen SHA-256")
    if sha256_bytes(system_selection_bytes) != system_selection_sha256:
        raise PrelabelGateError("system-selection bytes differ from their frozen SHA-256")
    try:
        expected_selection = system_selector.select_system(
            phase1_result=phase1_result,
            phase1_result_sha256=phase1_result_sha256,
            phase2_result=phase2_result,
            phase2_result_sha256=phase2_result_sha256,
            phase3_result=phase3_result,
            phase3_result_sha256=phase3_result_sha256,
            phase3_incart_transfer=phase3_incart_transfer,
            phase3_incart_transfer_sha256=phase3_incart_transfer_sha256,
            first_complete_dev_run=first,
        )
    except system_selector.SystemSelectionError as exc:
        raise PrelabelGateError(
            f"Phase 1/2/3 selection inputs are invalid: {exc}"
        ) from exc
    if dict(system_selection) != expected_selection:
        raise PrelabelGateError(
            "system-selection receipt differs from recomputed selection"
        )
    if (
        eligibility.get("system_selection") != expected_selection
        or final_freeze.get("system_selection") != expected_selection
    ):
        raise PrelabelGateError(
            "eligibility/final freeze do not bind the selected system"
        )
    if expected_selection.get("status") != "SELECTED":
        raise PrelabelGateError("EDB system-selection table returned BLOCKED")
    phase1_final = phase1_result.get("final")
    phase1_combination = (
        phase1_final.get("combination")
        if isinstance(phase1_final, Mapping)
        else None
    )
    if (
        not isinstance(phase1_combination, str)
        or not phase1_combination
        or expected_selection.get("phase1_combination") != phase1_combination
    ):
        raise PrelabelGateError("final combination differs from the bound Phase 1 result")
    p1_binding = eligibility.get("final_combination")
    if not isinstance(p1_binding, Mapping):
        raise PrelabelGateError("Phase 1 final-combination binding is missing")
    p2_final_contract = None
    p3_final_contract = None
    if expected_selection["route"] == "phase1_plus_phase3_readout":
        if p1_binding.get("combination") != phase1_combination:
            raise PrelabelGateError("P3 route does not bind the Phase 1 expert combination")
        final = eligibility.get("selected_system")
        selected_p3_arm = expected_selection.get("selected_p3_arm")
        expected_final_arm = f"{selected_p3_arm}_FINAL"
        if (
            not isinstance(final, Mapping)
            or final.get("system_id") != "PHASE1_PLUS_P3_READOUT"
            or final.get("phase1_combination") != phase1_combination
            or final.get("p3_arm") != selected_p3_arm
            or final.get("arm_name") != expected_final_arm
            or final.get("is_b0") is not False
        ):
            raise PrelabelGateError("P3 route lacks its selected-system eligibility binding")
        p3_final_contract = _validate_p3_final_freeze(
            final_freeze=final_freeze,
            repository=repository,
            expected_phase1_combination=phase1_combination,
            selected_p3_arm=selected_p3_arm,
            phase1_result_sha256=phase1_result_sha256,
            phase2_result_sha256=phase2_result_sha256,
            phase3_result_sha256=phase3_result_sha256,
            phase3_incart_transfer_sha256=phase3_incart_transfer_sha256,
            system_selection_sha256=system_selection_sha256,
        )
    elif expected_selection["route"] == "phase1_eligible":
        final = p1_binding
        if (
            final.get("is_b0") is not False
            or final.get("arm_name") != phase1_combination
            or final.get("combination") != phase1_combination
        ):
            raise PrelabelGateError("final combination is B0 or differs from Phase 1")
    elif expected_selection["route"] == "phase1_plus_phase2_readout":
        if p1_binding.get("combination") != phase1_combination:
            raise PrelabelGateError("P2 route does not bind the Phase 1 expert combination")
        final = eligibility.get("selected_system")
        if (
            not isinstance(final, Mapping)
            or final.get("system_id") != "PHASE1_PLUS_P2_READOUT"
            or final.get("phase1_combination") != phase1_combination
            or final.get("arm_name") != "P2_FINAL"
            or final.get("is_b0") is not False
        ):
            raise PrelabelGateError("P2 route lacks its selected-system eligibility binding")
        p2_final_contract = _validate_p2_final_freeze(
            final_freeze=final_freeze,
            repository=repository,
            expected_phase1_combination=phase1_combination,
            phase1_result_sha256=phase1_result_sha256,
            phase2_result_sha256=phase2_result_sha256,
            system_selection_sha256=system_selection_sha256,
        )
    else:
        raise PrelabelGateError("system-selection route is not registered")
    final_arm = final.get("arm_name")
    if not isinstance(final_arm, str) or final_arm == "B0":
        raise PrelabelGateError("selected final system arm is invalid")
    if expected_selection["route"] == "phase1_eligible" and final.get(
        "combination"
    ) != phase1_combination:
        raise PrelabelGateError("final combination differs from the bound Phase 1 result")
    final_commit = final.get("commit_sha")
    leave_one_out = final.get("leave_one_out_arms", [])
    if (
        not isinstance(final_commit, str)
        or not GIT_SHA_RE.fullmatch(final_commit)
        or not isinstance(leave_one_out, list)
        or len(leave_one_out) > 3
        or len(leave_one_out) != len(set(leave_one_out))
        or any(
            not isinstance(arm, str) or not arm or arm in {"B0", final_arm}
            for arm in leave_one_out
        )
    ):
        raise PrelabelGateError("final combination commit or leave-one-out arm list is invalid")

    if final_freeze.get("schema_version") != FINAL_FREEZE_SCHEMA or final_freeze.get("status") != "FROZEN":
        raise PrelabelGateError("final combination/dependency freeze is missing")
    frozen_final = final_freeze.get("final_combination")
    if (
        not isinstance(frozen_final, dict)
        or frozen_final.get("arm_name") != final_arm
        or frozen_final.get("is_b0") is not False
        or frozen_final.get("commit_sha") != final.get("commit_sha")
    ):
        raise PrelabelGateError("frozen final combination differs from the DEV receipt")
    dependency_roles = final_freeze.get("dependency_roles")
    dependency_inventory = final_freeze.get("dependencies")
    allowed_evaluator_dependency = None
    if evaluator_defect_new_sha256 is not None:
        frozen_evaluator_sha256 = (
            dependency_roles.get("custody_evaluator")
            if isinstance(dependency_roles, dict)
            else None
        )
        matching_evaluator_dependencies = [
            item
            for item in dependency_inventory
            if isinstance(item, dict)
            and item.get("sha256") == frozen_evaluator_sha256
        ] if isinstance(dependency_inventory, list) else []
        if len(matching_evaluator_dependencies) != 1:
            raise PrelabelGateError(
                "evaluator-defect exception cannot identify one frozen evaluator dependency"
            )
        frozen_path = (
            repository / matching_evaluator_dependencies[0]["path"]
        ).resolve()
        if (
            not frozen_path.is_relative_to(repository.resolve())
            or not frozen_path.is_file()
            or sha256_file(frozen_path) != frozen_evaluator_sha256
        ):
            raise PrelabelGateError(
                "evaluator-defect path changed the immutable frozen dependency copy"
            )
    dependency_hashes = _verify_dependency_hashes(
        dependency_inventory,
        repository=repository,
        allowed_changed_dependency=allowed_evaluator_dependency,
    )
    selected_final_contract = p3_final_contract or p2_final_contract
    if selected_final_contract is not None:
        for role, descriptor in selected_final_contract["artifacts"].items():
            if role == "scorer_contract":
                continue
            if dependency_hashes.get(descriptor["path"]) != descriptor["sha256"]:
                raise PrelabelGateError(
                    f"selected-system artifact is absent from frozen dependency inventory: {role}"
                )
    required_roles = {
        "streaming_scorer",
        "renderer",
        "b0_reference",
        "converter",
        "codebook",
        "annotation_core",
        "custody_evaluator",
        "s4_metrics",
        "signal_exporter",
        "custody_permission_test",
        "custody_access_guard",
        "score_entrypoint",
    }
    if (
        not isinstance(dependency_roles, dict)
        or set(dependency_roles) != required_roles
        or any(
            not SHA256_RE.fullmatch(str(value))
            or value not in dependency_hashes.values()
            for value in dependency_roles.values()
        )
    ):
        raise PrelabelGateError("final freeze lacks complete scorer/renderer/dependency bindings")
    current_role_hashes = {
        "converter": sha256_file(converter_path),
        "codebook": sha256_file(converter_path.with_name("edb_s7_codebook_v1.json")),
        "annotation_core": sha256_file(converter_path.with_name("edb_annotation_core.py")),
        "custody_evaluator": sha256_file(evaluator_path),
        "signal_exporter": sha256_file(HERE / "s7_edb_signal_exporter.py"),
        "custody_permission_test": sha256_file(
            HERE / "s7_edb_custody_permission_check.py"
        ),
        "custody_access_guard": sha256_file(
            HERE / "s7_edb_model_access_guard.py"
        ),
        "score_entrypoint": sha256_file(HERE / "s7_edb_score_entrypoint.py"),
        "s4_metrics": sha256_file(harness_dir / "s4_metrics.py"),
    }
    changed_roles = {
        role: digest
        for role, digest in current_role_hashes.items()
        if dependency_roles[role] != digest
    }
    if changed_roles and (
        evaluator_defect_new_sha256 is None
        or changed_roles != {"custody_evaluator": evaluator_defect_new_sha256}
    ):
        raise PrelabelGateError("frozen dependency differs from the code actually executed")
    boundary = final_freeze.get("custody_boundary")
    permission_receipt_path = (
        boundary.get("permission_receipt_path") if isinstance(boundary, dict) else None
    )
    if (
        not isinstance(permission_receipt_path, str)
        or Path(permission_receipt_path).is_absolute()
        or ".." in Path(permission_receipt_path).parts
        or permission_receipt_path not in dependency_hashes
    ):
        raise PrelabelGateError("permission-test receipt path is not uniquely frozen")
    permission_receipt_file = (repository / permission_receipt_path).resolve()
    if (
        not permission_receipt_file.is_relative_to(repository.resolve())
        or sha256_file(permission_receipt_file)
        != dependency_hashes[permission_receipt_path]
        or boundary.get("permission_receipt_sha256")
        != dependency_hashes[permission_receipt_path]
    ):
        raise PrelabelGateError("permission-test receipt hash is not frozen")
    permission_receipt = _read_json(permission_receipt_file)
    same_account = boundary.get("same_account_or_agent")
    permission_status = permission_receipt.get("status")
    canary_digest = permission_receipt.get("canary_sha256")
    canary_read_ok = (
        permission_receipt.get("canary_read_succeeded") is True
        and isinstance(permission_receipt.get("canary_bytes_read"), int)
        and permission_receipt["canary_bytes_read"] > 0
        and isinstance(canary_digest, str)
        and SHA256_RE.fullmatch(canary_digest)
    )
    permission_result_accepted = (
        permission_status == "SAME_IDENTITY_DISCLOSED"
        and same_account is True
        and permission_receipt.get("same_identity_disclosed") is True
        and canary_read_ok
    ) or (
        permission_status == "VERIFIED"
        and same_account is False
        and permission_receipt.get("annotation_directory_read_denied_to_model") is True
        and permission_receipt.get("canary_read_succeeded") is False
        and permission_receipt.get("canary_read_errno") in {"EACCES", "EPERM"}
    )
    if (
        boundary.get("schema_version") != "S7_EDB_CUSTODY_BOUNDARY_V1"
        or boundary.get("status") != permission_status
        or boundary.get("annotation_directory_read_denied_to_model")
        is not permission_receipt.get("annotation_directory_read_denied_to_model")
        or boundary.get("permission_test_sha256")
        != dependency_roles["custody_permission_test"]
        or permission_receipt.get("schema_version") != "S7_EDB_CUSTODY_BOUNDARY_V1"
        or not permission_result_accepted
        or not isinstance(permission_receipt.get("performed_at_utc"), str)
        or not re.fullmatch(
            r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z",
            permission_receipt["performed_at_utc"],
        )
        or not SHA256_RE.fullmatch(
            str(permission_receipt.get("permission_test_command_sha256", ""))
        )
        or not SHA256_RE.fullmatch(
            str(permission_receipt.get("annotation_directory_acl_sha256", ""))
        )
        or not SHA256_RE.fullmatch(
            str(permission_receipt.get("canary_path_sha256", ""))
        )
        or permission_receipt.get("canary_relative_path")
        != permission_check.CANARY_RELATIVE_PATH
        or permission_receipt.get("custody_root_path_sha256")
        != sha256_bytes(str(custody_root.expanduser().resolve()).encode("utf-8"))
        or permission_receipt.get("permission_test_tool_sha256")
        != dependency_roles["custody_permission_test"]
        or not isinstance(same_account, bool)
        or boundary.get("same_identity_disclosed") is not True
        or permission_receipt.get("same_account_or_agent") != same_account
        or permission_receipt.get("same_identity_disclosed") is not True
    ):
        raise PrelabelGateError("custody annotation-directory/canary probe is incomplete")
    if (
        final_freeze.get("scorer", {}).get("b0_compatibility_status") != "VERIFIED"
        or final_freeze.get("scorer", {}).get("renderer_frozen") is not True
        or final_freeze.get("scorer", {}).get("streaming_scorer_sha256")
        != dependency_roles["streaming_scorer"]
        or final_freeze.get("scorer", {}).get("renderer_sha256")
        != dependency_roles["renderer"]
        or final_freeze.get("scorer", {}).get("b0_reference_sha256")
        != dependency_roles["b0_reference"]
        or final_freeze.get("scorer", {}).get("score_entrypoint_sha256")
        != dependency_roles["score_entrypoint"]
    ):
        raise PrelabelGateError("EDB scorer/renderer/B0 compatibility is not frozen")

    if (
        authorization.get("schema_version") != "EDB_OWNER_AUTHORIZATION_V2_STAGE7"
        or authorization.get("authorization_status") != "CONFIRMED"
        or authorization.get("owner_confirmed_at_utc") != "2026-12-10"
        or authorization.get("research_purpose")
        != "Academic research: Stage 7 final-combination transfer test (PREREG_S7_EDB.md)"
        or authorization.get("release_scope")
        != "AGGREGATE_METRICS_AND_GROUP_LEVEL_DIFFERENCES"
        or authorization.get("no_redistribution") is not True
        or authorization.get("stage7_reallocation", {}).get("status") != "VALID"
        or authorization.get("stage7_reallocation", {}).get(
            "reallocated_before_any_stage6_w2_result"
        ) is not True
        or authorization.get("p5_development_gate") != "STOP_NOT_APPLICABLE_TO_STAGE7"
    ):
        raise PrelabelGateError("Stage 7 authorization V2 is invalid")

    if (
        readiness.get("schema_version") != READINESS_SCHEMA
        or readiness.get("status") != "READY_TO_SCORE"
        or readiness.get("reviewer_model") not in {"Sonnet", "Claude Sonnet"}
        or readiness.get("decision") != "READY_TO_SCORE"
    ):
        raise PrelabelGateError("Sonnet READY_TO_SCORE review is absent")
    reviewed = readiness.get("reviewed_sha256")
    expected_reviewed = {
        "orchestrator": sha256_file(orchestrator_path),
        "evaluator": (
            dependency_roles["custody_evaluator"]
            if evaluator_defect_new_sha256 is not None
            else sha256_file(evaluator_path)
        ),
        "converter": sha256_file(converter_path),
        "authorization": sha256_file(authorization_path),
        "signal_exporter": dependency_roles["signal_exporter"],
        "streaming_scorer": dependency_roles["streaming_scorer"],
        "renderer": dependency_roles["renderer"],
        "b0_reference": dependency_roles["b0_reference"],
        "codebook": dependency_roles["codebook"],
        "annotation_core": dependency_roles["annotation_core"],
        "s4_metrics": dependency_roles["s4_metrics"],
        "custody_permission_test": dependency_roles["custody_permission_test"],
        "custody_access_guard": dependency_roles["custody_access_guard"],
        "score_entrypoint": dependency_roles["score_entrypoint"],
    }
    if reviewed != expected_reviewed:
        raise PrelabelGateError("READY_TO_SCORE review does not bind current tool hashes")

    _validate_sanitized_chain(
        sanitized_chain,
        chain_bytes=sanitized_chain_bytes,
        model_roster_sha256=model_roster_sha256,
        model_roster_receipt_sha256=model_roster_receipt_sha256,
        group_pair_digest_sha256=group_pair_digest_sha256,
    )

    group_differences = dev_group_differences.get("group_differences")
    audit_summary_path = HERE / "s7_edb_audit_summary_v1.json"
    audit_summary_bytes = audit_summary_path.read_bytes()
    audit_summary = _read_json(audit_summary_path)
    if (
        not isinstance(group_differences, list)
        or len(group_differences) < 2
        or not all(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(float(value))
            for value in group_differences
        )
    ):
        raise PrelabelGateError("DEV group-differences artifact is malformed")
    try:
        expected_dev_group_differences = (
            dev_group_derivation.derive_selected_system_group_differences(
                phase1_result,
                phase1_result_sha256=phase1_result_sha256,
                phase2_result=phase2_result,
                phase2_result_sha256=phase2_result_sha256,
                phase3_result=phase3_result,
                phase3_result_sha256=phase3_result_sha256,
                phase3_incart_transfer=phase3_incart_transfer,
                phase3_incart_transfer_sha256=phase3_incart_transfer_sha256,
                selection=expected_selection,
                selection_sha256=system_selection_sha256,
                derivation_tool_sha256=sha256_file(
                    HERE / "derive_s7_edb_dev_group_differences.py"
                ),
            )
        )
    except ValueError as exc:
        raise PrelabelGateError(
            f"selected-system DEV differences cannot be rederived: {exc}"
        ) from exc
    if dict(dev_group_differences) != expected_dev_group_differences:
        raise PrelabelGateError(
            "DEV group-differences artifact differs from selected-system OOF rows"
        )
    expected_mdd = calculate_mdd(
        dev_group_differences=group_differences,
        effective_edb_groups=audit_summary.get("effective_subject_groups", 0),
    )
    if (
        dev_group_differences.get("schema_version")
        != "S7_EDB_DEV_GROUP_DIFFERENCES_V1"
        or dev_group_differences.get("derivation_tool_sha256")
        != sha256_file(HERE / "derive_s7_edb_dev_group_differences.py")
        or dev_group_differences.get("phase1_result_sha256")
        != phase1_result_sha256
        or not isinstance(group_differences, list)
        or not group_differences
        or dev_group_differences.get("group_count") != len(group_differences)
        or sha256_bytes(dev_group_differences_bytes) != dev_group_differences_sha256
        or mdd_receipt.get("schema_version") != "S7_EDB_MDD_V1"
        or mdd_receipt.get("effective_edb_groups")
        != audit_summary.get("effective_subject_groups")
        or audit_summary.get("schema_version") != "S7_EDB_AUDIT_SUMMARY_V1"
        or audit_summary.get("audit_status") != "PASS"
        or audit_summary.get("effective_subject_groups")
        != EXPECTED_AUDIT_EFFECTIVE_GROUPS
        or mdd_receipt.get("audit_summary_sha256")
        != sha256_bytes(audit_summary_bytes)
        or mdd_receipt.get("phase1_result_sha256") != phase1_result_sha256
        or mdd_receipt.get("phase2_result_sha256") != phase2_result_sha256
        or mdd_receipt.get("phase3_result_sha256") != phase3_result_sha256
        or mdd_receipt.get("phase3_incart_transfer_sha256")
        != phase3_incart_transfer_sha256
        or mdd_receipt.get("selection_receipt_sha256") != system_selection_sha256
        or mdd_receipt.get("selected_system") != expected_selection.get("system_id")
        or mdd_receipt.get("derived_group_differences_sha256")
        != dev_group_differences_sha256
        or mdd_receipt.get("derivation_tool_sha256")
        != dev_group_differences.get("derivation_tool_sha256")
        or mdd_receipt.get("mdd_tool_sha256")
        != sha256_file(HERE / "calculate_s7_edb_mdd.py")
        or mdd_receipt.get("derived_dev_group_count")
        != dev_group_differences.get("group_count")
        or mdd_receipt.get("sigma_dev") != expected_mdd["sigma_dev"]
        or mdd_receipt.get("mdd_from_sigma_dev")
        != expected_mdd["mdd_from_sigma_dev"]
        or mdd_receipt.get("sensitivity_grid")
        != expected_mdd["sensitivity_grid"]
        or sha256_bytes(mdd_receipt_bytes) != mdd_receipt_sha256
    ):
        raise PrelabelGateError(
            "MDD receipt does not bind Phase 1/2/3 selection, derived DEV differences, and 62 EDB groups"
        )

    contrast = final
    if score_receipt.get("frozen_combination_commit_sha") != contrast.get("commit_sha"):
        raise PrelabelGateError("score receipt is not bound to the frozen final combination")
    if (
        score_receipt.get("system_id") != expected_selection.get("system_id")
        or score_receipt.get("system_selection_sha256") != system_selection_sha256
    ):
        raise PrelabelGateError("score receipt is not bound to the selected EDB system")
    selected_final_contract = p3_final_contract or p2_final_contract
    scorer_contract_descriptor = (
        selected_final_contract["artifacts"]["scorer_contract"]
        if selected_final_contract is not None
        else final_freeze.get("scorer_contract")
    )
    if (
        not isinstance(scorer_contract_descriptor, Mapping)
        or set(scorer_contract_descriptor) != {"path", "sha256"}
        or not isinstance(scorer_contract_descriptor.get("path"), str)
        or Path(scorer_contract_descriptor["path"]).is_absolute()
        or ".." in Path(scorer_contract_descriptor["path"]).parts
    ):
        raise PrelabelGateError("final freeze lacks its exact frozen scorer contract")
    scorer_contract_path = (
        repository / scorer_contract_descriptor["path"]
    ).resolve()
    if (
        not scorer_contract_path.is_relative_to(repository.resolve())
        or not scorer_contract_path.is_file()
        or sha256_file(scorer_contract_path) != scorer_contract_descriptor["sha256"]
        or score_receipt.get("scorer_contract_sha256")
        != scorer_contract_descriptor["sha256"]
    ):
        raise PrelabelGateError(
            "score receipt differs from the final-freeze scorer contract"
        )
    scorer_contract = _read_json(scorer_contract_path)
    scorer_bindings = scorer_contract.get("score_receipt_bindings")
    if (
        scorer_contract.get("schema_version")
        != "S7_EDB_FROZEN_SCORER_CONTRACT_V1"
        or scorer_contract.get("status") != "FROZEN"
        or scorer_contract.get("system_id") != expected_selection.get("system_id")
        or scorer_contract.get("system_selection_sha256") != system_selection_sha256
        or scorer_contract.get("frozen_system_commit_sha") != final.get("commit_sha")
        or scorer_contract.get("score_entrypoint_sha256")
        != dependency_roles["score_entrypoint"]
        or not isinstance(scorer_bindings, Mapping)
        or "final_freeze_receipt_sha256" in scorer_bindings
        or scorer_bindings.get("dependency_hashes") != dependency_hashes
        or any(score_receipt.get(key) != value for key, value in scorer_bindings.items())
        or score_receipt.get("allowed_arms") != scorer_contract.get("allowed_arms")
        or score_receipt.get("primary_contrast")
        != scorer_contract.get("primary_contrast")
        or score_receipt.get("scorer_module_sha256")
        != scorer_contract.get("scorer_module_sha256")
        or score_receipt.get("model_bundle_sha256")
        != scorer_contract.get("model_bundle_sha256")
    ):
        raise PrelabelGateError(
            "score receipt differs from the frozen selected-system scorer contract"
        )
    if p2_final_contract is not None or p3_final_contract is not None:
        model_bundle_sha = selected_final_contract["artifacts"][
            "three_seed_ensemble_bundle"
        ]["sha256"]
        if (
            score_receipt.get("model_bundle_sha256") != model_bundle_sha
        ):
            raise PrelabelGateError(
                "score receipt differs from the frozen selected-system ensemble contract"
            )
    if p3_final_contract is not None:
        selected_arm = f"{p3_final_contract['selected_p3_arm']}_FINAL"
        if (
            scorer_contract.get("selected_p3_arm")
            != p3_final_contract["selected_p3_arm"]
            or scorer_contract.get("allowed_arms") != ["B0", selected_arm]
            or scorer_contract.get("primary_contrast")
            != {"reference_arm": "B0", "contrast_arm": selected_arm}
            or score_receipt.get("allowed_arms") != ["B0", selected_arm]
            or score_receipt.get("primary_contrast")
            != {"reference_arm": "B0", "contrast_arm": selected_arm}
            or score_receipt.get("phase3_result_sha256") != phase3_result_sha256
            or score_receipt.get("phase3_incart_transfer_sha256")
            != phase3_incart_transfer_sha256
        ):
            raise PrelabelGateError(
                "score receipt/scorer contract do not bind the selected P3 arm"
            )
    if score_receipt.get("dependency_hashes") != dependency_hashes:
        raise PrelabelGateError("score receipt dependency hashes differ from final freeze")
    if score_receipt.get("final_freeze_receipt_sha256") != final_freeze_sha256:
        raise PrelabelGateError("score receipt does not bind the final freeze receipt")
    if (
        score_receipt.get("signal_receipt_sha256") != signal_receipt_sha256
        or score_receipt.get("model_roster_sha256") != model_roster_sha256
        or score_receipt.get("model_roster_receipt_sha256")
        != model_roster_receipt_sha256
    ):
        raise PrelabelGateError("score receipt does not bind signal export and model roster")
    signal_sources = signal_receipt.get("source_metadata_sha256")
    if (
        signal_receipt.get("tool_sha256") != dependency_roles["signal_exporter"]
        or not isinstance(signal_sources, dict)
        or signal_sources.get("model_roster_sha256") != model_roster_sha256
        or signal_sources.get("model_roster_receipt_sha256")
        != model_roster_receipt_sha256
    ):
        raise PrelabelGateError("signal export is not bound to frozen exporter and roster")
    runtime_path_tokens = score_receipt.get("runtime_open_path_tokens")
    process_evidence = score_receipt.get("process_evidence")
    protected_root = custody_root.expanduser().resolve()
    if (
        score_receipt.get("custody_access_guard_sha256")
        != dependency_roles["custody_access_guard"]
        or score_receipt.get("score_entrypoint_sha256")
        != dependency_roles["score_entrypoint"]
        or score_receipt.get("protected_custody_root_sha256")
        != sha256_bytes(str(protected_root).encode("utf-8"))
        or score_receipt.get("custody_open_denied_attempt_count") != 0
        or score_receipt.get("subprocess_denied_attempt_count") != 0
        or score_receipt.get("audited_process_count") != 1
        or not isinstance(runtime_path_tokens, list)
        or not runtime_path_tokens
        or any(
            not isinstance(token, str)
            or not (
                re.fullmatch(r"[A-Za-z0-9_-]{1,64}:(?!/)(?!.*(?:^|/)\.\.(?:/|$)).+", token)
                or re.fullmatch(r"external-sha256:[0-9a-f]{64}", token)
            )
            for token in runtime_path_tokens
        )
        or runtime_path_tokens != sorted(set(runtime_path_tokens))
        or not SHA256_RE.fullmatch(
            str(score_receipt.get("private_absolute_path_log_sha256", ""))
        )
        or not isinstance(process_evidence, list)
        or len(process_evidence) != 1
    ):
        raise PrelabelGateError(
            "score receipt lacks sanitized process-local custody audit evidence"
        )
    process_row = process_evidence[0]
    if (
        not isinstance(process_row, dict)
        or not isinstance(process_row.get("pid"), int)
        or isinstance(process_row.get("pid"), bool)
        or process_row["pid"] <= 0
    ):
        raise PrelabelGateError("score receipt process evidence is malformed")
    started_at = _parse_utc(process_row.get("started_at_utc"), "score process start time")
    stopped_at = _parse_utc(process_row.get("stopped_at_utc"), "score process stop time")
    if stopped_at < started_at:
        raise PrelabelGateError("score process audit times are reversed")
    expected_runtime_tokens = set()
    for entry in score_receipt.get("segments", []):
        if not isinstance(entry, dict) or not isinstance(entry.get("scores"), dict):
            raise PrelabelGateError("score receipt segment paths are malformed")
        for descriptor in entry["scores"].values():
            if not isinstance(descriptor, dict) or not isinstance(descriptor.get("path"), str):
                raise PrelabelGateError("score receipt score-file path is malformed")
            expected_runtime_tokens.add(f"score_root:{descriptor['path']}")
    for entry in signal_receipt.get("export_directory_files", []):
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
            raise PrelabelGateError("signal receipt path is malformed")
        expected_runtime_tokens.add(f"signal_root:{entry['path']}")
    if not expected_runtime_tokens.issubset(set(runtime_path_tokens)):
        raise PrelabelGateError(
            "runtime open evidence omits score or signal files actually required by the receipt"
        )
    serialized_receipt = json.dumps(score_receipt, sort_keys=True)
    if str(protected_root) in serialized_receipt:
        raise PrelabelGateError("score receipt contains a custody-root path")
    bound_receipt_hashes = {
        "eligibility_receipt_sha256": eligibility_sha256,
        "dev_result_artifact_sha256": phase1_result_sha256,
        "phase2_result_sha256": phase2_result_sha256,
        "phase3_result_sha256": phase3_result_sha256,
        "phase3_incart_transfer_sha256": phase3_incart_transfer_sha256,
        "system_selection_receipt_sha256": system_selection_sha256,
        "dev_group_differences_sha256": dev_group_differences_sha256,
        "readiness_receipt_sha256": readiness_sha256,
        "authorization_sha256": sha256_file(authorization_path),
        "sanitized_chain_sha256": sanitized_chain_sha256,
        "mdd_receipt_sha256": mdd_receipt_sha256,
    }
    # These values are expected to describe the exact bytes passed to this gate;
    # callers attach their source hashes before entering this function.
    for key, expected in bound_receipt_hashes.items():
        if score_receipt.get(key) != expected:
            raise PrelabelGateError(f"score receipt does not bind {key}")
    if "github_commit_sha" in score_receipt or "github_path" in score_receipt:
        raise PrelabelGateError("GitHub commit/path must remain outside the score receipt")
    if score_receipt.get("dev_result_artifact_path") != phase1_result_path.resolve().relative_to(
        repository.resolve()
    ).as_posix():
        raise PrelabelGateError("score receipt Phase 1 result path differs from the frozen artifact")
    if (
        score_receipt.get("phase2_result_artifact_path")
        != phase2_result_path.resolve().relative_to(repository.resolve()).as_posix()
        or score_receipt.get("phase3_result_artifact_path")
        != phase3_result_path.resolve().relative_to(repository.resolve()).as_posix()
        or score_receipt.get("phase3_incart_transfer_artifact_path")
        != phase3_incart_transfer_path.resolve().relative_to(repository.resolve()).as_posix()
        or score_receipt.get("system_selection_receipt_path")
        != system_selection_path.resolve().relative_to(repository.resolve()).as_posix()
    ):
        raise PrelabelGateError(
            "score receipt Phase 2/3/selection paths differ from frozen artifacts"
        )
    additional_files = {}
    for path, data in (
        (eligibility_path, eligibility_bytes),
        (phase1_result_path, phase1_result_bytes),
        (phase2_result_path, phase2_result_bytes),
        (phase3_result_path, phase3_result_bytes),
        (phase3_incart_transfer_path, phase3_incart_transfer_bytes),
        (system_selection_path, system_selection_bytes),
        (dev_group_differences_path, dev_group_differences_bytes),
        (readiness_path, readiness_bytes),
        (authorization_path, authorization_path.read_bytes()),
        (sanitized_chain_path, sanitized_chain_bytes),
        (mdd_receipt_path, mdd_receipt_bytes),
    ):
        try:
            relative = path.resolve().relative_to(repository.resolve()).as_posix()
        except ValueError as exc:
            raise PrelabelGateError("a score-bound prerequisite is outside the repository") from exc
        additional_files[relative] = data
    for relative, data in (additional_github_files or {}).items():
        if relative in additional_files and additional_files[relative] != data:
            raise PrelabelGateError("duplicate GitHub-bound file has conflicting bytes")
        additional_files[relative] = data
    github = github_verifier(
        repository=repository,
        score_receipt_path=score_receipt_path,
        push_attestation=push_attestation,
        local_bytes=score_receipt_bytes,
        additional_files=additional_files,
    )
    try:
        remotely_verified_files = json.loads(github["verified_files_sha256"])
    except (KeyError, TypeError, json.JSONDecodeError) as exc:
        raise PrelabelGateError("GitHub verifier returned no remote byte-hash inventory") from exc
    if not isinstance(remotely_verified_files, dict) or any(
        remotely_verified_files.get(path) != sha256_bytes(data)
        for path, data in additional_files.items()
    ):
        raise PrelabelGateError(
            "GitHub remote file SHA inventory does not bind every frozen prerequisite"
        )
    commit_time = _parse_utc(github.get("commit_time_utc"), "GitHub commit time")
    remote_read_time = _parse_utc(
        github.get("remote_receipt_read_at_utc"), "GitHub remote receipt read time"
    )
    if remote_read_time < commit_time or remote_read_time > datetime.now(timezone.utc):
        raise PrelabelGateError(
            "remote GitHub receipt read time must follow the commit and be current"
        )
    return {
        "final_arm": final_arm,
        "leave_one_out_arms": list(final.get("leave_one_out_arms", [])),
        "final_commit_sha": str(final.get("commit_sha")),
        "dependency_hashes": dependency_hashes,
        "github": dict(github),
        "first_dev_classification": first["classification"],
        "selected_system": expected_selection["system_id"],
        "selection_route": expected_selection["route"],
        "readiness_status": readiness["status"],
    }


def _append_ledger(path: Path, event: Mapping[str, Any], *, create: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if path.parent.stat().st_mode & 0o077:
        raise PrelabelGateError("private one-time ledger directory is not owner-only")
    flags = os.O_RDWR | os.O_APPEND
    if create:
        flags |= os.O_CREAT
    descriptor = os.open(path, flags, 0o600)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        if stat.S_IMODE(os.fstat(descriptor).st_mode) & 0o077:
            raise PrelabelGateError("private one-time ledger is not owner-only")
        payload = (json.dumps(dict(event), sort_keys=True, separators=(",", ":")) + "\n").encode()
        os.write(descriptor, payload)
        os.fsync(descriptor)
    finally:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


def _read_ledger_events(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
        events = [json.loads(line) for line in lines]
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PrelabelGateError("one-time ledger is malformed") from exc
    if any(not isinstance(event, dict) for event in events):
        raise PrelabelGateError("one-time ledger contains a malformed event")
    return events


def reserve_one_time_ledger(
    path: Path,
    *,
    run_id: str,
    score_receipt_sha256: str,
    frozen_input_hashes: Mapping[str, str],
    github_commit_sha: str,
    github_commit_time_utc: str,
    remote_receipt_read_at_utc: str,
) -> str:
    """Reserve once, allowing retries only after recorded pre-label failures."""
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if path.parent.stat().st_mode & 0o077:
        raise PrelabelGateError("private one-time ledger directory is not owner-only")
    flags = os.O_RDWR | os.O_APPEND | os.O_CREAT
    descriptor = os.open(path, flags, 0o600)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        if stat.S_IMODE(os.fstat(descriptor).st_mode) & 0o077:
            raise PrelabelGateError("private one-time ledger is not owner-only")
        os.lseek(descriptor, 0, os.SEEK_SET)
        existing_bytes = b""
        while block := os.read(descriptor, 1 << 16):
            existing_bytes += block
        try:
            events = [
                json.loads(line)
                for line in existing_bytes.decode("utf-8").splitlines()
            ]
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise PrelabelGateError("one-time ledger is malformed") from exc
        if any(not isinstance(event, dict) for event in events):
            raise PrelabelGateError("one-time ledger contains a malformed event")
        commit_time = _parse_utc(github_commit_time_utc, "GitHub score-receipt commit time")
        remote_read_time = _parse_utc(
            remote_receipt_read_at_utc, "GitHub remote receipt read time"
        )
        reservation_time = datetime.now(timezone.utc)
        if (
            not GIT_SHA_RE.fullmatch(str(github_commit_sha))
            or commit_time > reservation_time
            or remote_read_time < commit_time
            or remote_read_time > reservation_time
        ):
            raise PrelabelGateError(
                "remote GitHub receipt read must follow the commit and predate ledger reservation"
            )
        if any(
            event.get("event") in {"LABEL_ACCESS_STARTED", "UNSEAL_COMPLETED"}
            for event in events
        ):
            raise PrelabelGateError("label access already started; unseal is not repeatable")
        if events:
            prelabel_only = all(
                event.get("event") == "PRELABEL_GATE_FAILED"
                and event.get("label_access_started") is False
                for event in events
            )
            if prelabel_only:
                event_name = "RETRY_AFTER_PRELABEL_GATE_FAILURE"
            else:
                failed = [
                    event
                    for event in events
                    if event.get("event") == "UNSEAL_ATTEMPT_FAILED"
                ]
                if (
                    not failed
                    or failed[-1].get("label_access_started") is not False
                    or failed[-1].get("score_receipt_sha256") != score_receipt_sha256
                    or failed[-1].get("frozen_input_hashes") != dict(frozen_input_hashes)
                ):
                    raise PrelabelGateError(
                        "ledger does not permit a retry after a pre-label failure"
                    )
                event_name = "RETRY_AFTER_PRELABEL_FAILURE"
        else:
            event_name = "UNSEAL_ATTEMPT_RESERVED"
        reservation = {
            "event": event_name,
            "run_id": run_id,
            "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "label_access_started": False,
            "score_receipt_sha256": score_receipt_sha256,
            "frozen_input_hashes": dict(sorted(frozen_input_hashes.items())),
            "github_commit_sha": github_commit_sha,
            "github_commit_time_utc": github_commit_time_utc,
            "remote_receipt_read_at_utc": remote_receipt_read_at_utc,
            "ledger_reserved_at_utc": reservation_time.isoformat(timespec="seconds"),
        }
        os.lseek(descriptor, 0, os.SEEK_END)
        payload = (json.dumps(reservation, sort_keys=True, separators=(",", ":")) + "\n").encode()
        os.write(descriptor, payload)
        os.fsync(descriptor)
    finally:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)
    return event_name


def _load_custody_annotations(
    *,
    custody_root: Path,
    roster_groups: Mapping[str, str],
    on_annotation_access: Callable[[], None],
) -> list[converter.LabelRecordInput]:
    """Read .atr only after orchestrator gates and one-time ledger reservation."""
    metadata = custody_root / "metadata"
    records_root = custody_root / "records"
    key_path = custody_root / "private" / "e1a_hmac.key"
    key = key_path.read_bytes()
    if len(key) < 32:
        raise RuntimeError("custodian HMAC key is invalid")
    inventory = [
        row.strip()
        for row in (metadata / "RECORDS").read_text(encoding="ascii").splitlines()
        if row.strip()
    ]
    if len(inventory) != len(set(inventory)) or any(
        not re.fullmatch(r"e[0-9]{4}", record_id) for record_id in inventory
    ):
        raise RuntimeError("private EDB record inventory is malformed")
    token_to_record: dict[str, str] = {}
    import hmac

    for record_id in inventory:
        digest = hmac.new(
            key,
            b"edb-record\x00" + record_id.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        token_to_record["EDB-HMAC-SHA256:" + digest] = record_id
    if len(token_to_record) != len(inventory):
        raise RuntimeError("private EDB inventory has a duplicate HMAC token")
    if set(token_to_record) & set(roster_groups) != set(roster_groups):
        raise RuntimeError("private custody inventory does not bind the frozen model roster")
    vendor = custody_root / "private" / "vendor"
    if str(vendor) not in sys.path:
        sys.path.insert(0, str(vendor))
    import wfdb
    from edb_annotation_core import Annotation

    rows: list[converter.LabelRecordInput] = []
    for token, group in roster_groups.items():
        record_id = token_to_record[token]
        on_annotation_access()
        annotation = wfdb.rdann(str(records_root / record_id), "atr")
        annotations = [
            Annotation(
                sample=int(sample),
                symbol=str(symbol),
                chan=int(channel),
                aux_note=None if aux is None else str(aux),
            )
            for sample, symbol, channel, aux in zip(
                annotation.sample,
                annotation.symbol,
                annotation.chan,
                annotation.aux_note,
                strict=True,
            )
        ]
        rows.append(
            converter.LabelRecordInput(
                record_token=token,
                subject_group_token=group,
                annotations=annotations,
                record_length=1_800_000,
            )
        )
    if len(rows) != EXPECTED_RECORDS:
        raise RuntimeError("private custody loader did not provide the complete metadata roster")
    return rows


def _write_json_new(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(dict(value), stream, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.chmod(path, 0o600)


def _validate_generated_label_provenance(
    receipt: Mapping[str, Any],
    *,
    dependency_roles: Mapping[str, str],
    record_tokens: Iterable[str],
) -> None:
    expected = {
        "parser": "edb_annotation_core.parse_record",
        "codebook_sha256": dependency_roles["codebook"],
        "annotation_core_sha256": dependency_roles["annotation_core"],
        "converter_sha256": dependency_roles["converter"],
    }
    if receipt.get("parser_provenance") != expected:
        raise PrelabelGateError("converter receipt provenance differs from frozen parser dependencies")
    dispositions = receipt.get("record_dispositions")
    if not isinstance(dispositions, list):
        raise PrelabelGateError("converter receipt lacks per-record dispositions")
    if {row.get("record_token") for row in dispositions if isinstance(row, dict)} != set(record_tokens):
        raise PrelabelGateError("converter disposition receipt does not cover the frozen roster")
    for row in dispositions:
        if not isinstance(row, dict) or row.get("parser_provenance") != expected:
            raise PrelabelGateError("record disposition does not bind frozen parser provenance")


def _validate_p2_final_freeze(
    *,
    final_freeze: Mapping[str, Any],
    repository: Path,
    expected_phase1_combination: str,
    phase1_result_sha256: str,
    phase2_result_sha256: str,
    system_selection_sha256: str,
) -> Mapping[str, Any]:
    """Require the complete full-pool P2 inference bundle before any EDB score."""
    contract = final_freeze.get("p2_edb_contract")
    if (
        not isinstance(contract, Mapping)
        or contract.get("schema_version") != "S7_EDB_P2_FINAL_SYSTEM_FREEZE_V1"
        or contract.get("status") != "FROZEN"
        or contract.get("system_id") != "PHASE1_PLUS_P2_READOUT"
        or contract.get("phase1_combination") != expected_phase1_combination
        or contract.get("phase1_result_sha256") != phase1_result_sha256
        or contract.get("phase2_result_sha256") != phase2_result_sha256
        or contract.get("system_selection_sha256") != system_selection_sha256
        or contract.get("sequence_context_scope") != "FULL_SEQUENCE"
        or contract.get("edb_segment_count") != SEGMENT_COUNT
        or contract.get("edb_segment_length_samples") != SEGMENT_LENGTH
        or contract.get("seed_ids") != ["20261208", "20261209", "20261210"]
        or contract.get("seed_ensemble") != "mean_probability_of_three_frozen_seeds"
    ):
        raise PrelabelGateError("P2 final-system freeze contract is incomplete or mismatched")
    artifacts = contract.get("artifacts")
    required_artifacts = {
        "full_pool_training_data",
        "b0_expert",
        "phase1_expert",
        "seed_20261208_weights",
        "seed_20261209_weights",
        "seed_20261210_weights",
        "three_seed_ensemble_bundle",
        "full_sequence_context",
        "edb_inference_contract",
        "scorer_contract",
    }
    if not isinstance(artifacts, Mapping) or set(artifacts) != required_artifacts:
        raise PrelabelGateError("P2 final-system freeze lacks required artifact roles")
    seen_paths: set[str] = set()
    for role, descriptor in artifacts.items():
        if (
            not isinstance(descriptor, Mapping)
            or set(descriptor) != {"path", "sha256"}
            or not isinstance(descriptor.get("path"), str)
            or Path(descriptor["path"]).is_absolute()
            or ".." in Path(descriptor["path"]).parts
            or not SHA256_RE.fullmatch(str(descriptor.get("sha256", "")))
            or descriptor["path"] in seen_paths
        ):
            raise PrelabelGateError(f"P2 final-system artifact descriptor is invalid: {role}")
        seen_paths.add(descriptor["path"])
        artifact_path = (repository / descriptor["path"]).resolve()
        if (
            not artifact_path.is_relative_to(repository.resolve())
            or not artifact_path.is_file()
            or sha256_file(artifact_path) != descriptor["sha256"]
        ):
            raise PrelabelGateError(f"P2 final-system artifact hash differs: {role}")
    dependency_hashes = {
        row["path"]: row["sha256"]
        for row in final_freeze.get("dependencies", [])
        if isinstance(row, Mapping)
        and isinstance(row.get("path"), str)
        and isinstance(row.get("sha256"), str)
    }
    for role, descriptor in artifacts.items():
        if role == "scorer_contract":
            if descriptor["path"] in dependency_hashes:
                raise PrelabelGateError(
                    "P2 scorer contract must be frozen by descriptor, not self-listed "
                    "in its own dependency inventory"
                )
        elif dependency_hashes.get(descriptor["path"]) != descriptor["sha256"]:
            raise PrelabelGateError(
                f"P2 final-system dependency inventory omits artifact role: {role}"
            )

    expected_seed_hashes = {
        seed_id: artifacts[f"seed_{seed_id}_weights"]["sha256"]
        for seed_id in ("20261208", "20261209", "20261210")
    }
    inference = _read_json(repository / artifacts["edb_inference_contract"]["path"])
    inference_contract = {
        "schema_version": "S7_EDB_P2_EDB_INFERENCE_CONTRACT_V1",
        "status": "FROZEN",
        "system_id": "PHASE1_PLUS_P2_READOUT",
        "phase1_combination": expected_phase1_combination,
        "phase1_result_sha256": phase1_result_sha256,
        "phase2_result_sha256": phase2_result_sha256,
        "system_selection_sha256": system_selection_sha256,
        "sequence_context_scope": "FULL_SEQUENCE",
        "edb_segment_count": SEGMENT_COUNT,
        "edb_segment_length_samples": SEGMENT_LENGTH,
        "seed_ids": ["20261208", "20261209", "20261210"],
        "seed_ensemble": "mean_probability_of_three_frozen_seeds",
        "seed_weight_sha256_by_id": expected_seed_hashes,
        "ensemble_bundle_sha256": artifacts["three_seed_ensemble_bundle"]["sha256"],
        "full_sequence_context_sha256": artifacts["full_sequence_context"]["sha256"],
    }
    if inference != inference_contract:
        raise PrelabelGateError(
            "P2 EDB inference contract differs from its complete frozen bundle"
        )
    scorer_contract = _read_json(repository / artifacts["scorer_contract"]["path"])
    expected_scorer_fields = {
        "schema_version": "S7_EDB_FROZEN_SCORER_CONTRACT_V1",
        "status": "FROZEN",
        "record_count": EXPECTED_RECORDS,
        "segments_per_record": SEGMENT_COUNT,
        "segment_length_samples": SEGMENT_LENGTH,
        "system_id": "PHASE1_PLUS_P2_READOUT",
        "frozen_system_commit_sha": final_freeze.get(
            "final_combination", {}
        ).get("commit_sha"),
        "system_selection_sha256": system_selection_sha256,
        "phase1_combination": expected_phase1_combination,
        "phase1_result_sha256": phase1_result_sha256,
        "phase2_result_sha256": phase2_result_sha256,
        "sequence_context_scope": "FULL_SEQUENCE",
        "seed_ids": ["20261208", "20261209", "20261210"],
        "seed_ensemble": "mean_probability_of_three_frozen_seeds",
        "model_bundle_path": artifacts["three_seed_ensemble_bundle"]["path"],
        "model_bundle_sha256": artifacts["three_seed_ensemble_bundle"]["sha256"],
        "full_sequence_context_sha256": artifacts["full_sequence_context"]["sha256"],
        "edb_inference_contract_sha256": artifacts["edb_inference_contract"]["sha256"],
    }
    if any(scorer_contract.get(key) != value for key, value in expected_scorer_fields.items()):
        raise PrelabelGateError(
            "P2 scorer contract does not bind the full-sequence three-seed ensemble"
        )
    scorer_module_path = scorer_contract.get("scorer_module_path")
    scorer_bindings = scorer_contract.get("score_receipt_bindings")
    scorer_arms = scorer_contract.get("allowed_arms")
    if (
        scorer_contract.get("score_entrypoint_sha256")
        != sha256_file(HERE / "s7_edb_score_entrypoint.py")
        or not isinstance(scorer_module_path, str)
        or dependency_hashes.get(scorer_module_path)
        != scorer_contract.get("scorer_module_sha256")
        or not isinstance(scorer_bindings, Mapping)
        or scorer_bindings.get("dependency_hashes")
        != dependency_hashes
        or not isinstance(scorer_arms, list)
        or scorer_arms[:2] != ["B0", "P2_FINAL"]
        or scorer_contract.get("primary_contrast")
        != {"reference_arm": "B0", "contrast_arm": "P2_FINAL"}
    ):
        raise PrelabelGateError(
            "P2 scorer contract entrypoint/module/arm hashes are not frozen"
        )
    return contract


def _validate_p3_final_freeze(
    *,
    final_freeze: Mapping[str, Any],
    repository: Path,
    expected_phase1_combination: str,
    selected_p3_arm: str,
    phase1_result_sha256: str,
    phase2_result_sha256: str,
    phase3_result_sha256: str,
    phase3_incart_transfer_sha256: str,
    system_selection_sha256: str,
) -> Mapping[str, Any]:
    """Require the A7 full-pool, three-seed P3 EDB inference bundle."""
    if selected_p3_arm not in {"P3-RANK", "P3-PATH"}:
        raise PrelabelGateError("P3 selection has an unknown registered arm")
    contract = final_freeze.get("p3_edb_contract")
    if (
        not isinstance(contract, Mapping)
        or contract.get("schema_version") != "S7_EDB_P3_FINAL_SYSTEM_FREEZE_V1"
        or contract.get("status") != "FROZEN"
        or contract.get("system_id") != "PHASE1_PLUS_P3_READOUT"
        or contract.get("selected_p3_arm") != selected_p3_arm
        or contract.get("phase1_combination") != expected_phase1_combination
        or contract.get("phase1_result_sha256") != phase1_result_sha256
        or contract.get("phase2_result_sha256") != phase2_result_sha256
        or contract.get("phase3_result_sha256") != phase3_result_sha256
        or contract.get("phase3_incart_transfer_sha256")
        != phase3_incart_transfer_sha256
        or contract.get("system_selection_sha256") != system_selection_sha256
        or contract.get("sequence_context_scope") != "FULL_SEQUENCE"
        or contract.get("edb_segment_count") != SEGMENT_COUNT
        or contract.get("edb_segment_length_samples") != SEGMENT_LENGTH
        or contract.get("seed_ids") != ["20261208", "20261209", "20261210"]
        or contract.get("seed_ensemble") != "mean_probability_of_three_frozen_seeds"
    ):
        raise PrelabelGateError(
            "P3 final-system freeze contract is incomplete or mismatched"
        )
    if final_freeze.get("p2_edb_contract") is not None:
        raise PrelabelGateError("P3 final freeze must not also declare the P2 route")
    frozen_final = final_freeze.get("final_combination")
    if not isinstance(frozen_final, Mapping):
        raise PrelabelGateError("P3 final freeze has no frozen model commit")
    artifacts = contract.get("artifacts")
    required_artifacts = {
        "full_pool_training_data",
        "b0_expert",
        "phase1_expert",
        "seed_20261208_weights",
        "seed_20261209_weights",
        "seed_20261210_weights",
        "three_seed_ensemble_bundle",
        "full_sequence_context",
        "edb_inference_contract",
        "scorer_contract",
    }
    if not isinstance(artifacts, Mapping) or set(artifacts) != required_artifacts:
        raise PrelabelGateError("P3 final-system freeze lacks required artifact roles")
    seen_paths: set[str] = set()
    for role, descriptor in artifacts.items():
        if (
            not isinstance(descriptor, Mapping)
            or set(descriptor) != {"path", "sha256"}
            or not isinstance(descriptor.get("path"), str)
            or Path(descriptor["path"]).is_absolute()
            or "\\" in descriptor["path"]
            or ".." in Path(descriptor["path"]).parts
            or not SHA256_RE.fullmatch(str(descriptor.get("sha256", "")))
            or descriptor["path"] in seen_paths
        ):
            raise PrelabelGateError(
                f"P3 final-system artifact descriptor is invalid: {role}"
            )
        seen_paths.add(descriptor["path"])
        artifact_path = (repository / descriptor["path"]).resolve()
        if (
            not artifact_path.is_relative_to(repository.resolve())
            or not artifact_path.is_file()
            or sha256_file(artifact_path) != descriptor["sha256"]
        ):
            raise PrelabelGateError(f"P3 final-system artifact hash differs: {role}")

    dependency_inventory = final_freeze.get("dependencies")
    if not isinstance(dependency_inventory, list):
        raise PrelabelGateError("P3 final freeze has no dependency inventory")
    dependency_hashes = {
        row["path"]: row["sha256"]
        for row in dependency_inventory
        if isinstance(row, Mapping)
        and isinstance(row.get("path"), str)
        and isinstance(row.get("sha256"), str)
    }
    for role, descriptor in artifacts.items():
        if role == "scorer_contract":
            if descriptor["path"] in dependency_hashes:
                raise PrelabelGateError(
                    "P3 scorer contract must be frozen by descriptor, not self-listed"
                )
        elif dependency_hashes.get(descriptor["path"]) != descriptor["sha256"]:
            raise PrelabelGateError(
                f"P3 final-system dependency inventory omits artifact role: {role}"
            )

    seed_ids = ["20261208", "20261209", "20261210"]
    seed_hashes = {
        seed_id: artifacts[f"seed_{seed_id}_weights"]["sha256"]
        for seed_id in seed_ids
    }
    inference = _read_json(repository / artifacts["edb_inference_contract"]["path"])
    expected_inference = {
        "schema_version": "S7_EDB_P3_EDB_INFERENCE_CONTRACT_V1",
        "status": "FROZEN",
        "system_id": "PHASE1_PLUS_P3_READOUT",
        "selected_p3_arm": selected_p3_arm,
        "phase1_combination": expected_phase1_combination,
        "phase1_result_sha256": phase1_result_sha256,
        "phase2_result_sha256": phase2_result_sha256,
        "phase3_result_sha256": phase3_result_sha256,
        "phase3_incart_transfer_sha256": phase3_incart_transfer_sha256,
        "system_selection_sha256": system_selection_sha256,
        "sequence_context_scope": "FULL_SEQUENCE",
        "edb_segment_count": SEGMENT_COUNT,
        "edb_segment_length_samples": SEGMENT_LENGTH,
        "seed_ids": seed_ids,
        "seed_ensemble": "mean_probability_of_three_frozen_seeds",
        "seed_weight_sha256_by_id": seed_hashes,
        "ensemble_bundle_sha256": artifacts["three_seed_ensemble_bundle"]["sha256"],
        "full_sequence_context_sha256": artifacts["full_sequence_context"]["sha256"],
    }
    if inference != expected_inference:
        raise PrelabelGateError(
            "P3 EDB inference contract differs from its three-seed/context bundle"
        )

    scorer_contract = _read_json(repository / artifacts["scorer_contract"]["path"])
    selected_arm = f"{selected_p3_arm}_FINAL"
    expected_scorer_fields = {
        "schema_version": "S7_EDB_FROZEN_SCORER_CONTRACT_V1",
        "status": "FROZEN",
        "record_count": EXPECTED_RECORDS,
        "segments_per_record": SEGMENT_COUNT,
        "segment_length_samples": SEGMENT_LENGTH,
        "system_id": "PHASE1_PLUS_P3_READOUT",
        "frozen_system_commit_sha": frozen_final.get("commit_sha"),
        "selected_p3_arm": selected_p3_arm,
        "system_selection_sha256": system_selection_sha256,
        "phase1_combination": expected_phase1_combination,
        "phase1_result_sha256": phase1_result_sha256,
        "phase2_result_sha256": phase2_result_sha256,
        "phase3_result_sha256": phase3_result_sha256,
        "phase3_incart_transfer_sha256": phase3_incart_transfer_sha256,
        "sequence_context_scope": "FULL_SEQUENCE",
        "seed_ids": seed_ids,
        "seed_ensemble": "mean_probability_of_three_frozen_seeds",
        "model_bundle_sha256": artifacts["three_seed_ensemble_bundle"]["sha256"],
        "full_sequence_context_sha256": artifacts["full_sequence_context"]["sha256"],
        "edb_inference_contract_sha256": artifacts["edb_inference_contract"]["sha256"],
        "allowed_arms": ["B0", selected_arm],
        "primary_contrast": {
            "reference_arm": "B0",
            "contrast_arm": selected_arm,
        },
    }
    if any(
        scorer_contract.get(key) != value
        for key, value in expected_scorer_fields.items()
    ):
        raise PrelabelGateError(
            "P3 scorer contract does not bind the selected full-sequence ensemble"
        )
    scorer_module_path = scorer_contract.get("scorer_module_path")
    scorer_bindings = scorer_contract.get("score_receipt_bindings")
    scorer_contract_dir = Path(artifacts["scorer_contract"]["path"]).parent
    try:
        expected_bundle_path = Path(
            artifacts["three_seed_ensemble_bundle"]["path"]
        ).relative_to(scorer_contract_dir).as_posix()
        expected_module_dependency_path = (
            scorer_contract_dir / scorer_module_path
        ).as_posix()
    except (TypeError, ValueError) as exc:
        raise PrelabelGateError(
            "P3 scorer module/bundle must be relative to the scorer-contract directory"
        ) from exc
    if (
        scorer_contract.get("model_bundle_path") != expected_bundle_path
        or scorer_contract.get("score_entrypoint_sha256")
        != sha256_file(HERE / "s7_edb_score_entrypoint.py")
        or not isinstance(scorer_module_path, str)
        or dependency_hashes.get(expected_module_dependency_path)
        != scorer_contract.get("scorer_module_sha256")
        or not isinstance(scorer_bindings, Mapping)
        or scorer_bindings.get("dependency_hashes") != dependency_hashes
    ):
        raise PrelabelGateError(
            "P3 scorer contract entrypoint/module/dependency hashes are not frozen"
        )
    return contract


def _validate_evaluator_amendment_bundle(
    *,
    amendment_id: str,
    amendment_receipt_path: Path,
    diff_path: Path,
    evaluator_path: Path,
    repository: Path,
    final_freeze: Mapping[str, Any],
    amendment_push_attestation: Mapping[str, Any],
    new_evaluator_sha256: str,
) -> tuple[dict[str, bytes], datetime]:
    """Verify the reviewed diff is exactly ``git diff`` from the frozen evaluator."""
    repository = repository.resolve()
    paths = {
        "amendment_receipt": amendment_receipt_path.resolve(),
        "diff": diff_path.resolve(),
        "evaluator": evaluator_path.resolve(),
    }
    relative_paths: dict[str, str] = {}
    for name, path in paths.items():
        try:
            relative_paths[name] = path.relative_to(repository).as_posix()
        except ValueError as exc:
            raise PrelabelGateError(
                f"evaluator amendment {name} must be inside the repository"
            ) from exc
    roles = final_freeze.get("dependency_roles")
    inventory = final_freeze.get("dependencies")
    frozen_evaluator_sha = (
        roles.get("custody_evaluator") if isinstance(roles, Mapping) else None
    )
    frozen_rows = [
        row
        for row in inventory
        if isinstance(row, Mapping) and row.get("sha256") == frozen_evaluator_sha
    ] if isinstance(inventory, list) else []
    if len(frozen_rows) != 1:
        raise PrelabelGateError("amendment cannot identify the frozen evaluator source")
    frozen_relative = str(frozen_rows[0].get("path", ""))
    frozen_path = (repository / frozen_relative).resolve()
    if (
        not frozen_path.is_relative_to(repository)
        or not frozen_path.is_file()
        or sha256_file(frozen_path) != frozen_evaluator_sha
        or not evaluator_path.is_file()
        or sha256_file(evaluator_path) != new_evaluator_sha256
    ):
        raise PrelabelGateError(
            "frozen evaluator source or amended evaluator bytes differ from their hashes"
        )
    try:
        diff = subprocess.run(
            [
                "git",
                "-C",
                str(repository),
                "diff",
                "--no-index",
                "--binary",
                "--no-ext-diff",
                "--",
                frozen_relative,
                relative_paths["evaluator"],
            ],
            check=False,
            capture_output=True,
        )
    except OSError as exc:
        raise PrelabelGateError("cannot independently recreate evaluator git diff") from exc
    if diff.returncode != 1 or diff.stdout != diff_path.read_bytes():
        raise PrelabelGateError(
            "evaluator amendment diff is not the exact git diff from the frozen source"
        )
    receipt = _read_json(amendment_receipt_path)
    required_fields = {
        "schema_version",
        "amendment_id",
        "status",
        "reviewer_model",
        "review_decision",
        "reviewed_at_utc",
        "base_evaluator_path",
        "base_evaluator_sha256",
        "evaluator_path",
        "new_evaluator_sha256",
        "diff_path",
        "diff_sha256",
        "github_commit_sha",
    }
    if (
        set(receipt) != required_fields
        or receipt.get("schema_version") != "S7_EDB_EVALUATOR_AMENDMENT_REVIEW_V1"
        or receipt.get("amendment_id") != amendment_id
        or receipt.get("status") != "REVIEWED_READ_ONLY"
        or receipt.get("reviewer_model") not in {"Sonnet", "Claude Sonnet"}
        or receipt.get("review_decision") != "APPROVED"
        or receipt.get("base_evaluator_path") != frozen_relative
        or receipt.get("base_evaluator_sha256") != frozen_evaluator_sha
        or receipt.get("evaluator_path") != relative_paths["evaluator"]
        or receipt.get("new_evaluator_sha256") != new_evaluator_sha256
        or receipt.get("diff_path") != relative_paths["diff"]
        or receipt.get("diff_sha256") != sha256_file(diff_path)
        or receipt.get("github_commit_sha")
        != amendment_push_attestation.get("github_commit_sha")
        or not GIT_SHA_RE.fullmatch(str(receipt.get("github_commit_sha", "")))
    ):
        raise PrelabelGateError(
            "Sonnet evaluator-amendment review does not bind the pushed diff and evaluator"
        )
    reviewed_at = _parse_utc(receipt.get("reviewed_at_utc"), "evaluator review time")
    additional = {
        relative_paths["diff"]: diff_path.read_bytes(),
        relative_paths["evaluator"]: evaluator_path.read_bytes(),
    }
    return additional, reviewed_at


def _validate_audit_tripwire(
    label_receipt: Mapping[str, Any],
    *,
    audit_summary: Mapping[str, Any],
) -> dict[str, Any]:
    """Require the parsed label contract to reproduce the frozen audit counts."""
    dispositions = label_receipt.get("record_dispositions")
    if not isinstance(dispositions, list):
        raise PostlabelIntegrityError("label receipt has no record dispositions")
    excluded_rows = [
        row
        for row in dispositions
        if isinstance(row, dict) and row.get("disposition") == "CONTRACT_EXCLUDED"
    ]
    if len(excluded_rows) != EXPECTED_AUDIT_EXCLUDED_RECORDS:
        raise PostlabelIntegrityError("label/audit exclusion-count tripwire failed")
    if label_receipt.get("contract_excluded_records") != EXPECTED_AUDIT_EXCLUDED_RECORDS:
        raise PostlabelIntegrityError("label/audit exclusion summary tripwire failed")
    if (
        label_receipt.get("effective_subject_groups_with_signal0_intervals")
        != EXPECTED_AUDIT_EFFECTIVE_GROUPS
        or audit_summary.get("effective_subject_groups")
        != EXPECTED_AUDIT_EFFECTIVE_GROUPS
    ):
        raise PostlabelIntegrityError("label/audit effective-group tripwire failed")

    ambiguous_categories = set(
        audit_summary.get("ambiguous_exclusion_category_record_counts", {})
    )
    unpaired_categories = set(
        audit_summary.get("unpaired_exclusion_category_record_counts", {})
    )
    observed_ambiguous: dict[str, int] = {key: 0 for key in ambiguous_categories}
    observed_unpaired: dict[str, int] = {key: 0 for key in unpaired_categories}
    ambiguous_records = 0
    unpaired_records = 0
    for row in excluded_rows:
        categories = row.get("reason_categories")
        if not isinstance(categories, list) or any(not isinstance(value, str) for value in categories):
            raise PostlabelIntegrityError("label exclusion category list is malformed")
        row_ambiguous = set(categories) & ambiguous_categories
        row_unpaired = set(categories) & unpaired_categories
        primary = row.get("reason_category")
        ambiguous_records += primary in ambiguous_categories
        unpaired_records += primary in unpaired_categories
        for category in row_ambiguous:
            observed_ambiguous[category] += 1
        for category in row_unpaired:
            observed_unpaired[category] += 1
    if (
        observed_ambiguous
        != audit_summary.get("ambiguous_exclusion_category_record_counts")
        or observed_unpaired
        != audit_summary.get("unpaired_exclusion_category_record_counts")
        or ambiguous_records != audit_summary.get("ambiguous_excluded_records")
        or unpaired_records != audit_summary.get("unpaired_excluded_records")
    ):
        raise PostlabelIntegrityError("label/audit exclusion-category tripwire failed")
    return {
        "contract_excluded_records": len(excluded_rows),
        "effective_subject_groups_with_signal0_intervals": EXPECTED_AUDIT_EFFECTIVE_GROUPS,
        "ambiguous_exclusion_category_record_counts": observed_ambiguous,
        "unpaired_exclusion_category_record_counts": observed_unpaired,
    }


def _verify_label_files(
    receipt: Mapping[str, Any],
    *,
    label_root: Path,
    segment_count: int,
    segment_length: int,
) -> dict[str, str]:
    dispositions = receipt.get("record_dispositions")
    label_files = receipt.get("label_files")
    if not isinstance(dispositions, list) or not isinstance(label_files, list):
        raise PostlabelIntegrityError("label receipt lacks disposition or file manifests")
    included = {
        row["record_token"]
        for row in dispositions
        if isinstance(row, dict) and row.get("disposition") == "INCLUDE"
    }
    expected_keys = {
        (token, segment)
        for token in included
        for segment in range(segment_count)
    }
    files: dict[str, str] = {}
    observed_keys = set()
    for row in label_files:
        if not isinstance(row, dict):
            raise PostlabelIntegrityError("label file manifest contains a malformed row")
        token = row.get("record_token")
        segment = row.get("segment_index")
        relative = row.get("path")
        digest = row.get("sha256")
        if (
            token not in included
            or not isinstance(segment, int)
            or isinstance(segment, bool)
            or not isinstance(relative, str)
            or not SHA256_RE.fullmatch(str(digest))
            or row.get("sample_count") != segment_length
        ):
            raise PostlabelIntegrityError("label file manifest violates the frozen grid")
        key = (token, segment)
        if key in observed_keys or key not in expected_keys or relative in files:
            raise PostlabelIntegrityError("label file manifest has duplicate or unexpected entries")
        observed_keys.add(key)
        path = evaluator._safe_relative(label_root, relative)
        if not path.is_file() or sha256_file(path) != digest:
            raise PostlabelIntegrityError("generated label file hash differs from its receipt")
        files[relative] = digest
    if observed_keys != expected_keys or set(files) != _actual_file_inventory(label_root):
        raise PostlabelIntegrityError("label directory differs from the receipt file inventory")
    return files


def _input_fingerprint(paths: Sequence[Path], roots: Sequence[Path]) -> dict[str, Any]:
    files = {
        str(path.resolve()): sha256_file(path)
        for path in paths
    }
    trees = {}
    for root in roots:
        inventory = []
        for path in sorted(root.rglob("*")):
            if path.is_file():
                inventory.append(
                    {
                        "path": path.relative_to(root).as_posix(),
                        "sha256": sha256_file(path),
                        "bytes": path.stat().st_size,
                    }
                )
        trees[str(root.resolve())] = sha256_bytes(
            json.dumps(inventory, sort_keys=True, separators=(",", ":")).encode()
        )
    return {"files": files, "trees": trees}


def _run_unseal_core_impl(
    *,
    eligibility_path: Path,
    final_freeze_path: Path,
    authorization_path: Path,
    readiness_path: Path,
    sanitized_chain_path: Path,
    phase1_result_path: Path,
    phase2_result_path: Path,
    phase3_result_path: Path,
    phase3_incart_transfer_path: Path,
    system_selection_path: Path,
    dev_group_differences_path: Path,
    mdd_receipt_path: Path,
    score_push_attestation_path: Path,
    score_receipt_path: Path,
    signal_receipt_path: Path,
    roster_path: Path,
    roster_receipt_path: Path,
    score_root: Path,
    signal_root: Path,
    label_root: Path,
    label_receipt_output_path: Path,
    ledger_path: Path,
    output_path: Path,
    group_table_path: Path | None = None,
    harness_dir: Path,
    custody_root: Path | None = None,
    repository: Path | None = None,
    annotation_loader: Callable[[Mapping[str, str]], Iterable[converter.LabelRecordInput]] | None = None,
    github_verifier: Callable[..., Mapping[str, str]] = verify_github_pushed_receipt,
    evaluate_one: Callable[..., list[dict[str, Any]]] | None = None,
    expected_records: int = EXPECTED_RECORDS,
    expected_groups: int = EXPECTED_GROUPS,
    segment_count: int = SEGMENT_COUNT,
    segment_length: int = SEGMENT_LENGTH,
) -> dict[str, Any]:
    """Run all pre-label gates, then reserve and perform one custody evaluation."""
    repository = (repository or _git_root(HERE)).resolve()
    custody_root = (
        custody_root
        or (Path.home() / "core2612" / "S5_DATA" / "edb_custody")
    ).resolve()
    expected_ledger = custody_root / "private" / "s7_edb_unseal_ledger.jsonl"
    expected_label_root = custody_root / "stage7_s7_unsealed" / "labels"
    expected_label_receipt = (
        custody_root / "stage7_s7_unsealed" / "s7_edb_label_receipt_v2.json"
    )
    if (
        ledger_path.resolve() != expected_ledger.resolve()
        or label_root.resolve() != expected_label_root.resolve()
        or label_receipt_output_path.resolve() != expected_label_receipt.resolve()
    ):
        raise PrelabelGateError(
            "ledger and label artifacts must use the canonical private custody paths"
        )
    _validate_io_roots_outside_custody(
        custody_root=custody_root,
        signal_root=signal_root,
        score_root=score_root,
    )
    fixed_receipt_paths = {
        "eligibility": eligibility_path,
        "final_freeze": final_freeze_path,
        "authorization": authorization_path,
        "readiness": readiness_path,
        "sanitized_chain": sanitized_chain_path,
        "phase1_result": phase1_result_path,
        "phase2_result": phase2_result_path,
        "phase3_result": phase3_result_path,
        "phase3_incart_transfer": phase3_incart_transfer_path,
        "system_selection": system_selection_path,
        "dev_group_differences": dev_group_differences_path,
        "mdd_receipt": mdd_receipt_path,
        "score_push_attestation": score_push_attestation_path,
        "score_receipt": score_receipt_path,
        "signal_receipt": signal_receipt_path,
        "roster": roster_path,
        "roster_receipt": roster_receipt_path,
    }
    frozen_receipt_bytes = {
        name: path.read_bytes() for name, path in fixed_receipt_paths.items()
    }
    roster_groups = _read_roster(
        roster_path,
        require_production=(
            expected_records == EXPECTED_RECORDS and expected_groups == EXPECTED_GROUPS
        ),
    )
    if len(roster_groups) != expected_records or len(set(roster_groups.values())) != expected_groups:
        raise PrelabelGateError("roster counts differ from orchestrator contract")
    roster_receipt = _read_json(roster_receipt_path)
    if (
        roster_receipt.get("schema_version") != "S7_EDB_ROSTER_RECEIPT_V1"
        or roster_receipt.get("model_roster_sha256") != sha256_file(roster_path)
        or roster_receipt.get("metadata_qualified_records") != len(roster_groups)
        or roster_receipt.get("metadata_qualified_subject_groups")
        != len(set(roster_groups.values()))
    ):
        raise PrelabelGateError("model roster receipt does not bind the current roster")
    score_receipt_bytes = score_receipt_path.read_bytes()
    score_receipt = _read_json(score_receipt_path)
    score_receipt["_local_sha256"] = sha256_bytes(score_receipt_bytes)
    signal_receipt_bytes = signal_receipt_path.read_bytes()
    signal_receipt = _read_json(signal_receipt_path)
    signal_receipt["_local_sha256"] = sha256_bytes(signal_receipt_bytes)
    eligibility = _read_json(eligibility_path)
    final_freeze = _read_json(final_freeze_path)
    authorization = _read_json(authorization_path)
    readiness = _read_json(readiness_path)
    sanitized_chain = _read_json(sanitized_chain_path)
    phase1_result_bytes = frozen_receipt_bytes["phase1_result"]
    phase1_result = _read_json(phase1_result_path)
    phase2_result_bytes = frozen_receipt_bytes["phase2_result"]
    phase2_result = _read_json(phase2_result_path)
    phase3_result_bytes = frozen_receipt_bytes["phase3_result"]
    phase3_result = _read_json(phase3_result_path)
    phase3_incart_transfer_bytes = frozen_receipt_bytes["phase3_incart_transfer"]
    phase3_incart_transfer = _read_json(phase3_incart_transfer_path)
    system_selection_bytes = frozen_receipt_bytes["system_selection"]
    system_selection = _read_json(system_selection_path)
    dev_group_differences_bytes = frozen_receipt_bytes["dev_group_differences"]
    dev_group_differences = _read_json(dev_group_differences_path)
    mdd_receipt_bytes = frozen_receipt_bytes["mdd_receipt"]
    mdd_receipt = _read_json(mdd_receipt_path)
    push_attestation = _read_json(score_push_attestation_path)
    github_additional_files = {}
    for name in (
        "eligibility",
        "phase1_result",
        "phase2_result",
        "phase3_result",
        "phase3_incart_transfer",
        "system_selection",
        "dev_group_differences",
        "readiness",
        "authorization",
        "sanitized_chain",
        "mdd_receipt",
    ):
        input_path = fixed_receipt_paths[name]
        try:
            relative = input_path.resolve().relative_to(repository.resolve()).as_posix()
        except ValueError as exc:
            raise PrelabelGateError(
                f"score-bound prerequisite is outside repository: {name}"
            ) from exc
        github_additional_files[relative] = frozen_receipt_bytes[name]

    prereq = _validate_prelabel_contract(
        eligibility=eligibility,
        final_freeze=final_freeze,
        authorization=authorization,
        readiness=readiness,
        sanitized_chain=sanitized_chain,
        phase1_result=phase1_result,
        phase1_result_path=phase1_result_path,
        phase1_result_bytes=phase1_result_bytes,
        phase1_result_sha256=sha256_bytes(phase1_result_bytes),
        phase2_result=phase2_result,
        phase2_result_path=phase2_result_path,
        phase2_result_bytes=phase2_result_bytes,
        phase2_result_sha256=sha256_bytes(phase2_result_bytes),
        phase3_result=phase3_result,
        phase3_result_path=phase3_result_path,
        phase3_result_bytes=phase3_result_bytes,
        phase3_result_sha256=sha256_bytes(phase3_result_bytes),
        phase3_incart_transfer=phase3_incart_transfer,
        phase3_incart_transfer_path=phase3_incart_transfer_path,
        phase3_incart_transfer_bytes=phase3_incart_transfer_bytes,
        phase3_incart_transfer_sha256=sha256_bytes(phase3_incart_transfer_bytes),
        system_selection=system_selection,
        system_selection_path=system_selection_path,
        system_selection_bytes=system_selection_bytes,
        system_selection_sha256=sha256_bytes(system_selection_bytes),
        dev_group_differences=dev_group_differences,
        dev_group_differences_path=dev_group_differences_path,
        dev_group_differences_bytes=dev_group_differences_bytes,
        dev_group_differences_sha256=sha256_bytes(dev_group_differences_bytes),
        mdd_receipt=mdd_receipt,
        mdd_receipt_path=mdd_receipt_path,
        mdd_receipt_bytes=mdd_receipt_bytes,
        mdd_receipt_sha256=sha256_bytes(mdd_receipt_bytes),
        eligibility_path=eligibility_path,
        eligibility_bytes=frozen_receipt_bytes["eligibility"],
        readiness_path=readiness_path,
        readiness_bytes=frozen_receipt_bytes["readiness"],
        sanitized_chain_path=sanitized_chain_path,
        sanitized_chain_bytes=frozen_receipt_bytes["sanitized_chain"],
        eligibility_sha256=sha256_bytes(frozen_receipt_bytes["eligibility"]),
        readiness_sha256=sha256_bytes(frozen_receipt_bytes["readiness"]),
        sanitized_chain_sha256=sha256_bytes(frozen_receipt_bytes["sanitized_chain"]),
        custody_root=custody_root,
        evaluator_defect_new_sha256=None,
        push_attestation=push_attestation,
        repository=repository,
        orchestrator_path=Path(__file__).resolve(),
        evaluator_path=Path(evaluator.__file__).resolve(),
        converter_path=Path(converter.__file__).resolve(),
        authorization_path=authorization_path,
        score_receipt=score_receipt,
        score_receipt_path=score_receipt_path,
        score_receipt_bytes=score_receipt_bytes,
        signal_receipt=signal_receipt,
        signal_receipt_sha256=sha256_bytes(signal_receipt_bytes),
        harness_dir=harness_dir,
        final_freeze_sha256=sha256_file(final_freeze_path),
        model_roster_sha256=sha256_file(roster_path),
        model_roster_receipt_sha256=sha256_file(roster_receipt_path),
        group_pair_digest_sha256=_group_pair_digest(roster_groups),
        github_verifier=github_verifier,
    )
    preflight = validate_score_preflight(
        score_receipt=score_receipt,
        signal_receipt=signal_receipt,
        roster_groups=roster_groups,
        score_root=score_root,
        signal_root=signal_root,
        final_arm=prereq["final_arm"],
        leave_one_out_arms=prereq["leave_one_out_arms"],
        expected_records=expected_records,
        segment_count=segment_count,
        segment_length=segment_length,
    )

    output_targets = [
        ledger_path.resolve(),
        output_path.resolve(),
        label_receipt_output_path.resolve(),
        label_root.resolve(),
    ]
    if group_table_path is not None:
        output_targets.append(group_table_path.resolve())
    if len(output_targets) != len(set(output_targets)):
        raise PrelabelGateError("evaluation outputs must use distinct paths")
    if any(
        path.exists()
        for path in output_targets
        if path != ledger_path.resolve()
    ):
        raise PrelabelGateError("one-time label/evaluation output path already exists")
    input_files = {path.resolve() for path in fixed_receipt_paths.values()}
    if any(path in input_files for path in output_targets):
        raise PrelabelGateError("an output path collides with a frozen input receipt")
    for target in output_targets:
        for root in (score_root.resolve(), signal_root.resolve()):
            if target == root or target.is_relative_to(root) or root.is_relative_to(target):
                raise PrelabelGateError("evaluation output path overlaps frozen score/signal input")
    run_id = sha256_bytes(
        (
            score_receipt["_local_sha256"]
            + str(datetime.now(timezone.utc).timestamp())
        ).encode()
    )[:24]
    frozen_input_hashes = {
        name: sha256_bytes(data) for name, data in frozen_receipt_bytes.items()
    }
    reserve_one_time_ledger(
        ledger_path,
        run_id=run_id,
        score_receipt_sha256=score_receipt["_local_sha256"],
        frozen_input_hashes=frozen_input_hashes,
        github_commit_sha=prereq["github"]["commit_sha"],
        github_commit_time_utc=prereq["github"]["commit_time_utc"],
        remote_receipt_read_at_utc=prereq["github"][
            "remote_receipt_read_at_utc"
        ],
    )
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    label_access_started = False

    def mark_label_access_started() -> None:
        nonlocal label_access_started
        if not label_access_started:
            _append_ledger(
                ledger_path,
                {
                    "event": "LABEL_ACCESS_STARTED",
                    "run_id": run_id,
                    "started_at_utc": datetime.now(timezone.utc).isoformat(
                        timespec="seconds"
                    ),
                    "score_receipt_sha256": score_receipt["_local_sha256"],
                },
                create=False,
            )
            label_access_started = True

    try:
        # This is the first operation permitted to access annotation input.
        record_inputs = list(
            (annotation_loader or (
                lambda groups, *, on_annotation_access: _load_custody_annotations(
                    custody_root=custody_root,
                    roster_groups=groups,
                    on_annotation_access=on_annotation_access,
                )
            ))(roster_groups, on_annotation_access=mark_label_access_started)
        )
        label_receipt = converter.build_label_bundle(
            record_inputs,
            label_root=label_root,
            segment_length=segment_length,
            enforce_global_gate=True,
        )
        _validate_generated_label_provenance(
            label_receipt,
            dependency_roles=final_freeze["dependency_roles"],
            record_tokens=roster_groups,
        )
        audit_tripwire = _validate_audit_tripwire(
            label_receipt,
            audit_summary=_read_json(HERE / "s7_edb_audit_summary_v1.json"),
        )
        label_file_hashes = _verify_label_files(
            label_receipt,
            label_root=label_root,
            segment_count=segment_count,
            segment_length=segment_length,
        )
        label_receipt["score_receipt_sha256"] = sha256_bytes(score_receipt_bytes)
        label_receipt["signal_receipt_sha256"] = sha256_bytes(signal_receipt_bytes)
        label_receipt["metadata_roster_sha256"] = sha256_file(roster_path)
        _write_json_new(label_receipt_output_path, label_receipt)
        label_receipt_sha256 = sha256_file(label_receipt_output_path)
        persisted_label_receipt = _read_json(label_receipt_output_path)
        if persisted_label_receipt != label_receipt:
            raise PostlabelIntegrityError("written label receipt differs from converter output")

        # Recheck all frozen inputs after converter access and before metrics.
        for name, path in fixed_receipt_paths.items():
            if path.read_bytes() != frozen_receipt_bytes[name]:
                raise PostlabelIntegrityError(f"{name} changed after label access")
        postflight = validate_score_preflight(
            score_receipt=score_receipt,
            signal_receipt=signal_receipt,
            roster_groups=roster_groups,
            score_root=score_root,
            signal_root=signal_root,
            final_arm=prereq["final_arm"],
            leave_one_out_arms=prereq["leave_one_out_arms"],
            expected_records=expected_records,
            segment_count=segment_count,
            segment_length=segment_length,
        )
        if postflight != preflight:
            raise PostlabelIntegrityError("score preflight changed across the unseal boundary")
        post_github = github_verifier(
            repository=repository,
            score_receipt_path=score_receipt_path,
            push_attestation=push_attestation,
            local_bytes=score_receipt_bytes,
            additional_files=github_additional_files,
        )
        if not _same_remote_github_binding(prereq["github"], post_github):
            raise PostlabelIntegrityError("GitHub-pushed score receipt binding changed")

        result = evaluator._evaluate_score_receipt(
            score_receipt=score_receipt,
            signal_receipt=signal_receipt,
            label_receipt=label_receipt,
            roster_groups=roster_groups,
            score_root=score_root,
            signal_root=signal_root,
            label_root=label_root,
            harness_dir=harness_dir,
            evaluate_one=evaluate_one,
            expected_segment_count=segment_count,
        )
        for name, path in fixed_receipt_paths.items():
            if path.read_bytes() != frozen_receipt_bytes[name]:
                raise PostlabelIntegrityError(f"{name} changed during evaluation")
        if sha256_file(label_receipt_output_path) != label_receipt_sha256:
            raise PostlabelIntegrityError("label receipt changed during evaluation")
        if (
            _verify_label_files(
                persisted_label_receipt,
                label_root=label_root,
                segment_count=segment_count,
                segment_length=segment_length,
            )
            != label_file_hashes
        ):
            raise PostlabelIntegrityError("label files changed during evaluation")
        _verify_dependency_hashes(
            final_freeze.get("dependencies"),
            repository=repository,
        )
        postlabel_converter_path = Path(converter.__file__).resolve()
        postlabel_role_hashes = {
            "converter": sha256_file(postlabel_converter_path),
            "codebook": sha256_file(postlabel_converter_path.with_name("edb_s7_codebook_v1.json")),
            "annotation_core": sha256_file(postlabel_converter_path.with_name("edb_annotation_core.py")),
            "custody_evaluator": sha256_file(Path(evaluator.__file__).resolve()),
            "signal_exporter": sha256_file(HERE / "s7_edb_signal_exporter.py"),
            "s4_metrics": sha256_file(harness_dir / "s4_metrics.py"),
        }
        if any(
            final_freeze["dependency_roles"][role] != digest
            for role, digest in postlabel_role_hashes.items()
        ):
            raise PostlabelIntegrityError("executed code dependency changed during evaluation")
        final_postflight = validate_score_preflight(
            score_receipt=score_receipt,
            signal_receipt=signal_receipt,
            roster_groups=roster_groups,
            score_root=score_root,
            signal_root=signal_root,
            final_arm=prereq["final_arm"],
            leave_one_out_arms=prereq["leave_one_out_arms"],
            expected_records=expected_records,
            segment_count=segment_count,
            segment_length=segment_length,
        )
        if final_postflight != preflight:
            raise PostlabelIntegrityError("frozen score/signal inputs changed during evaluation")
        result["orchestrator_status"] = "UNSEALED_ONCE"
        result["score_preflight"] = preflight
        result["audit_tripwire"] = audit_tripwire
        result["github_score_receipt"] = prereq["github"]
        result["unseal_started_at_utc"] = started
        result["unseal_completed_at_utc"] = datetime.now(timezone.utc).isoformat(
            timespec="seconds"
        )
        if group_table_path is not None:
            write_group_output_table(result, group_table_path)
        _write_json_new(output_path, result)
        _append_ledger(
            ledger_path,
            {
                "event": "UNSEAL_COMPLETED",
                "run_id": run_id,
                "completed_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "label_receipt_sha256": sha256_file(label_receipt_output_path),
                "summary_sha256": sha256_file(output_path),
                "summary_path": str(output_path.resolve()),
                "evaluation_status": result["evaluation_status"],
                "score_receipt_sha256": score_receipt["_local_sha256"],
                "frozen_input_hashes": frozen_input_hashes,
                "label_access_started": label_access_started,
            },
            create=False,
        )
        return result
    except BaseException as exc:
        _append_ledger(
            ledger_path,
            {
                "event": "UNSEAL_ATTEMPT_FAILED",
                "run_id": run_id,
                "failed_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "exception_type": type(exc).__name__,
                "label_access_started": label_access_started,
                "score_receipt_sha256": score_receipt["_local_sha256"],
                "frozen_input_hashes": frozen_input_hashes,
                "label_receipt_sha256": (
                    sha256_file(label_receipt_output_path)
                    if label_receipt_output_path.is_file()
                    else None
                ),
                "partial_summary_sha256": (
                    sha256_file(output_path) if output_path.is_file() else None
                ),
            },
            create=False,
        )
        raise


def _run_unseal_impl(**kwargs: Any) -> dict[str, Any]:
    """Record failures before ledger reservation without touching annotation data."""
    try:
        return _run_unseal_core_impl(**kwargs)
    except BaseException as exc:
        ledger_path = kwargs.get("ledger_path")
        if isinstance(ledger_path, Path):
            try:
                events = _read_ledger_events(ledger_path)
                has_reservation = any(
                    event.get("event")
                    in {
                        "UNSEAL_ATTEMPT_RESERVED",
                        "RETRY_AFTER_PRELABEL_FAILURE",
                        "RETRY_AFTER_PRELABEL_GATE_FAILURE",
                    }
                    for event in events
                )
                has_label_access = any(
                    event.get("event") == "LABEL_ACCESS_STARTED" for event in events
                )
                if not has_reservation and not has_label_access:
                    paths = {
                        "eligibility": kwargs.get("eligibility_path"),
                        "final_freeze": kwargs.get("final_freeze_path"),
                        "authorization": kwargs.get("authorization_path"),
                        "readiness": kwargs.get("readiness_path"),
                        "sanitized_chain": kwargs.get("sanitized_chain_path"),
                        "phase1_result": kwargs.get("phase1_result_path"),
                        "phase2_result": kwargs.get("phase2_result_path"),
                        "phase3_result": kwargs.get("phase3_result_path"),
                        "phase3_incart_transfer": kwargs.get(
                            "phase3_incart_transfer_path"
                        ),
                        "dev_group_differences": kwargs.get(
                            "dev_group_differences_path"
                        ),
                        "mdd_receipt": kwargs.get("mdd_receipt_path"),
                        "score_receipt": kwargs.get("score_receipt_path"),
                        "signal_receipt": kwargs.get("signal_receipt_path"),
                        "roster": kwargs.get("roster_path"),
                        "roster_receipt": kwargs.get("roster_receipt_path"),
                    }
                    available_hashes = {
                        name: sha256_file(path)
                        for name, path in paths.items()
                        if isinstance(path, Path) and path.is_file()
                    }
                    _append_ledger(
                        ledger_path,
                        {
                            "event": "PRELABEL_GATE_FAILED",
                            "run_id": sha256_bytes(
                                json.dumps(
                                    {
                                        "hashes": available_hashes,
                                        "time": datetime.now(timezone.utc).isoformat(),
                                    },
                                    sort_keys=True,
                                ).encode("utf-8")
                            )[:24],
                            "failed_at_utc": datetime.now(timezone.utc).isoformat(
                                timespec="seconds"
                            ),
                            "failure_stage": "PRELABEL_GATES",
                            "exception_type": type(exc).__name__,
                            "orchestrator_sha256": sha256_file(Path(__file__).resolve()),
                            "available_input_hashes": available_hashes,
                            "label_access_started": False,
                        },
                        create=True,
                    )
            except BaseException:
                # Keep the original gate error. A permission or filesystem
                # failure while recording it must not turn into a bypass.
                pass
        raise


def _run_unseal_for_tests(**kwargs: Any) -> dict[str, Any]:
    """Injection-capable harness for synthetic tests only; not used by the CLI."""
    return _run_unseal_impl(**kwargs)


def run_unseal(
    *,
    eligibility_path: Path,
    final_freeze_path: Path,
    authorization_path: Path,
    readiness_path: Path,
    sanitized_chain_path: Path,
    phase1_result_path: Path,
    phase2_result_path: Path,
    phase3_result_path: Path,
    phase3_incart_transfer_path: Path,
    system_selection_path: Path,
    dev_group_differences_path: Path,
    mdd_receipt_path: Path,
    score_push_attestation_path: Path,
    score_receipt_path: Path,
    signal_receipt_path: Path,
    roster_path: Path,
    roster_receipt_path: Path,
    score_root: Path,
    signal_root: Path,
    label_root: Path,
    label_receipt_output_path: Path,
    ledger_path: Path,
    output_path: Path,
    group_table_path: Path,
) -> dict[str, Any]:
    """Fixed production route; callers cannot replace loaders, metrics, or gates."""
    return _run_unseal_impl(
        eligibility_path=eligibility_path,
        final_freeze_path=final_freeze_path,
        authorization_path=authorization_path,
        readiness_path=readiness_path,
        sanitized_chain_path=sanitized_chain_path,
        phase1_result_path=phase1_result_path,
        phase2_result_path=phase2_result_path,
        phase3_result_path=phase3_result_path,
        phase3_incart_transfer_path=phase3_incart_transfer_path,
        system_selection_path=system_selection_path,
        dev_group_differences_path=dev_group_differences_path,
        mdd_receipt_path=mdd_receipt_path,
        score_push_attestation_path=score_push_attestation_path,
        score_receipt_path=score_receipt_path,
        signal_receipt_path=signal_receipt_path,
        roster_path=roster_path,
        roster_receipt_path=roster_receipt_path,
        score_root=score_root,
        signal_root=signal_root,
        label_root=label_root,
        label_receipt_output_path=label_receipt_output_path,
        ledger_path=ledger_path,
        output_path=output_path,
        group_table_path=group_table_path,
        harness_dir=HERE.parents[2] / "stage4" / "harness",
        custody_root=Path.home() / "core2612" / "S5_DATA" / "edb_custody",
        repository=_git_root(HERE),
        annotation_loader=None,
        github_verifier=verify_github_pushed_receipt,
        evaluate_one=None,
        expected_records=EXPECTED_RECORDS,
        expected_groups=EXPECTED_GROUPS,
        segment_count=SEGMENT_COUNT,
        segment_length=SEGMENT_LENGTH,
    )


def _recompute_from_persisted_labels_core_impl(
    *,
    eligibility_path: Path,
    final_freeze_path: Path,
    authorization_path: Path,
    readiness_path: Path,
    sanitized_chain_path: Path,
    phase1_result_path: Path,
    phase2_result_path: Path,
    phase3_result_path: Path,
    phase3_incart_transfer_path: Path,
    system_selection_path: Path,
    dev_group_differences_path: Path,
    mdd_receipt_path: Path,
    score_push_attestation_path: Path,
    score_receipt_path: Path,
    signal_receipt_path: Path,
    roster_path: Path,
    roster_receipt_path: Path,
    score_root: Path,
    signal_root: Path,
    output_path: Path,
    reason: str,
    reason_detail: str,
    amendment_id: str | None = None,
    amendment_diff_path: Path | None = None,
    evaluator_amendment_receipt_path: Path | None = None,
    evaluator_amendment_push_attestation_path: Path | None = None,
    evaluator_path_override: Path | None = None,
    group_table_path: Path | None = None,
    repository: Path,
    harness_dir: Path,
    custody_root: Path,
    github_verifier: Callable[..., Mapping[str, str]] = verify_github_pushed_receipt,
    amendment_github_verifier: Callable[..., Mapping[str, str]] = (
        verify_github_amendment_push
    ),
    evaluate_one: Callable[..., list[dict[str, Any]]] | None = None,
    expected_records: int = EXPECTED_RECORDS,
    expected_groups: int = EXPECTED_GROUPS,
    segment_count: int = SEGMENT_COUNT,
    segment_length: int = SEGMENT_LENGTH,
) -> dict[str, Any]:
    """Re-evaluate the same frozen scores from persisted labels; never opens ATR."""
    repository = repository.resolve()
    custody_root = custody_root.resolve()
    ledger_path = custody_root / "private" / "s7_edb_unseal_ledger.jsonl"
    label_root = custody_root / "stage7_s7_unsealed" / "labels"
    label_receipt_path = (
        custody_root / "stage7_s7_unsealed" / "s7_edb_label_receipt_v2.json"
    )
    output_directory = custody_root / "stage7_s7_unsealed" / "recomputations"
    if (
        output_path.resolve().parent != output_directory.resolve()
        or output_path.exists()
        or (
            group_table_path is not None
            and (
                group_table_path.resolve().parent != output_directory.resolve()
                or group_table_path.exists()
                or group_table_path.resolve() == output_path.resolve()
            )
        )
    ):
        raise PrelabelGateError("recomputation outputs must be new canonical private files")
    output_directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(output_directory, 0o700)

    if reason not in {"TRANSIENT_FAILURE", "EVALUATOR_DEFECT"}:
        raise PrelabelGateError("recomputation reason must be TRANSIENT_FAILURE or EVALUATOR_DEFECT")
    if not isinstance(reason_detail, str) or not reason_detail.strip() or len(reason_detail) > 1000:
        raise PrelabelGateError("recomputation requires a concise non-empty reason detail")
    if reason == "TRANSIENT_FAILURE" and (
        amendment_id is not None
        or amendment_diff_path is not None
        or evaluator_amendment_receipt_path is not None
        or evaluator_amendment_push_attestation_path is not None
        or evaluator_path_override is not None
    ):
        raise PrelabelGateError("transient recomputation cannot include an evaluator amendment")
    if reason == "EVALUATOR_DEFECT" and (
        not isinstance(amendment_id, str)
        or not amendment_id.strip()
        or len(amendment_id) > 128
        or amendment_diff_path is None
        or evaluator_amendment_receipt_path is None
        or evaluator_amendment_push_attestation_path is None
    ):
        raise PrelabelGateError(
            "evaluator-defect recomputation requires a named amendment, git diff, "
            "Sonnet review, and independent push attestation"
        )

    events = _read_ledger_events(ledger_path)
    prior_recompute_count = sum(
        event.get("event") == "RECOMPUTE_STARTED" for event in events
    )
    if prior_recompute_count >= 2:
        _append_ledger(
            ledger_path,
            {
                "event": "RECOMPUTE_BLOCKED",
                "reason": reason,
                "reason_detail": reason_detail.strip(),
                "blocked_at_utc": datetime.now(timezone.utc).isoformat(
                    timespec="seconds"
                ),
                "recompute_attempt_count": prior_recompute_count,
                "status": "TRANSFER_BLOCKED_COMPUTE",
            },
            create=False,
        )
        raise PrelabelGateError(
            "TRANSFER_BLOCKED_COMPUTE: the maximum of two recomputations was reached"
        )
    access_events = [
        event for event in events if event.get("event") == "LABEL_ACCESS_STARTED"
    ]
    if not access_events:
        raise PrelabelGateError("ledger has no authorized label-access event to recompute")
    access = access_events[-1]
    run_id = access.get("run_id")
    if not isinstance(run_id, str):
        raise PrelabelGateError("ledger label-access event has no run identifier")
    completed = [
        event
        for event in events
        if event.get("event") == "UNSEAL_COMPLETED" and event.get("run_id") == run_id
    ]
    failed = [
        event
        for event in events
        if event.get("event") == "UNSEAL_ATTEMPT_FAILED"
        and event.get("run_id") == run_id
        and event.get("label_access_started") is True
    ]
    terminal = completed[-1] if completed else (failed[-1] if failed else None)
    if terminal is None or not terminal.get("label_receipt_sha256"):
        raise PrelabelGateError(
            "persisted complete labels are required before controlled recomputation"
        )
    reservation = next(
        (
            event
            for event in events
            if event.get("run_id") == run_id
            and event.get("event")
            in {"UNSEAL_ATTEMPT_RESERVED", "RETRY_AFTER_PRELABEL_FAILURE"}
        ),
        None,
    )
    frozen_hashes = terminal.get("frozen_input_hashes")
    if (
        reservation is None
        or not isinstance(frozen_hashes, dict)
        or reservation.get("frozen_input_hashes") != frozen_hashes
    ):
        raise PrelabelGateError("ledger frozen-input binding is incomplete")
    fixed_paths = {
        "eligibility": eligibility_path,
        "final_freeze": final_freeze_path,
        "authorization": authorization_path,
        "readiness": readiness_path,
        "sanitized_chain": sanitized_chain_path,
        "phase1_result": phase1_result_path,
        "phase2_result": phase2_result_path,
        "phase3_result": phase3_result_path,
        "phase3_incart_transfer": phase3_incart_transfer_path,
        "system_selection": system_selection_path,
        "dev_group_differences": dev_group_differences_path,
        "mdd_receipt": mdd_receipt_path,
        "score_push_attestation": score_push_attestation_path,
        "score_receipt": score_receipt_path,
        "signal_receipt": signal_receipt_path,
        "roster": roster_path,
        "roster_receipt": roster_receipt_path,
    }
    current_hashes = {
        name: sha256_file(path) for name, path in fixed_paths.items()
    }
    if current_hashes != frozen_hashes:
        raise PrelabelGateError("recomputation inputs differ from the ledger-frozen bundle")
    if sha256_file(label_receipt_path) != terminal["label_receipt_sha256"]:
        raise PrelabelGateError("persisted label receipt differs from the ledger")

    score_receipt_bytes = score_receipt_path.read_bytes()
    score_receipt = _read_json(score_receipt_path)
    score_receipt["_local_sha256"] = sha256_bytes(score_receipt_bytes)
    signal_receipt_bytes = signal_receipt_path.read_bytes()
    signal_receipt = _read_json(signal_receipt_path)
    signal_receipt["_local_sha256"] = sha256_bytes(signal_receipt_bytes)
    roster_groups = _read_roster(
        roster_path,
        require_production=(
            expected_records == EXPECTED_RECORDS and expected_groups == EXPECTED_GROUPS
        ),
    )
    if (
        len(roster_groups) != expected_records
        or len(set(roster_groups.values())) != expected_groups
    ):
        raise PrelabelGateError("recomputation roster differs from the production contract")
    roster_receipt = _read_json(roster_receipt_path)
    if (
        roster_receipt.get("schema_version") != "S7_EDB_ROSTER_RECEIPT_V1"
        or roster_receipt.get("model_roster_sha256") != current_hashes["roster"]
        or roster_receipt.get("metadata_qualified_records") != expected_records
        or roster_receipt.get("metadata_qualified_subject_groups") != expected_groups
    ):
        raise PrelabelGateError("recomputation roster receipt is invalid")
    eligibility = _read_json(eligibility_path)
    final_freeze = _read_json(final_freeze_path)
    authorization = _read_json(authorization_path)
    readiness = _read_json(readiness_path)
    sanitized_chain = _read_json(sanitized_chain_path)
    phase1_bytes = phase1_result_path.read_bytes()
    phase1_result = _read_json(phase1_result_path)
    phase2_bytes = phase2_result_path.read_bytes()
    phase2_result = _read_json(phase2_result_path)
    phase3_bytes = phase3_result_path.read_bytes()
    phase3_result = _read_json(phase3_result_path)
    phase3_incart_bytes = phase3_incart_transfer_path.read_bytes()
    phase3_incart_transfer = _read_json(phase3_incart_transfer_path)
    system_selection_bytes = system_selection_path.read_bytes()
    system_selection = _read_json(system_selection_path)
    dev_group_differences_bytes = dev_group_differences_path.read_bytes()
    dev_group_differences = _read_json(dev_group_differences_path)
    mdd_bytes = mdd_receipt_path.read_bytes()
    mdd_receipt = _read_json(mdd_receipt_path)
    push_attestation = _read_json(score_push_attestation_path)
    freeze_roles = final_freeze.get("dependency_roles")
    frozen_evaluator_sha256 = (
        freeze_roles.get("custody_evaluator")
        if isinstance(freeze_roles, dict)
        else None
    )
    evaluator_path = (
        evaluator_path_override.resolve()
        if evaluator_path_override is not None
        else Path(evaluator.__file__).resolve()
    )
    current_evaluator_sha256 = sha256_file(evaluator_path)
    if (
        not isinstance(frozen_evaluator_sha256, str)
        or not SHA256_RE.fullmatch(frozen_evaluator_sha256)
    ):
        raise PrelabelGateError("final freeze lacks the evaluator SHA required for recomputation")
    evaluator_defect_new_sha256 = None
    amendment_diff_sha256 = None
    amendment_receipt_sha256 = None
    amendment_push = None
    amendment_reviewed_at = None
    amendment_github_files: dict[str, bytes] = {}
    amendment_remote = None
    if reason == "TRANSIENT_FAILURE":
        transient_failure_types = {
            "OSError",
            "TimeoutError",
            "ConnectionError",
            "URLError",
        }
        if (
            completed
            or terminal.get("exception_type") not in transient_failure_types
            or current_evaluator_sha256 != frozen_evaluator_sha256
        ):
            raise PrelabelGateError(
                "TRANSIENT_FAILURE requires a recorded transient post-label failure "
                "and the frozen evaluator SHA"
            )
    else:
        amendment_diff_path = amendment_diff_path.resolve()
        if (
            current_evaluator_sha256 == frozen_evaluator_sha256
            or not amendment_diff_path.is_file()
            or not amendment_diff_path.is_relative_to(repository)
        ):
            raise PrelabelGateError(
                "EVALUATOR_DEFECT requires a changed evaluator and an in-repository git diff"
            )
        amendment_diff_sha256 = sha256_file(amendment_diff_path)
        evaluator_defect_new_sha256 = current_evaluator_sha256
        amendment_receipt_path = evaluator_amendment_receipt_path.resolve()
        amendment_push = _read_json(evaluator_amendment_push_attestation_path)
        amendment_github_files, amendment_reviewed_at = (
            _validate_evaluator_amendment_bundle(
                amendment_id=amendment_id,
                amendment_receipt_path=amendment_receipt_path,
                diff_path=amendment_diff_path,
                evaluator_path=evaluator_path,
                repository=repository,
                final_freeze=final_freeze,
                amendment_push_attestation=amendment_push,
                new_evaluator_sha256=current_evaluator_sha256,
            )
        )
        amendment_receipt_sha256 = sha256_file(amendment_receipt_path)
        amendment_remote = amendment_github_verifier(
            repository=repository,
            push_attestation=amendment_push,
            local_files=amendment_github_files,
        )
        try:
            remotely_verified_amendment_files = json.loads(
                amendment_remote["verified_files_sha256"]
            )
        except (KeyError, TypeError, json.JSONDecodeError) as exc:
            raise PrelabelGateError(
                "GitHub amendment verifier returned no remote file hashes"
            ) from exc
        expected_amendment_files = {
            path: sha256_bytes(data)
            for path, data in amendment_github_files.items()
        }
        if (
            amendment_remote.get("commit_sha")
            != amendment_push.get("github_commit_sha")
            or remotely_verified_amendment_files != expected_amendment_files
        ):
            raise PrelabelGateError(
                "GitHub amendment commit or remote file hashes differ from reviewed bytes"
            )
        amendment_commit_time = _parse_utc(
            amendment_remote.get("commit_time_utc"),
            "GitHub evaluator amendment commit time",
        )
        amendment_attested_at = _parse_utc(
            amendment_remote.get("attested_at_utc"),
            "evaluator amendment attestation time",
        )
        amendment_remote_read_at = _parse_utc(
            amendment_remote.get("remote_receipt_read_at_utc"),
            "GitHub evaluator amendment remote-read time",
        )
        if (
            amendment_reviewed_at < amendment_commit_time
            or amendment_reviewed_at > amendment_attested_at
            or amendment_attested_at > amendment_remote_read_at
            or amendment_remote_read_at > datetime.now(timezone.utc)
        ):
            raise PrelabelGateError(
                "evaluator amendment review/push/remote-read chronology is invalid"
            )
    prereq = _validate_prelabel_contract(
        eligibility=eligibility,
        final_freeze=final_freeze,
        authorization=authorization,
        readiness=readiness,
        sanitized_chain=sanitized_chain,
        phase1_result=phase1_result,
        phase1_result_path=phase1_result_path,
        phase1_result_bytes=phase1_bytes,
        phase1_result_sha256=sha256_bytes(phase1_bytes),
        phase2_result=phase2_result,
        phase2_result_path=phase2_result_path,
        phase2_result_bytes=phase2_bytes,
        phase2_result_sha256=sha256_bytes(phase2_bytes),
        phase3_result=phase3_result,
        phase3_result_path=phase3_result_path,
        phase3_result_bytes=phase3_bytes,
        phase3_result_sha256=sha256_bytes(phase3_bytes),
        phase3_incart_transfer=phase3_incart_transfer,
        phase3_incart_transfer_path=phase3_incart_transfer_path,
        phase3_incart_transfer_bytes=phase3_incart_bytes,
        phase3_incart_transfer_sha256=sha256_bytes(phase3_incart_bytes),
        system_selection=system_selection,
        system_selection_path=system_selection_path,
        system_selection_bytes=system_selection_bytes,
        system_selection_sha256=sha256_bytes(system_selection_bytes),
        dev_group_differences=dev_group_differences,
        dev_group_differences_path=dev_group_differences_path,
        dev_group_differences_bytes=dev_group_differences_bytes,
        dev_group_differences_sha256=sha256_bytes(dev_group_differences_bytes),
        mdd_receipt=mdd_receipt,
        mdd_receipt_path=mdd_receipt_path,
        mdd_receipt_bytes=mdd_bytes,
        mdd_receipt_sha256=sha256_bytes(mdd_bytes),
        eligibility_path=eligibility_path,
        eligibility_bytes=eligibility_path.read_bytes(),
        readiness_path=readiness_path,
        readiness_bytes=readiness_path.read_bytes(),
        sanitized_chain_path=sanitized_chain_path,
        sanitized_chain_bytes=sanitized_chain_path.read_bytes(),
        eligibility_sha256=current_hashes["eligibility"],
        readiness_sha256=current_hashes["readiness"],
        sanitized_chain_sha256=current_hashes["sanitized_chain"],
        custody_root=custody_root,
        evaluator_defect_new_sha256=(
            sha256_file(evaluator_path)
            if reason == "EVALUATOR_DEFECT"
            else None
        ),
        push_attestation=push_attestation,
        repository=repository,
        orchestrator_path=Path(__file__).resolve(),
        evaluator_path=evaluator_path,
        converter_path=Path(converter.__file__).resolve(),
        authorization_path=authorization_path,
        score_receipt=score_receipt,
        score_receipt_path=score_receipt_path,
        score_receipt_bytes=score_receipt_bytes,
        signal_receipt=signal_receipt,
        signal_receipt_sha256=sha256_bytes(signal_receipt_bytes),
        harness_dir=harness_dir,
        final_freeze_sha256=sha256_file(final_freeze_path),
        model_roster_sha256=current_hashes["roster"],
        model_roster_receipt_sha256=current_hashes["roster_receipt"],
        group_pair_digest_sha256=_group_pair_digest(roster_groups),
        github_verifier=github_verifier,
    )
    preflight = validate_score_preflight(
        score_receipt=score_receipt,
        signal_receipt=signal_receipt,
        roster_groups=roster_groups,
        score_root=score_root,
        signal_root=signal_root,
        final_arm=prereq["final_arm"],
        leave_one_out_arms=prereq["leave_one_out_arms"],
        expected_records=expected_records,
        segment_count=segment_count,
        segment_length=segment_length,
    )
    label_receipt = _read_json(label_receipt_path)
    if (
        label_receipt.get("status") != "COMPLETE"
        or label_receipt.get("score_receipt_sha256") != current_hashes["score_receipt"]
        or label_receipt.get("signal_receipt_sha256") != current_hashes["signal_receipt"]
        or label_receipt.get("metadata_roster_sha256") != current_hashes["roster"]
    ):
        raise PrelabelGateError("persisted labels are not bound to the frozen score bundle")
    _verify_label_files(
        label_receipt,
        label_root=label_root,
        segment_count=segment_count,
        segment_length=segment_length,
    )
    audit_tripwire = _validate_audit_tripwire(
        label_receipt,
        audit_summary=_read_json(HERE / "s7_edb_audit_summary_v1.json"),
    )
    score_window_assignment = sorted(
        (
            row["record_token"],
            row["segment_index"],
            row["window_length"],
        )
        for row in score_receipt["segments"]
    )
    label_dispositions = label_receipt["record_dispositions"]
    frozen_control_confirmation = {
        "frozen_score_receipt_sha256": current_hashes["score_receipt"],
        "score_window_assignment_sha256": sha256_bytes(
            json.dumps(
                score_window_assignment,
                separators=(",", ":"),
            ).encode("utf-8")
        ),
        "persisted_label_receipt_sha256": sha256_file(label_receipt_path),
        "label_dispositions_sha256": sha256_bytes(
            json.dumps(
                label_dispositions,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ),
        "exclusion_tripwire_sha256": sha256_bytes(
            json.dumps(
                audit_tripwire,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ),
        "frozen_converter_sha256": final_freeze["dependency_roles"]["converter"],
        "score_receipt_unchanged": current_hashes["score_receipt"]
        == frozen_hashes["score_receipt"],
        "label_receipt_unchanged": sha256_file(label_receipt_path)
        == terminal["label_receipt_sha256"],
        "exclusion_contract_unchanged": audit_tripwire[
            "contract_excluded_records"
        ]
        == EXPECTED_AUDIT_EXCLUDED_RECORDS
        and audit_tripwire["effective_subject_groups_with_signal0_intervals"]
        == EXPECTED_AUDIT_EFFECTIVE_GROUPS,
    }
    if not all(
        frozen_control_confirmation[key]
        for key in (
            "score_receipt_unchanged",
            "label_receipt_unchanged",
            "exclusion_contract_unchanged",
        )
    ):
        raise PrelabelGateError(
            "frozen scorer, windows, labels, or exclusion contract changed"
        )
    recompute_metadata = {
        "reason": reason,
        "reason_detail": reason_detail.strip(),
        "amendment_id": amendment_id,
        "amendment_diff_sha256": amendment_diff_sha256,
        "amendment_review_receipt_sha256": amendment_receipt_sha256,
        "amendment_push_attestation_sha256": (
            sha256_file(evaluator_amendment_push_attestation_path)
            if evaluator_amendment_push_attestation_path is not None
            else None
        ),
        "amendment_github": amendment_remote,
        "frozen_evaluator_sha256": frozen_evaluator_sha256,
        "new_evaluator_sha256": current_evaluator_sha256,
        "frozen_control_confirmation": frozen_control_confirmation,
    }
    previous_recomputations = [
        event
        for event in events
        if event.get("event") == "RECOMPUTE_COMPLETED"
        and event.get("run_id") == run_id
    ]
    previous_result_event = (
        previous_recomputations[-1] if previous_recomputations else terminal
    )
    previous_summary_sha256 = previous_result_event.get(
        "recomputed_summary_sha256",
        previous_result_event.get("summary_sha256"),
    )
    previous_summary_path = previous_result_event.get("summary_path")
    previous_evaluation_status = None
    if previous_summary_sha256:
        if not isinstance(previous_summary_path, str):
            raise PrelabelGateError("ledger-completed summary path is missing")
        prior_path = Path(previous_summary_path)
        if not prior_path.is_file() or sha256_file(prior_path) != previous_summary_sha256:
            raise PrelabelGateError("previous summary changed before recomputation")
        previous_evaluation_status = _read_json(prior_path).get("evaluation_status")
    previous_attempt_failure_type = (
        terminal.get("exception_type") if not completed else None
    )

    recompute_index = sum(
        event.get("event") == "RECOMPUTE_STARTED" for event in events
    ) + 1
    _append_ledger(
        ledger_path,
        {
            "event": "RECOMPUTE_STARTED",
            "run_id": run_id,
            "recompute_index": recompute_index,
            **recompute_metadata,
            "started_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "score_receipt_sha256": current_hashes["score_receipt"],
            "label_receipt_sha256": terminal["label_receipt_sha256"],
            "previous_summary_sha256": previous_summary_sha256,
            "frozen_input_hashes": frozen_hashes,
        },
        create=False,
    )
    try:
        evaluation_module = evaluator
        if reason == "EVALUATOR_DEFECT":
            module_name = f"_s7_edb_amended_evaluator_{current_evaluator_sha256[:16]}"
            spec = importlib.util.spec_from_file_location(module_name, evaluator_path)
            if spec is None or spec.loader is None:
                raise PrelabelGateError("reviewed evaluator amendment cannot be loaded")
            evaluation_module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = evaluation_module
            spec.loader.exec_module(evaluation_module)
            if (
                not callable(
                    getattr(evaluation_module, "_evaluate_score_receipt", None)
                )
                or Path(evaluation_module.__file__).resolve() != evaluator_path
                or sha256_file(evaluator_path) != current_evaluator_sha256
            ):
                raise PrelabelGateError(
                    "loaded evaluator differs from the reviewed amendment bytes"
                )
        result = evaluation_module._evaluate_score_receipt(
            score_receipt=score_receipt,
            signal_receipt=signal_receipt,
            label_receipt=label_receipt,
            roster_groups=roster_groups,
            score_root=score_root,
            signal_root=signal_root,
            label_root=label_root,
            harness_dir=harness_dir,
            evaluate_one=evaluate_one,
            expected_segment_count=segment_count,
        )
        result.update(
            {
                "orchestrator_status": "RECOMPUTED_FROM_PERSISTED_LABELS",
                "score_preflight": preflight,
                "audit_tripwire": audit_tripwire,
                "github_score_receipt": prereq["github"],
                "recompute_index": recompute_index,
                **recompute_metadata,
                "recompute_reason": reason,
                "recompute_reason_detail": reason_detail.strip(),
                "source_unseal_run_id": run_id,
                "previous_summary_sha256": previous_summary_sha256,
                "previous_evaluation_status": previous_evaluation_status,
                "previous_attempt_failure_type": previous_attempt_failure_type,
                "recomputed_at_utc": datetime.now(timezone.utc).isoformat(
                    timespec="seconds"
                ),
            }
        )
        if group_table_path is not None:
            write_group_output_table(result, group_table_path)
        _write_json_new(output_path, result)
        _append_ledger(
            ledger_path,
            {
                "event": "RECOMPUTE_COMPLETED",
                "run_id": run_id,
                "recompute_index": recompute_index,
                **recompute_metadata,
                "completed_at_utc": datetime.now(timezone.utc).isoformat(
                    timespec="seconds"
                ),
                "score_receipt_sha256": current_hashes["score_receipt"],
                "label_receipt_sha256": terminal["label_receipt_sha256"],
                "previous_summary_sha256": previous_summary_sha256,
                "recomputed_summary_sha256": sha256_file(output_path),
                "summary_path": str(output_path.resolve()),
            },
            create=False,
        )
        return result
    except BaseException as exc:
        _append_ledger(
            ledger_path,
            {
                "event": "RECOMPUTE_FAILED",
                "run_id": run_id,
                "recompute_index": recompute_index,
                **recompute_metadata,
                "failed_at_utc": datetime.now(timezone.utc).isoformat(
                    timespec="seconds"
                ),
                "exception_type": type(exc).__name__,
                "score_receipt_sha256": current_hashes["score_receipt"],
                "label_receipt_sha256": terminal["label_receipt_sha256"],
            },
            create=False,
        )
        raise


def _recompute_from_persisted_labels_impl(**kwargs: Any) -> dict[str, Any]:
    """Record rejected recomputation requests without changing frozen inputs."""
    custody_root = Path(
        kwargs.get("custody_root")
        or (Path.home() / "core2612" / "S5_DATA" / "edb_custody")
    ).resolve()
    ledger_path = custody_root / "private" / "s7_edb_unseal_ledger.jsonl"
    before_events = _read_ledger_events(ledger_path)
    before_started = sum(
        event.get("event") == "RECOMPUTE_STARTED" for event in before_events
    )
    try:
        return _recompute_from_persisted_labels_core_impl(**kwargs)
    except BaseException as exc:
        try:
            after_events = _read_ledger_events(ledger_path)
            after_started = sum(
                event.get("event") == "RECOMPUTE_STARTED" for event in after_events
            )
            already_blocked = bool(after_events) and after_events[-1].get("event") == (
                "RECOMPUTE_BLOCKED"
            )
            if (
                ledger_path.is_file()
                and after_started == before_started
                and not already_blocked
            ):
                diff_path = kwargs.get("amendment_diff_path")
                diff_sha = (
                    sha256_file(diff_path)
                    if isinstance(diff_path, Path) and diff_path.is_file()
                    else None
                )
                access_events = [
                    event
                    for event in after_events
                    if event.get("event") == "LABEL_ACCESS_STARTED"
                ]
                _append_ledger(
                    ledger_path,
                    {
                        "event": "RECOMPUTE_REJECTED",
                        "run_id": access_events[-1].get("run_id")
                        if access_events
                        else None,
                        "rejected_at_utc": datetime.now(timezone.utc).isoformat(
                            timespec="seconds"
                        ),
                        "reason": kwargs.get("reason"),
                        "reason_detail": str(kwargs.get("reason_detail", ""))[:1000],
                        "amendment_id": kwargs.get("amendment_id"),
                        "amendment_diff_sha256": diff_sha,
                        "new_evaluator_sha256": sha256_file(
                            Path(
                                kwargs.get("evaluator_path_override")
                                or evaluator.__file__
                            ).resolve()
                        ),
                        "exception_type": type(exc).__name__,
                    },
                    create=False,
                )
        except BaseException:
            pass
        raise


def recompute_from_persisted_labels(
    *,
    eligibility_path: Path,
    final_freeze_path: Path,
    authorization_path: Path,
    readiness_path: Path,
    sanitized_chain_path: Path,
    phase1_result_path: Path,
    phase2_result_path: Path,
    phase3_result_path: Path,
    phase3_incart_transfer_path: Path,
    system_selection_path: Path,
    dev_group_differences_path: Path,
    mdd_receipt_path: Path,
    score_push_attestation_path: Path,
    score_receipt_path: Path,
    signal_receipt_path: Path,
    roster_path: Path,
    roster_receipt_path: Path,
    score_root: Path,
    signal_root: Path,
    output_path: Path,
    reason: str,
    reason_detail: str,
    amendment_id: str | None = None,
    amendment_diff_path: Path | None = None,
    evaluator_amendment_receipt_path: Path | None = None,
    evaluator_amendment_push_attestation_path: Path | None = None,
    evaluator_path_override: Path | None = None,
    group_table_path: Path | None = None,
) -> dict[str, Any]:
    """Controlled D-6 recompute path; uses fixed custody root and official metrics."""
    return _recompute_from_persisted_labels_impl(
        eligibility_path=eligibility_path,
        final_freeze_path=final_freeze_path,
        authorization_path=authorization_path,
        readiness_path=readiness_path,
        sanitized_chain_path=sanitized_chain_path,
        phase1_result_path=phase1_result_path,
        phase2_result_path=phase2_result_path,
        phase3_result_path=phase3_result_path,
        phase3_incart_transfer_path=phase3_incart_transfer_path,
        system_selection_path=system_selection_path,
        dev_group_differences_path=dev_group_differences_path,
        mdd_receipt_path=mdd_receipt_path,
        score_push_attestation_path=score_push_attestation_path,
        score_receipt_path=score_receipt_path,
        signal_receipt_path=signal_receipt_path,
        roster_path=roster_path,
        roster_receipt_path=roster_receipt_path,
        score_root=score_root,
        signal_root=signal_root,
        output_path=output_path,
        reason=reason,
        reason_detail=reason_detail,
        amendment_id=amendment_id,
        amendment_diff_path=amendment_diff_path,
        evaluator_amendment_receipt_path=evaluator_amendment_receipt_path,
        evaluator_amendment_push_attestation_path=(
            evaluator_amendment_push_attestation_path
        ),
        evaluator_path_override=evaluator_path_override,
        group_table_path=group_table_path,
        repository=_git_root(HERE),
        harness_dir=HERE.parents[2] / "stage4" / "harness",
        custody_root=Path.home() / "core2612" / "S5_DATA" / "edb_custody",
        github_verifier=verify_github_pushed_receipt,
        evaluate_one=None,
        expected_records=EXPECTED_RECORDS,
        expected_groups=EXPECTED_GROUPS,
        segment_count=SEGMENT_COUNT,
        segment_length=SEGMENT_LENGTH,
    )


def write_group_output_table(summary: Mapping[str, Any], path: Path) -> None:
    """Write the preregistered aggregate group table; never include excluded IDs."""
    rows = summary.get("group_level_primary_differences")
    if not isinstance(rows, list):
        raise ValueError("evaluation summary has no group-level primary rows")
    fields = [
        "subject_group_token",
        "mean_difference",
        "effective_n",
        "included_records",
        "included_records_with_common_scores",
        "definable_segments",
        "common_definable_segment_count",
        "positive_rate",
        "contract_excluded_records",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError("malformed group summary row")
            writer.writerow(
                {
                    "subject_group_token": row["subject_group_token"],
                    "mean_difference": row["mean_difference"],
                    "effective_n": summary.get("effective_subject_groups"),
                    "included_records": row.get("included_records", 0),
                    "included_records_with_common_scores": row.get(
                        "included_records_with_common_scores", 0
                    ),
                    "definable_segments": row.get("definable_segments", 0),
                    "common_definable_segment_count": row.get(
                        "common_definable_segment_count", 0
                    ),
                    "positive_rate": row.get("positive_rate"),
                    "contract_excluded_records": row.get(
                        "contract_excluded_records", 0
                    ),
                }
            )
    os.chmod(path, 0o600)


def calculate_mdd(
    *,
    dev_group_differences: Sequence[float],
    effective_edb_groups: int,
) -> dict[str, Any]:
    """Calculate the preregistered normal-approximation MDD and sigma grid."""
    values = np.asarray(dev_group_differences, dtype=np.float64)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("DEV group differences must be a finite vector of length >= 2")
    if effective_edb_groups <= 0:
        raise ValueError("effective EDB group count must be positive")
    sigma_dev = float(np.std(values, ddof=1))
    multiplier = 1.96 + 0.84
    return {
        "schema_version": "S7_EDB_MDD_V1",
        "formula": "(1.96 + 0.84) * sigma / sqrt(n)",
        "z_multiplier": multiplier,
        "sigma_dev": sigma_dev,
        "sigma_dev_source": "Stage 7 DEV nested-outer-fold group differences (final - B0)",
        "effective_edb_groups": int(effective_edb_groups),
        "mdd_from_sigma_dev": multiplier * sigma_dev / math.sqrt(effective_edb_groups),
        "sensitivity_grid": {
            f"{sigma:.2f}": multiplier * sigma / math.sqrt(effective_edb_groups)
            for sigma in (0.05, 0.10, 0.15, 0.20)
        },
        "limitation": (
            "DEV OOF variance may not transfer to the full-DEV-selected final "
            "combination or the EDB domain; MDD is interpretive only and does "
            "not change the preregistered decision."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eligibility", type=Path, required=True)
    parser.add_argument("--final-freeze", type=Path, required=True)
    parser.add_argument("--authorization", type=Path, required=True)
    parser.add_argument("--readiness", type=Path, required=True)
    parser.add_argument("--sanitized-chain", type=Path, required=True)
    parser.add_argument("--phase1-result", type=Path, required=True)
    parser.add_argument("--phase2-result", type=Path, required=True)
    parser.add_argument("--phase3-result", type=Path, required=True)
    parser.add_argument("--phase3-incart-transfer", type=Path, required=True)
    parser.add_argument("--system-selection", type=Path, required=True)
    parser.add_argument("--dev-group-differences", type=Path, required=True)
    parser.add_argument("--mdd-receipt", type=Path, required=True)
    parser.add_argument("--score-push-attestation", type=Path, required=True)
    parser.add_argument("--score-receipt", type=Path, required=True)
    parser.add_argument("--signal-receipt", type=Path, required=True)
    parser.add_argument("--roster", type=Path, required=True)
    parser.add_argument("--roster-receipt", type=Path, required=True)
    parser.add_argument("--score-root", type=Path, required=True)
    parser.add_argument("--signal-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--group-table", type=Path)
    parser.add_argument(
        "--reason",
        choices=("TRANSIENT_FAILURE", "EVALUATOR_DEFECT"),
        help="required for controlled recomputation",
    )
    parser.add_argument("--reason-detail", help="required explanation for recomputation")
    parser.add_argument("--amendment-id", help="named evaluator-defect amendment")
    parser.add_argument(
        "--amendment-diff",
        type=Path,
        help="diff file for the named evaluator-defect amendment",
    )
    parser.add_argument(
        "--amendment-review-receipt",
        type=Path,
        help="Sonnet read-only approval receipt for the evaluator amendment",
    )
    parser.add_argument(
        "--amendment-push-attestation",
        type=Path,
        help="independent GitHub push attestation for the evaluator amendment",
    )
    parser.add_argument(
        "--amendment-evaluator",
        type=Path,
        help="reviewed evaluator file to execute for an evaluator-defect recompute",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--execute-unseal",
        action="store_true",
        help="required explicit authorization to begin the one-time label access",
    )
    mode.add_argument(
        "--recompute-from-persisted-labels",
        action="store_true",
        help="recompute only from the ledger-bound persisted label bundle",
    )
    args = parser.parse_args()
    common = {
        "eligibility_path": args.eligibility,
        "final_freeze_path": args.final_freeze,
        "authorization_path": args.authorization,
        "readiness_path": args.readiness,
        "sanitized_chain_path": args.sanitized_chain,
        "phase1_result_path": args.phase1_result,
        "phase2_result_path": args.phase2_result,
        "phase3_result_path": args.phase3_result,
        "phase3_incart_transfer_path": args.phase3_incart_transfer,
        "system_selection_path": args.system_selection,
        "dev_group_differences_path": args.dev_group_differences,
        "mdd_receipt_path": args.mdd_receipt,
        "score_push_attestation_path": args.score_push_attestation,
        "score_receipt_path": args.score_receipt,
        "signal_receipt_path": args.signal_receipt,
        "roster_path": args.roster,
        "roster_receipt_path": args.roster_receipt,
        "score_root": args.score_root,
        "signal_root": args.signal_root,
    }
    if args.execute_unseal:
        custody_root = Path.home() / "core2612" / "S5_DATA" / "edb_custody"
        result = run_unseal(
            **common,
            label_root=custody_root / "stage7_s7_unsealed" / "labels",
            label_receipt_output_path=(
                custody_root / "stage7_s7_unsealed" / "s7_edb_label_receipt_v2.json"
            ),
            ledger_path=custody_root / "private" / "s7_edb_unseal_ledger.jsonl",
            output_path=args.output,
            group_table_path=args.group_table
            or args.output.with_name("s7_edb_group_differences.csv"),
        )
    else:
        if not args.reason or not args.reason_detail:
            parser.error(
                "--reason and --reason-detail are required for persisted-label recomputation"
            )
        result = recompute_from_persisted_labels(
            **common,
            output_path=args.output,
            reason=args.reason,
            reason_detail=args.reason_detail,
            amendment_id=args.amendment_id,
            amendment_diff_path=args.amendment_diff,
            evaluator_amendment_receipt_path=args.amendment_review_receipt,
            evaluator_amendment_push_attestation_path=(
                args.amendment_push_attestation
            ),
            evaluator_path_override=args.amendment_evaluator,
            group_table_path=args.group_table,
        )
    print(
        json.dumps(
            {
                "status": result["orchestrator_status"],
                "evaluation_status": result["evaluation_status"],
                "effective_subject_groups": result["effective_subject_groups"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
