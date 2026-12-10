#!/usr/bin/env python3
"""Formal Stage 7 EDB preflight and one-time custody unseal orchestrator.

No label receipt is read and no converter is called until the DEV, authorization,
freeze, readiness, GitHub-push, one-time-ledger, and complete score preflight
gates have passed. This module is intentionally not executed during preparation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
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


HERE = Path(__file__).resolve().parent
ORCHESTRATOR_SCHEMA = "S7_EDB_UNSEAL_ORCHESTRATOR_RECEIPT_V1"
ELIGIBILITY_SCHEMA = "S7_EDB_PREUNSEAL_ELIGIBILITY_V1"
FINAL_FREEZE_SCHEMA = "S7_EDB_FINAL_FREEZE_RECEIPT_V1"
READINESS_SCHEMA = "S7_EDB_READY_TO_SCORE_REVIEW_V1"
SANITIZED_CHAIN_SCHEMA = "S7_EDB_SANITIZED_RECEIPT_CHAIN_V1"
EXPECTED_RECORDS = 89
EXPECTED_GROUPS = 78
SEGMENT_COUNT = 45
SEGMENT_LENGTH = 40_000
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
    entries = _receipt_file_map(
        receipt,
        key="export_directory_files",
        record_tokens=record_tokens,
        segment_count=segment_count,
    )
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


def verify_github_pushed_receipt(
    *,
    repository: Path,
    score_receipt_path: Path,
    score_receipt: Mapping[str, Any],
    local_bytes: bytes,
    opener: Callable[..., Any] = urllib.request.urlopen,
) -> dict[str, str]:
    """Verify commit existence, branch ancestry, and exact GitHub receipt bytes."""
    commit = score_receipt.get("github_commit_sha")
    receipt_path = score_receipt.get("github_path")
    if not isinstance(commit, str) or not GIT_SHA_RE.fullmatch(commit):
        raise PrelabelGateError("score receipt lacks a valid GitHub commit SHA")
    if not isinstance(receipt_path, str) or Path(receipt_path).is_absolute() or ".." in Path(receipt_path).parts:
        raise PrelabelGateError("score receipt GitHub path is unsafe")

    remote = subprocess.run(
        ["git", "-C", str(repository), "remote", "get-url", "origin"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    match = re.search(
        r"(?:github\.com[:/])([^/:]+/[^/.]+?)(?:\.git)?\Z",
        remote,
    )
    if not match:
        raise PrelabelGateError("origin is not a GitHub repository")
    owner_repo = match.group(1)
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
    repository_data = get_json(api_root)
    branch = repository_data.get("default_branch")
    if not isinstance(branch, str) or not branch:
        raise PrelabelGateError("GitHub repository has no default branch")
    compare = get_json(f"{api_root}/compare/{commit}...{urllib.parse.quote(branch, safe='')}")
    if compare.get("status") not in {"ahead", "identical"}:
        raise PrelabelGateError("score receipt commit is not reachable from GitHub default branch")

    raw_url = (
        f"https://raw.githubusercontent.com/{owner_repo}/"
        f"{commit}/{urllib.parse.quote(receipt_path, safe='/')}"
    )
    request = urllib.request.Request(raw_url, headers={"User-Agent": headers["User-Agent"]})
    try:
        with opener(request, timeout=30) as response:
            github_bytes = response.read()
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise PrelabelGateError("cannot fetch frozen score receipt bytes from GitHub") from exc
    if github_bytes != local_bytes:
        raise PrelabelGateError("local score receipt differs from GitHub-pushed bytes")
    try:
        local_relative = score_receipt_path.resolve().relative_to(repository.resolve()).as_posix()
    except ValueError as exc:
        raise PrelabelGateError("score receipt is outside the GitHub repository") from exc
    if local_relative != receipt_path:
        raise PrelabelGateError("local and GitHub score receipt paths differ")
    return {
        "repository": owner_repo,
        "commit_sha": commit,
        "default_branch": branch,
        "receipt_path": receipt_path,
        "receipt_sha256": sha256_bytes(github_bytes),
    }


def _verify_dependency_hashes(
    dependencies: object,
    *,
    repository: Path,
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
        if actual != expected:
            raise PrelabelGateError(f"frozen dependency changed: {relative}")
        if relative in verified:
            raise PrelabelGateError("duplicate frozen dependency path")
        verified[relative] = actual
    return verified


def validate_prelabel_contract(
    *,
    eligibility: Mapping[str, Any],
    final_freeze: Mapping[str, Any],
    authorization: Mapping[str, Any],
    readiness: Mapping[str, Any],
    sanitized_chain: Mapping[str, Any],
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
) -> dict[str, Any]:
    if eligibility.get("schema_version") != ELIGIBILITY_SCHEMA:
        raise PrelabelGateError("unsupported DEV eligibility receipt")
    first = eligibility.get("first_complete_dev_run")
    if (
        not isinstance(first, dict)
        or first.get("complete") is not True
        or first.get("run_ordinal") != 1
        or first.get("all_expected_folds_complete") is not True
        or first.get("classification") not in {"POSITIVE_SMALL", "COMBINATION_EFFECTIVE"}
        or not first.get("run_id")
        or not SHA256_RE.fullmatch(str(first.get("runner_sha256", "")))
    ):
        raise PrelabelGateError("first complete DEV decision did not qualify")
    final = eligibility.get("final_combination")
    if not isinstance(final, dict) or final.get("is_b0") is not False:
        raise PrelabelGateError("final combination is B0 or not machine-identified")
    final_arm = final.get("arm_name")
    if not isinstance(final_arm, str) or final_arm == "B0":
        raise PrelabelGateError("final combination arm is invalid")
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
    dependency_hashes = _verify_dependency_hashes(
        final_freeze.get("dependencies"),
        repository=repository,
    )
    dependency_roles = final_freeze.get("dependency_roles")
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
        "s4_metrics": sha256_file(harness_dir / "s4_metrics.py"),
    }
    if any(dependency_roles[role] != digest for role, digest in current_role_hashes.items()):
        raise PrelabelGateError("frozen dependency differs from the code actually executed")
    boundary = final_freeze.get("custody_boundary")
    permission_paths = [
        path
        for path, digest in dependency_hashes.items()
        if digest == dependency_roles["custody_permission_test"]
    ]
    if len(permission_paths) != 1:
        raise PrelabelGateError("permission-test receipt is not uniquely frozen")
    permission_receipt = _read_json(repository / permission_paths[0])
    if (
        not isinstance(boundary, dict)
        or boundary.get("schema_version") != "S7_EDB_CUSTODY_BOUNDARY_V1"
        or boundary.get("status") != "VERIFIED"
        or boundary.get("annotation_directory_read_denied_to_model") is not True
        or boundary.get("permission_test_sha256")
        != dependency_roles["custody_permission_test"]
        or permission_receipt.get("schema_version") != "S7_EDB_CUSTODY_BOUNDARY_V1"
        or permission_receipt.get("status") != "VERIFIED"
        or permission_receipt.get("annotation_directory_read_denied_to_model") is not True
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
        or not isinstance(boundary.get("same_account_or_agent"), bool)
        or boundary.get("same_identity_disclosed") is not True
        or permission_receipt.get("same_account_or_agent")
        != boundary.get("same_account_or_agent")
        or permission_receipt.get("same_identity_disclosed")
        is not boundary.get("same_identity_disclosed")
        or permission_receipt.get("same_identity_compensating_controls_verified")
        is not boundary.get("same_identity_compensating_controls_verified")
        or (
            boundary.get("same_account_or_agent") is True
            and boundary.get("same_identity_compensating_controls_verified") is not True
        )
    ):
        raise PrelabelGateError("custody annotation-directory permission test is incomplete")
    if (
        final_freeze.get("scorer", {}).get("b0_compatibility_status") != "VERIFIED"
        or final_freeze.get("scorer", {}).get("renderer_frozen") is not True
        or final_freeze.get("scorer", {}).get("streaming_scorer_sha256")
        != dependency_roles["streaming_scorer"]
        or final_freeze.get("scorer", {}).get("renderer_sha256")
        != dependency_roles["renderer"]
        or final_freeze.get("scorer", {}).get("b0_reference_sha256")
        != dependency_roles["b0_reference"]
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
        "evaluator": sha256_file(evaluator_path),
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
    }
    if reviewed != expected_reviewed:
        raise PrelabelGateError("READY_TO_SCORE review does not bind current tool hashes")

    if sanitized_chain.get("schema_version") != SANITIZED_CHAIN_SCHEMA or sanitized_chain.get("status") != "COMPLETE":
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
    if (
        not isinstance(audit, dict)
        or not isinstance(audit.get("completed_at_utc"), str)
        or not re.fullmatch(
            r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z",
            audit["completed_at_utc"],
        )
        or not SHA256_RE.fullmatch(str(audit.get("wrapper_sha256", "")))
        or not SHA256_RE.fullmatch(str(audit.get("unique_ledger_entry_sha256", "")))
        or not SHA256_RE.fullmatch(str(audit.get("audit_summary_sha256", "")))
        or audit.get("rule_audit_rerun") is not False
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
    if (
        sanitized_chain["roster_binding"]["model_metadata_roster_sha256"]
        != model_roster_sha256
        or sanitized_chain["roster_binding"]["model_roster_receipt_sha256"]
        != model_roster_receipt_sha256
        or sanitized_chain["roster_binding"]["sorted_record_group_pair_digest_sha256"]
        != group_pair_digest_sha256
    ):
        raise PrelabelGateError("sanitized receipt chain does not bind the current roster/groups")

    contrast = eligibility["final_combination"]
    if score_receipt.get("frozen_combination_commit_sha") != contrast.get("commit_sha"):
        raise PrelabelGateError("score receipt is not bound to the frozen final combination")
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
    github = github_verifier(
        repository=repository,
        score_receipt_path=score_receipt_path,
        score_receipt=score_receipt,
        local_bytes=score_receipt_bytes,
    )
    return {
        "final_arm": final_arm,
        "leave_one_out_arms": list(final.get("leave_one_out_arms", [])),
        "final_commit_sha": str(final.get("commit_sha")),
        "dependency_hashes": dependency_hashes,
        "github": dict(github),
        "first_dev_classification": first["classification"],
        "readiness_status": readiness["status"],
    }


def _append_ledger(path: Path, event: Mapping[str, Any], *, create: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if path.parent.stat().st_mode & 0o077:
        raise PrelabelGateError("private one-time ledger directory is not owner-only")
    flags = os.O_WRONLY | os.O_APPEND
    if create:
        flags |= os.O_CREAT | os.O_EXCL
    descriptor = os.open(path, flags, 0o600)
    try:
        payload = (json.dumps(dict(event), sort_keys=True, separators=(",", ":")) + "\n").encode()
        with os.fdopen(descriptor, "ab", closefd=False) as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
    finally:
        os.close(descriptor)


def reserve_one_time_ledger(path: Path, *, run_id: str) -> None:
    if path.exists():
        raise PrelabelGateError("one-time unseal ledger already exists")
    _append_ledger(
        path,
        {
            "event": "UNSEAL_ATTEMPT_RESERVED",
            "run_id": run_id,
            "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "label_access_started": False,
        },
        create=True,
    )


def _load_custody_annotations(
    *,
    custody_root: Path,
    roster_groups: Mapping[str, str],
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


def run_unseal(
    *,
    eligibility_path: Path,
    final_freeze_path: Path,
    authorization_path: Path,
    readiness_path: Path,
    sanitized_chain_path: Path,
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
    fixed_receipt_paths = {
        "eligibility": eligibility_path,
        "final_freeze": final_freeze_path,
        "authorization": authorization_path,
        "readiness": readiness_path,
        "sanitized_chain": sanitized_chain_path,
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

    prereq = validate_prelabel_contract(
        eligibility=eligibility,
        final_freeze=final_freeze,
        authorization=authorization,
        readiness=readiness,
        sanitized_chain=sanitized_chain,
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
    if any(path.exists() for path in output_targets):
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
    reserve_one_time_ledger(ledger_path, run_id=run_id)
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    try:
        # This is the first operation permitted to access annotation input.
        record_inputs = list(
            (annotation_loader or (
                lambda groups: _load_custody_annotations(
                    custody_root=custody_root,
                    roster_groups=groups,
                )
            ))(roster_groups)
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
            score_receipt=score_receipt,
            local_bytes=score_receipt_bytes,
        )
        if dict(post_github) != prereq["github"]:
            raise PostlabelIntegrityError("GitHub-pushed score receipt binding changed")

        result = evaluator.evaluate_score_receipt(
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
                "evaluation_status": result["evaluation_status"],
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
                "label_access_started": True,
            },
            create=False,
        )
        raise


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
    parser.add_argument("--score-receipt", type=Path, required=True)
    parser.add_argument("--signal-receipt", type=Path, required=True)
    parser.add_argument("--roster", type=Path, required=True)
    parser.add_argument("--roster-receipt", type=Path, required=True)
    parser.add_argument("--score-root", type=Path, required=True)
    parser.add_argument("--signal-root", type=Path, required=True)
    parser.add_argument("--label-root", type=Path, required=True)
    parser.add_argument("--label-receipt-output", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument(
        "--custody-root",
        type=Path,
        default=Path.home() / "core2612" / "S5_DATA" / "edb_custody",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--group-table", type=Path, required=True)
    parser.add_argument(
        "--harness-dir",
        type=Path,
        default=HERE.parents[2] / "stage4" / "harness",
    )
    parser.add_argument(
        "--execute-unseal",
        action="store_true",
        help="required explicit authorization to begin the one-time label access",
    )
    args = parser.parse_args()
    if not args.execute_unseal:
        parser.error("refusing to unseal without --execute-unseal")
    result = run_unseal(
        eligibility_path=args.eligibility,
        final_freeze_path=args.final_freeze,
        authorization_path=args.authorization,
        readiness_path=args.readiness,
        sanitized_chain_path=args.sanitized_chain,
        score_receipt_path=args.score_receipt,
        signal_receipt_path=args.signal_receipt,
        roster_path=args.roster,
        roster_receipt_path=args.roster_receipt,
        score_root=args.score_root,
        signal_root=args.signal_root,
        label_root=args.label_root,
        label_receipt_output_path=args.label_receipt_output,
        ledger_path=args.ledger,
        output_path=args.output,
        group_table_path=args.group_table,
        harness_dir=args.harness_dir,
        custody_root=args.custody_root,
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
