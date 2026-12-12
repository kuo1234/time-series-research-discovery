#!/usr/bin/env python3
"""Fixed, single-process model-scoring entrypoint for the frozen S7 EDB bundle.

The frozen adapter must expose ``load_model(bundle_path)`` and
``score_segment(signal, model) -> (window_length, {arm: score_vector})``.
This entrypoint installs the process-local open guard before importing that
adapter or reading weights, and refuses subprocess creation while scoring.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import s7_edb_model_access_guard as access_guard


SCORER_CONTRACT_SCHEMA = "S7_EDB_FROZEN_SCORER_CONTRACT_V1"
SCORE_RECEIPT_SCHEMA = "S7_EDB_SCORE_RECEIPT_V1"
TOKEN_RE = re.compile(r"EDB-HMAC-SHA256:[0-9a-f]{64}\Z")
SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
EXPECTED_RECORDS = 89
EXPECTED_GROUPS = 78
SEGMENT_COUNT = 45
SEGMENT_LENGTH = 40_000


class ScoreEntrypointError(RuntimeError):
    """A scorer, input, or score-grid contract failed closed."""


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_object(path: Path, what: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ScoreEntrypointError(f"invalid {what} JSON") from exc
    if not isinstance(value, dict):
        raise ScoreEntrypointError(f"{what} root must be an object")
    return value


def _canonical_directory(path: Path, what: str) -> Path:
    try:
        resolved = path.expanduser().resolve(strict=True)
    except OSError as exc:
        raise ScoreEntrypointError(f"{what} cannot be canonically resolved") from exc
    if not resolved.is_dir():
        raise ScoreEntrypointError(f"{what} must be a directory")
    return resolved


def _assert_outside(path: Path, custody_root: Path, what: str) -> None:
    if path == custody_root or path.is_relative_to(custody_root):
        raise ScoreEntrypointError(f"{what} resolves inside custody")


def _safe_relative(root: Path, value: object, what: str) -> Path:
    if not isinstance(value, str):
        raise ScoreEntrypointError(f"{what} path is malformed")
    relative = Path(value)
    if relative.is_absolute() or not relative.parts or any(
        part in {"", ".", ".."} for part in relative.parts
    ):
        raise ScoreEntrypointError(f"{what} path is unsafe")
    canonical_root = root.expanduser().resolve()
    resolved = (canonical_root / relative).resolve()
    if not resolved.is_relative_to(canonical_root):
        raise ScoreEntrypointError(f"{what} path escapes its declared root")
    return resolved


def _load_roster(path: Path) -> dict[str, str]:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    required = {
        "record_token",
        "subject_group_token",
        "metadata_qualified",
        "signal_index",
        "sampling_hz",
        "record_length_samples",
        "segment_length_samples",
        "segment_count",
        "selection_lineage_status",
        "historical_development_exposure",
    }
    if not rows or set(rows[0]) != required:
        raise ScoreEntrypointError("frozen model roster schema is invalid")
    groups: dict[str, str] = {}
    for row in rows:
        token = row["record_token"]
        group = row["subject_group_token"]
        if (
            not isinstance(token, str)
            or not TOKEN_RE.fullmatch(token)
            or not isinstance(group, str)
            or not TOKEN_RE.fullmatch(group)
            or token in groups
            or row["metadata_qualified"] != "True"
            or row["signal_index"] != "0"
            or float(row["sampling_hz"]) != 250.0
            or int(row["record_length_samples"]) != SEGMENT_COUNT * SEGMENT_LENGTH
            or int(row["segment_length_samples"]) != SEGMENT_LENGTH
            or int(row["segment_count"]) != SEGMENT_COUNT
            or row["selection_lineage_status"] != "UNKNOWN"
            or row["historical_development_exposure"] not in {"UNKNOWN", "EXPOSED"}
        ):
            raise ScoreEntrypointError("frozen model roster row violates its contract")
        groups[token] = group
    if len(groups) != EXPECTED_RECORDS or len(set(groups.values())) != EXPECTED_GROUPS:
        raise ScoreEntrypointError("frozen model roster must contain 89 records / 78 groups")
    return groups


def _signal_file_map(
    receipt: Mapping[str, Any],
    *,
    signal_root: Path,
    record_tokens: Sequence[str],
) -> dict[tuple[str, int], dict[str, Any]]:
    if (
        receipt.get("schema_version") != "S7_EDB_SIGNAL_EXPORT_RECEIPT_V1"
        or receipt.get("status") != "COMPLETE"
        or receipt.get("signal_index") != 0
        or receipt.get("sampling_hz") != 250
        or receipt.get("record_length_samples") != SEGMENT_COUNT * SEGMENT_LENGTH
        or receipt.get("segment_length_samples") != SEGMENT_LENGTH
        or receipt.get("segments_per_record") != SEGMENT_COUNT
        or receipt.get("record_count") != EXPECTED_RECORDS
        or receipt.get("segment_file_count") != EXPECTED_RECORDS * SEGMENT_COUNT
    ):
        raise ScoreEntrypointError("signal-export receipt metadata is invalid")
    rows = receipt.get("export_directory_files")
    if not isinstance(rows, list):
        raise ScoreEntrypointError("signal-export receipt file inventory is missing")
    expected = {
        (token, segment)
        for token in record_tokens
        for segment in range(SEGMENT_COUNT)
    }
    result: dict[tuple[str, int], dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ScoreEntrypointError("signal-export inventory row is malformed")
        token = row.get("record_token")
        segment = row.get("segment_index")
        path = row.get("path")
        if (
            token not in record_tokens
            or not isinstance(segment, int)
            or isinstance(segment, bool)
            or not 0 <= segment < SEGMENT_COUNT
            or not isinstance(path, str)
            or not SHA256_RE.fullmatch(str(row.get("sha256", "")))
            or row.get("sample_count") != SEGMENT_LENGTH
        ):
            raise ScoreEntrypointError("signal-export inventory row has invalid fields")
        key = (token, segment)
        if key in result:
            raise ScoreEntrypointError("signal-export inventory contains duplicate rows")
        file_path = _safe_relative(signal_root, path, "signal segment")
        if not file_path.is_file() or _sha256_file(file_path) != row["sha256"]:
            raise ScoreEntrypointError("signal segment is absent or its hash differs")
        result[key] = {**row, "_resolved_path": file_path}
    if set(result) != expected:
        raise ScoreEntrypointError("signal receipt does not cover the complete 89-by-45 grid")
    actual = {
        path.relative_to(signal_root).as_posix()
        for path in signal_root.rglob("*")
        if path.is_file()
    }
    if actual != {str(row["path"]) for row in rows}:
        raise ScoreEntrypointError("signal root has missing or unlisted files")
    return result


def score_grid(
    *,
    record_groups: Mapping[str, str],
    signal_entries: Mapping[tuple[str, int], Mapping[str, Any]],
    signal_root: Path,
    score_root: Path,
    scoring_adapter: Any,
    model: Any,
    allowed_arms: Sequence[str],
    expected_records: int = EXPECTED_RECORDS,
    expected_groups: int = EXPECTED_GROUPS,
    segment_count: int = SEGMENT_COUNT,
    segment_length: int = SEGMENT_LENGTH,
) -> list[dict[str, Any]]:
    """Score and persist one complete finite-valued paired segment grid."""
    import numpy as np

    tokens = tuple(sorted(record_groups))
    if (
        len(tokens) != expected_records
        or len({record_groups[token] for token in tokens}) != expected_groups
        or len(signal_entries) != expected_records * segment_count
        or len(allowed_arms) < 2
        or len(set(allowed_arms)) != len(allowed_arms)
        or allowed_arms[0] != "B0"
    ):
        raise ScoreEntrypointError("scoring inputs do not match the declared complete grid")
    score_root.mkdir(parents=True, exist_ok=False)
    output_rows = []
    for token in tokens:
        for segment in range(segment_count):
            entry = signal_entries[(token, segment)]
            signal_path = Path(entry["_resolved_path"])
            signal = np.load(signal_path, allow_pickle=False)
            if (
                signal.ndim != 1
                or len(signal) != segment_length
                or not np.issubdtype(signal.dtype, np.number)
                or not np.isfinite(signal).all()
            ):
                raise ScoreEntrypointError(f"{token}/{segment}: signal is malformed")
            try:
                window_length, scores_by_arm = scoring_adapter.score_segment(
                    signal, model
                )
            except Exception as exc:
                raise ScoreEntrypointError(
                    f"frozen scorer failed for segment {segment}"
                ) from exc
            if (
                not isinstance(window_length, int)
                or isinstance(window_length, bool)
                or not 1 <= window_length <= segment_length
                or not isinstance(scores_by_arm, Mapping)
                or set(scores_by_arm) != set(allowed_arms)
            ):
                raise ScoreEntrypointError("scorer output arms/window length are invalid")
            validated_scores = {}
            for arm in allowed_arms:
                values = np.asarray(scores_by_arm[arm], dtype=np.float64)
                if (
                    values.ndim != 1
                    or len(values) != segment_length
                    or not np.isfinite(values).all()
                ):
                    raise ScoreEntrypointError(
                        f"{token}/{segment}/{arm}: score vector is malformed or non-finite"
                    )
                validated_scores[arm] = values
            descriptors = {}
            for arm in allowed_arms:
                values = validated_scores[arm]
                relative = (
                    f"{token.split(':', 1)[1]}/segment-{segment:02d}/{arm}.npy"
                )
                destination = _safe_relative(score_root, relative, "score output")
                destination.parent.mkdir(parents=True, exist_ok=True)
                with destination.open("xb") as stream:
                    np.save(stream, values, allow_pickle=False)
                    stream.flush()
                    os.fsync(stream.fileno())
                descriptors[arm] = {
                    "path": relative,
                    "sha256": _sha256_file(destination),
                }
            output_rows.append(
                {
                    "record_token": token,
                    "segment_index": segment,
                    "window_length": window_length,
                    "source_segment_sha256": entry["sha256"],
                    "scores": descriptors,
                }
            )
    return output_rows


def _validate_p2_score_contract(
    *,
    contract: Mapping[str, Any],
    final_freeze: Mapping[str, Any],
    repository: Path,
    dependency_hashes: Mapping[str, str],
) -> None:
    """Bind P2's full-sequence, three-seed inference contract before model load."""
    p2_freeze = final_freeze.get("p2_edb_contract")
    if (
        not isinstance(p2_freeze, Mapping)
        or p2_freeze.get("schema_version") != "S7_EDB_P2_FINAL_SYSTEM_FREEZE_V1"
        or p2_freeze.get("status") != "FROZEN"
        or p2_freeze.get("system_id") != "PHASE1_PLUS_P2_READOUT"
        or final_freeze.get("p3_edb_contract") is not None
    ):
        raise ScoreEntrypointError("P2 selection lacks its final-system freeze contract")
    expected_shared_fields = {
        "phase1_combination": p2_freeze.get("phase1_combination"),
        "phase1_result_sha256": p2_freeze.get("phase1_result_sha256"),
        "phase2_result_sha256": p2_freeze.get("phase2_result_sha256"),
        "system_selection_sha256": p2_freeze.get("system_selection_sha256"),
        "sequence_context_scope": "FULL_SEQUENCE",
        "seed_ids": ["20261208", "20261209", "20261210"],
        "seed_ensemble": "mean_probability_of_three_frozen_seeds",
    }
    if (
        p2_freeze.get("sequence_context_scope") != "FULL_SEQUENCE"
        or p2_freeze.get("edb_segment_count") != SEGMENT_COUNT
        or p2_freeze.get("edb_segment_length_samples") != SEGMENT_LENGTH
        or not isinstance(p2_freeze.get("phase1_combination"), str)
        or not p2_freeze.get("phase1_combination")
        or any(
            not SHA256_RE.fullmatch(str(p2_freeze.get(key, "")))
            for key in (
                "phase1_result_sha256",
                "phase2_result_sha256",
                "system_selection_sha256",
            )
        )
        or p2_freeze.get("seed_ids") != expected_shared_fields["seed_ids"]
        or p2_freeze.get("seed_ensemble") != expected_shared_fields["seed_ensemble"]
        or any(contract.get(key) != value for key, value in expected_shared_fields.items())
    ):
        raise ScoreEntrypointError(
            "P2 scorer contract does not bind the frozen full-sequence ensemble"
        )
    artifacts = p2_freeze.get("artifacts")
    required_roles = {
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
    if not isinstance(artifacts, Mapping) or set(artifacts) != required_roles:
        raise ScoreEntrypointError("P2 freeze artifact-role inventory is incomplete")
    verified_artifacts = {}
    seen_paths = set()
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
            raise ScoreEntrypointError(f"P2 freeze artifact descriptor is invalid: {role}")
        seen_paths.add(descriptor["path"])
        path = _safe_relative(repository, descriptor["path"], f"P2 {role}")
        if not path.is_file() or _sha256_file(path) != descriptor["sha256"]:
            raise ScoreEntrypointError(f"P2 frozen artifact hash differs: {role}")
        verified_artifacts[role] = dict(descriptor)
        if role != "scorer_contract" and dependency_hashes.get(
            descriptor["path"]
        ) != descriptor["sha256"]:
            raise ScoreEntrypointError(
                f"P2 frozen artifact is absent from the final dependency inventory: {role}"
            )
    seed_hashes = {
        seed_id: verified_artifacts[f"seed_{seed_id}_weights"]["sha256"]
        for seed_id in ("20261208", "20261209", "20261210")
    }
    inference = _load_object(
        _safe_relative(
            repository,
            verified_artifacts["edb_inference_contract"]["path"],
            "P2 EDB inference contract",
        ),
        "P2 EDB inference contract",
    )
    expected_inference = {
        "schema_version": "S7_EDB_P2_EDB_INFERENCE_CONTRACT_V1",
        "status": "FROZEN",
        "system_id": "PHASE1_PLUS_P2_READOUT",
        **expected_shared_fields,
        "edb_segment_count": SEGMENT_COUNT,
        "edb_segment_length_samples": SEGMENT_LENGTH,
        "seed_weight_sha256_by_id": seed_hashes,
        "ensemble_bundle_sha256": verified_artifacts[
            "three_seed_ensemble_bundle"
        ]["sha256"],
        "full_sequence_context_sha256": verified_artifacts[
            "full_sequence_context"
        ]["sha256"],
    }
    if inference != expected_inference:
        raise ScoreEntrypointError(
            "P2 inference contract differs from the frozen seed/context artifacts"
        )
    bundle = verified_artifacts["three_seed_ensemble_bundle"]
    if (
        contract.get("model_bundle_path") != bundle["path"]
        or contract.get("model_bundle_sha256") != bundle["sha256"]
        or contract.get("full_sequence_context_sha256")
        != verified_artifacts["full_sequence_context"]["sha256"]
        or contract.get("edb_inference_contract_sha256")
        != verified_artifacts["edb_inference_contract"]["sha256"]
        or contract.get("score_entrypoint_sha256")
        != _sha256_file(Path(__file__).resolve())
        or contract.get("allowed_arms") != ["B0", "P2_FINAL"]
        or contract.get("primary_contrast")
        != {"reference_arm": "B0", "contrast_arm": "P2_FINAL"}
    ):
        raise ScoreEntrypointError(
            "P2 scorer contract does not bind the selected ensemble/score entrypoint"
        )
    module_relative = contract.get("scorer_module_path")
    scorer_bindings = contract.get("score_receipt_bindings")
    if (
        not isinstance(module_relative, str)
        or dependency_hashes.get(module_relative)
        != contract.get("scorer_module_sha256")
        or not isinstance(scorer_bindings, Mapping)
        or scorer_bindings.get("dependency_hashes") != dict(dependency_hashes)
    ):
        raise ScoreEntrypointError(
            "P2 scorer module or dependency inventory is not frozen"
        )


def _validate_p3_score_contract(
    *,
    contract: Mapping[str, Any],
    final_freeze: Mapping[str, Any],
    repository: Path,
    dependency_hashes: Mapping[str, str],
) -> None:
    """Bind the selected P3 full-sequence, three-seed ensemble before load."""
    freeze = final_freeze.get("p3_edb_contract")
    if (
        not isinstance(freeze, Mapping)
        or freeze.get("schema_version") != "S7_EDB_P3_FINAL_SYSTEM_FREEZE_V1"
        or freeze.get("status") != "FROZEN"
        or freeze.get("system_id") != "PHASE1_PLUS_P3_READOUT"
        or final_freeze.get("p2_edb_contract") is not None
    ):
        raise ScoreEntrypointError("P3 selection lacks its final-system freeze contract")
    selected_arm = freeze.get("selected_p3_arm")
    if selected_arm not in {"P3-RANK", "P3-PATH"}:
        raise ScoreEntrypointError("P3 freeze identifies an unknown selected arm")
    expected_shared = {
        "system_id": "PHASE1_PLUS_P3_READOUT",
        "selected_p3_arm": selected_arm,
        "phase1_combination": freeze.get("phase1_combination"),
        "phase1_result_sha256": freeze.get("phase1_result_sha256"),
        "phase2_result_sha256": freeze.get("phase2_result_sha256"),
        "phase3_result_sha256": freeze.get("phase3_result_sha256"),
        "phase3_incart_transfer_sha256": freeze.get(
            "phase3_incart_transfer_sha256"
        ),
        "system_selection_sha256": freeze.get("system_selection_sha256"),
        "sequence_context_scope": "FULL_SEQUENCE",
        "seed_ids": ["20261208", "20261209", "20261210"],
        "seed_ensemble": "mean_probability_of_three_frozen_seeds",
    }
    if (
        freeze.get("sequence_context_scope") != "FULL_SEQUENCE"
        or freeze.get("edb_segment_count") != SEGMENT_COUNT
        or freeze.get("edb_segment_length_samples") != SEGMENT_LENGTH
        or any(
            not isinstance(freeze.get(key), str) or not freeze.get(key)
            for key in ("phase1_combination",)
        )
        or any(
            not SHA256_RE.fullmatch(str(freeze.get(key, "")))
            for key in (
                "phase1_result_sha256",
                "phase2_result_sha256",
                "phase3_result_sha256",
                "phase3_incart_transfer_sha256",
                "system_selection_sha256",
            )
        )
        or freeze.get("seed_ids") != expected_shared["seed_ids"]
        or freeze.get("seed_ensemble") != expected_shared["seed_ensemble"]
        or any(contract.get(key) != value for key, value in expected_shared.items())
    ):
        raise ScoreEntrypointError(
            "P3 scorer contract does not bind the full-sequence three-seed ensemble"
        )
    artifacts = freeze.get("artifacts")
    required_roles = {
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
    if not isinstance(artifacts, Mapping) or set(artifacts) != required_roles:
        raise ScoreEntrypointError("P3 freeze artifact-role inventory is incomplete")
    verified = {}
    seen_paths = set()
    for role, descriptor in artifacts.items():
        if (
            not isinstance(descriptor, Mapping)
            or set(descriptor) != {"path", "sha256"}
            or not isinstance(descriptor.get("path"), str)
            or Path(descriptor["path"]).is_absolute()
            or "\\" in descriptor["path"]
            or ".." in Path(descriptor["path"]).parts
            or descriptor["path"] in seen_paths
            or not SHA256_RE.fullmatch(str(descriptor.get("sha256", "")))
        ):
            raise ScoreEntrypointError(f"P3 artifact descriptor is invalid: {role}")
        seen_paths.add(descriptor["path"])
        artifact_path = _safe_relative(repository, descriptor["path"], f"P3 {role}")
        if not artifact_path.is_file() or _sha256_file(artifact_path) != descriptor["sha256"]:
            raise ScoreEntrypointError(f"P3 artifact hash differs: {role}")
        verified[role] = dict(descriptor)
        if role != "scorer_contract" and dependency_hashes.get(
            descriptor["path"]
        ) != descriptor["sha256"]:
            raise ScoreEntrypointError(
                f"P3 frozen artifact is absent from dependency inventory: {role}"
            )
    seed_ids = ("20261208", "20261209", "20261210")
    inference = _load_object(
        _safe_relative(
            repository,
            verified["edb_inference_contract"]["path"],
            "P3 EDB inference contract",
        ),
        "P3 EDB inference contract",
    )
    expected_inference = {
        "schema_version": "S7_EDB_P3_EDB_INFERENCE_CONTRACT_V1",
        "status": "FROZEN",
        **expected_shared,
        "edb_segment_count": SEGMENT_COUNT,
        "edb_segment_length_samples": SEGMENT_LENGTH,
        "seed_weight_sha256_by_id": {
            seed_id: verified[f"seed_{seed_id}_weights"]["sha256"]
            for seed_id in seed_ids
        },
        "ensemble_bundle_sha256": verified["three_seed_ensemble_bundle"]["sha256"],
        "full_sequence_context_sha256": verified["full_sequence_context"]["sha256"],
    }
    if inference != expected_inference:
        raise ScoreEntrypointError(
            "P3 inference contract differs from the frozen seed/context artifacts"
        )
    final_arm = f"{selected_arm}_FINAL"
    bundle = verified["three_seed_ensemble_bundle"]
    scorer_contract_path = Path(verified["scorer_contract"]["path"])
    scorer_contract_dir = scorer_contract_path.parent
    try:
        expected_bundle_path = Path(bundle["path"]).relative_to(
            scorer_contract_dir
        ).as_posix()
    except ValueError as exc:
        raise ScoreEntrypointError(
            "P3 ensemble bundle must be under the scorer-contract directory"
        ) from exc
    if (
        contract.get("model_bundle_path") != expected_bundle_path
        or contract.get("model_bundle_sha256") != bundle["sha256"]
        or contract.get("full_sequence_context_sha256")
        != verified["full_sequence_context"]["sha256"]
        or contract.get("edb_inference_contract_sha256")
        != verified["edb_inference_contract"]["sha256"]
        or contract.get("score_entrypoint_sha256")
        != _sha256_file(Path(__file__).resolve())
        or contract.get("allowed_arms") != ["B0", final_arm]
        or contract.get("primary_contrast")
        != {"reference_arm": "B0", "contrast_arm": final_arm}
    ):
        raise ScoreEntrypointError(
            "P3 scorer contract does not bind its selected ensemble/entrypoint"
        )
    module_relative = contract.get("scorer_module_path")
    scorer_bindings = contract.get("score_receipt_bindings")
    try:
        module_dependency_path = (
            scorer_contract_dir / module_relative
        ).as_posix()
    except TypeError as exc:
        raise ScoreEntrypointError("P3 scorer module path is malformed") from exc
    if (
        not isinstance(module_relative, str)
        or dependency_hashes.get(module_dependency_path)
        != contract.get("scorer_module_sha256")
        or not isinstance(scorer_bindings, Mapping)
        or scorer_bindings.get("dependency_hashes") != dict(dependency_hashes)
    ):
        raise ScoreEntrypointError(
            "P3 scorer module or dependency inventory is not frozen"
        )


def run_score_process(
    *,
    repository_root: Path,
    contract_path: Path,
    final_freeze_receipt_path: Path,
    custody_root: Path,
    signal_root: Path,
    score_root: Path,
    signal_receipt_path: Path,
    roster_path: Path,
    output_receipt_path: Path,
    private_absolute_path_log: Path,
) -> dict[str, Any]:
    """Execute the fixed scoring contract in one audited process."""
    protected = _canonical_directory(custody_root, "custody_root")
    repository = _canonical_directory(repository_root, "repository_root")
    _assert_outside(repository, protected, "repository_root")
    signal_dir = _canonical_directory(signal_root, "signal_root")
    _assert_outside(signal_dir, protected, "signal_root")
    contract_file = contract_path.expanduser().resolve(strict=True)
    freeze_file = final_freeze_receipt_path.expanduser().resolve(strict=True)
    if (
        not contract_file.is_file()
        or not contract_file.is_relative_to(repository)
        or not freeze_file.is_file()
        or not freeze_file.is_relative_to(repository)
    ):
        raise ScoreEntrypointError(
            "scorer contract and final-freeze receipt must be repository files"
        )
    model_root = _canonical_directory(contract_file.parent, "model_root")
    _assert_outside(model_root, protected, "model_root")
    score_parent = _canonical_directory(
        score_root.expanduser().parent, "score output parent"
    )
    _assert_outside(score_parent, protected, "score output parent")
    score_dir = (score_parent / score_root.name).resolve()
    if score_dir.parent != score_parent or score_dir.exists():
        raise ScoreEntrypointError("score_root already exists or escapes its output parent")
    output_path = output_receipt_path.expanduser().resolve()
    if (
        output_path == score_dir
        or output_path.is_relative_to(score_dir)
        or output_path.exists()
    ):
        raise ScoreEntrypointError(
            "score receipt is inside score_root or its destination already exists"
        )
    _assert_outside(output_path, protected, "score receipt")
    _assert_outside(output_path.parent, protected, "score receipt parent")
    _assert_outside(signal_receipt_path.expanduser().resolve(), protected, "signal receipt")
    _assert_outside(roster_path.expanduser().resolve(), protected, "model roster")
    if private_absolute_path_log.expanduser().resolve().exists():
        raise ScoreEntrypointError("private absolute-path log already exists")

    audit = access_guard.start_audit(
        protected,
        path_roots={
            "signal_root": signal_dir,
            "score_root": score_dir,
            "model_root": model_root,
            "repository_root": repository,
            "freeze_root": freeze_file.parent,
            "roster_root": roster_path.expanduser().resolve().parent,
            "receipt_root": signal_receipt_path.expanduser().resolve().parent,
        },
        private_absolute_path_log=private_absolute_path_log,
    )
    try:
        import numpy as np

        contract = _load_object(contract_file, "frozen scorer contract")
        final_freeze = _load_object(freeze_file, "final freeze receipt")
        contract_sha256 = _sha256_file(contract_file)
        if (
            final_freeze.get("schema_version") != "S7_EDB_FINAL_FREEZE_RECEIPT_V1"
            or final_freeze.get("status") != "FROZEN"
            or contract.get("schema_version") != SCORER_CONTRACT_SCHEMA
            or contract.get("status") != "FROZEN"
            or contract.get("record_count") != EXPECTED_RECORDS
            or contract.get("segments_per_record") != SEGMENT_COUNT
            or contract.get("segment_length_samples") != SEGMENT_LENGTH
            or contract.get("signal_root_sha256") != _sha256_file(signal_receipt_path)
        ):
            raise ScoreEntrypointError("frozen scorer contract is incomplete or mismatched")
        bindings = contract.get("score_receipt_bindings")
        required_binding_keys = {
            "dependency_hashes",
            "model_roster_receipt_sha256",
            "eligibility_receipt_sha256",
            "dev_result_artifact_sha256",
            "dev_result_artifact_path",
            "phase2_result_sha256",
            "phase2_result_artifact_path",
            "phase3_result_sha256",
            "phase3_result_artifact_path",
            "phase3_incart_transfer_sha256",
            "phase3_incart_transfer_artifact_path",
            "system_selection_receipt_sha256",
            "system_selection_receipt_path",
            "dev_group_differences_sha256",
            "readiness_receipt_sha256",
            "authorization_sha256",
            "sanitized_chain_sha256",
            "mdd_receipt_sha256",
        }
        if (
            not isinstance(bindings, Mapping)
            or set(bindings) != required_binding_keys
            or any(
                not SHA256_RE.fullmatch(str(bindings.get(name, "")))
                for name in required_binding_keys - {
                    "dependency_hashes",
                    "dev_result_artifact_path",
                    "phase2_result_artifact_path",
                    "phase3_result_artifact_path",
                    "phase3_incart_transfer_artifact_path",
                    "system_selection_receipt_path",
                }
            )
            or not isinstance(bindings.get("dependency_hashes"), Mapping)
            or not bindings["dependency_hashes"]
            or any(
                not isinstance(path, str)
                or Path(path).is_absolute()
                or ".." in Path(path).parts
                or not SHA256_RE.fullmatch(str(digest))
                for path, digest in bindings["dependency_hashes"].items()
            )
        ):
            raise ScoreEntrypointError("frozen score-receipt bindings are incomplete")
        frozen_dependencies = final_freeze.get("dependencies")
        if not isinstance(frozen_dependencies, list) or not frozen_dependencies:
            raise ScoreEntrypointError("final freeze has no dependency inventory")
        frozen_dependency_hashes = {}
        for descriptor in frozen_dependencies:
            if (
                not isinstance(descriptor, Mapping)
                or set(descriptor) != {"path", "sha256"}
                or not isinstance(descriptor.get("path"), str)
                or Path(descriptor["path"]).is_absolute()
                or ".." in Path(descriptor["path"]).parts
                or not SHA256_RE.fullmatch(str(descriptor.get("sha256", "")))
                or descriptor["path"] in frozen_dependency_hashes
            ):
                raise ScoreEntrypointError("final-freeze dependency row is malformed")
            dependency_path = _safe_relative(
                repository, descriptor["path"], "frozen dependency"
            )
            if (
                not dependency_path.is_file()
                or _sha256_file(dependency_path) != descriptor["sha256"]
            ):
                raise ScoreEntrypointError("final-freeze dependency hash differs")
            frozen_dependency_hashes[descriptor["path"]] = descriptor["sha256"]
        if dict(bindings["dependency_hashes"]) != frozen_dependency_hashes:
            raise ScoreEntrypointError(
                "scorer contract dependency hashes differ from the final freeze"
            )
        entrypoint_sha256 = _sha256_file(Path(__file__).resolve())
        dependency_roles = final_freeze.get("dependency_roles")
        frozen_scorer = final_freeze.get("scorer")
        if (
            not isinstance(dependency_roles, Mapping)
            or dependency_roles.get("score_entrypoint") != entrypoint_sha256
            or entrypoint_sha256 not in frozen_dependency_hashes.values()
            or not isinstance(frozen_scorer, Mapping)
            or frozen_scorer.get("score_entrypoint_sha256") != entrypoint_sha256
            or contract.get("score_entrypoint_sha256") != entrypoint_sha256
        ):
            raise ScoreEntrypointError(
                "final freeze does not bind this fixed scorer entrypoint"
            )
        p2_freeze = final_freeze.get("p2_edb_contract")
        p3_freeze = final_freeze.get("p3_edb_contract")
        selected_freeze = (
            p2_freeze
            if isinstance(p2_freeze, Mapping)
            else p3_freeze if isinstance(p3_freeze, Mapping) else None
        )
        selected_artifacts = (
            selected_freeze.get("artifacts")
            if isinstance(selected_freeze, Mapping)
            else None
        )
        contract_descriptor = (
            selected_artifacts.get("scorer_contract")
            if isinstance(selected_artifacts, Mapping)
            else final_freeze.get("scorer_contract")
        )
        contract_relative = contract_file.relative_to(repository).as_posix()
        if (
            contract_relative in frozen_dependency_hashes
            or not isinstance(contract_descriptor, Mapping)
            or set(contract_descriptor) != {"path", "sha256"}
            or contract_descriptor.get("path") != contract_relative
            or contract_descriptor.get("sha256") != contract_sha256
        ):
            raise ScoreEntrypointError(
                "final freeze does not bind the exact scorer contract bytes"
            )
        for key in (
            "dev_result_artifact_path",
            "phase2_result_artifact_path",
            "phase3_result_artifact_path",
            "phase3_incart_transfer_artifact_path",
            "system_selection_receipt_path",
        ):
            path_value = bindings.get(key)
            if (
                not isinstance(path_value, str)
                or Path(path_value).is_absolute()
                or not Path(path_value).parts
                or ".." in Path(path_value).parts
            ):
                raise ScoreEntrypointError(f"frozen receipt binding path is invalid: {key}")
        for path_key, sha_key in (
            ("dev_result_artifact_path", "dev_result_artifact_sha256"),
            ("phase2_result_artifact_path", "phase2_result_sha256"),
            ("phase3_result_artifact_path", "phase3_result_sha256"),
            (
                "phase3_incart_transfer_artifact_path",
                "phase3_incart_transfer_sha256",
            ),
            ("system_selection_receipt_path", "system_selection_receipt_sha256"),
        ):
            bound_path = _safe_relative(repository, bindings[path_key], path_key)
            if not bound_path.is_file() or _sha256_file(bound_path) != bindings[sha_key]:
                raise ScoreEntrypointError(f"frozen receipt bytes differ: {path_key}")
        selection_path = _safe_relative(
            repository,
            bindings["system_selection_receipt_path"],
            "system-selection receipt",
        )
        selection = _load_object(selection_path, "system-selection receipt")
        if (
            selection.get("system_id") != contract.get("system_id")
            or contract.get("system_selection_sha256")
            != bindings["system_selection_receipt_sha256"]
            or final_freeze.get("system_selection") != selection
        ):
            raise ScoreEntrypointError(
                "scorer contract differs from the frozen system selection"
            )
        final_combination = final_freeze.get("final_combination")
        if (
            not isinstance(final_combination, Mapping)
            or final_combination.get("commit_sha")
            != contract.get("frozen_system_commit_sha")
        ):
            raise ScoreEntrypointError(
                "scorer contract differs from the final-freeze commit"
            )
        module_relative = contract.get("scorer_module_path")
        bundle_relative = contract.get("model_bundle_path")
        if not isinstance(module_relative, str) or not isinstance(bundle_relative, str):
            raise ScoreEntrypointError("frozen scorer module/bundle paths are missing")
        module_path = _safe_relative(model_root, module_relative, "scorer module")
        bundle_path = _safe_relative(model_root, bundle_relative, "model bundle")
        expected_module_sha = contract.get("scorer_module_sha256")
        expected_bundle_sha = contract.get("model_bundle_sha256")
        if (
            not SHA256_RE.fullmatch(str(expected_module_sha))
            or not SHA256_RE.fullmatch(str(expected_bundle_sha))
            or _sha256_file(module_path) != expected_module_sha
            or _sha256_file(bundle_path) != expected_bundle_sha
        ):
            raise ScoreEntrypointError("frozen scorer module/bundle hashes differ")
        allowed_arms = contract.get("allowed_arms")
        if (
            not isinstance(allowed_arms, list)
            or len(allowed_arms) < 2
            or allowed_arms[0] != "B0"
            or any(not isinstance(arm, str) or not arm for arm in allowed_arms)
            or len(set(allowed_arms)) != len(allowed_arms)
            or contract.get("primary_contrast")
            != {"reference_arm": "B0", "contrast_arm": allowed_arms[1]}
        ):
            raise ScoreEntrypointError("frozen scorer arm contract is invalid")
        if (
            selection.get("contrast_arm") != allowed_arms[1]
            or final_combination.get("arm_name") != allowed_arms[1]
        ):
            raise ScoreEntrypointError(
                "scorer arms differ from the selected final-system contrast"
            )
        if contract.get("system_id") == "PHASE1_PLUS_P2_READOUT":
            _validate_p2_score_contract(
                contract=contract,
                final_freeze=final_freeze,
                repository=repository,
                dependency_hashes=frozen_dependency_hashes,
            )
        elif contract.get("system_id") == "PHASE1_PLUS_P3_READOUT":
            if (
                contract.get("selected_p3_arm") != selection.get("selected_p3_arm")
                or final_combination.get("arm_name")
                != f"{selection.get('selected_p3_arm')}_FINAL"
            ):
                raise ScoreEntrypointError(
                    "P3 scorer contract differs from the selected P3 arm"
                )
            _validate_p3_score_contract(
                contract=contract,
                final_freeze=final_freeze,
                repository=repository,
                dependency_hashes=frozen_dependency_hashes,
            )
        elif (
            contract.get("system_id") != "PHASE1_FINAL"
            or final_freeze.get("p2_edb_contract") is not None
            or final_freeze.get("p3_edb_contract") is not None
        ):
            raise ScoreEntrypointError(
                "scorer contract system ID differs from the final-freeze route"
            )

        record_groups = _load_roster(roster_path)
        signal_receipt = _load_object(signal_receipt_path, "signal-export receipt")
        signal_entries = _signal_file_map(
            signal_receipt,
            signal_root=signal_dir,
            record_tokens=tuple(record_groups),
        )
        spec = importlib.util.spec_from_file_location(
            "_s7_edb_frozen_scoring_adapter", module_path
        )
        if spec is None or spec.loader is None:
            raise ScoreEntrypointError("frozen scoring adapter cannot be loaded")
        scoring_adapter = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = scoring_adapter
        sys.dont_write_bytecode = True
        spec.loader.exec_module(scoring_adapter)
        if not callable(getattr(scoring_adapter, "load_model", None)) or not callable(
            getattr(scoring_adapter, "score_segment", None)
        ):
            raise ScoreEntrypointError("frozen scoring adapter API is incomplete")
        model = scoring_adapter.load_model(bundle_path)
        score_entries = score_grid(
            record_groups=record_groups,
            signal_entries=signal_entries,
            signal_root=signal_dir,
            score_root=score_dir,
            scoring_adapter=scoring_adapter,
            model=model,
            allowed_arms=allowed_arms,
            expected_records=EXPECTED_RECORDS,
            expected_groups=EXPECTED_GROUPS,
            segment_count=SEGMENT_COUNT,
            segment_length=SEGMENT_LENGTH,
        )
        score_tree = {
            path.relative_to(score_dir).as_posix()
            for path in score_dir.rglob("*")
            if path.is_file()
        }
        expected_tree = {
            descriptor["path"]
            for entry in score_entries
            for descriptor in entry["scores"].values()
        }
        if score_tree != expected_tree or len(score_entries) != EXPECTED_RECORDS * SEGMENT_COUNT:
            raise ScoreEntrypointError("scorer did not produce the complete 89-by-45 grid")
    finally:
        access_guard.stop_audit(audit)

    evidence = audit.evidence()
    if evidence["custody_open_denied_attempt_count"] or evidence[
        "subprocess_denied_attempt_count"
    ]:
        raise ScoreEntrypointError("custody or subprocess access was denied during scoring")
    if (
        evidence["audited_process_count"] != 1
        or len(evidence["process_evidence"]) != 1
        or evidence["process_evidence"][0]["pid"] != os.getpid()
    ):
        raise ScoreEntrypointError("score process audit evidence is incomplete")
    receipt = {
        "schema_version": SCORE_RECEIPT_SCHEMA,
        "status": "FROZEN",
        **dict(bindings),
        "final_freeze_receipt_sha256": _sha256_file(freeze_file),
        "signal_index": 0,
        "system_selection_sha256": contract["system_selection_sha256"],
        "system_id": contract["system_id"],
        "frozen_combination_commit_sha": contract["frozen_system_commit_sha"],
        "scorer_contract_sha256": contract_sha256,
        "scorer_module_sha256": contract["scorer_module_sha256"],
        "model_bundle_sha256": contract["model_bundle_sha256"],
        "score_entrypoint_sha256": _sha256_file(Path(__file__).resolve()),
        "allowed_arms": list(contract["allowed_arms"]),
        "primary_contrast": dict(contract["primary_contrast"]),
        "signal_receipt_sha256": _sha256_file(signal_receipt_path),
        "model_roster_sha256": _sha256_file(roster_path),
        "runtime_open_path_tokens": evidence["runtime_open_path_tokens"],
        "private_absolute_path_log_sha256": evidence[
            "private_absolute_path_log_sha256"
        ],
        "custody_access_guard_sha256": evidence["custody_access_guard_sha256"],
        "protected_custody_root_sha256": evidence[
            "protected_custody_root_sha256"
        ],
        "custody_open_denied_attempt_count": evidence[
            "custody_open_denied_attempt_count"
        ],
        "subprocess_denied_attempt_count": evidence[
            "subprocess_denied_attempt_count"
        ],
        "audited_process_count": evidence["audited_process_count"],
        "process_evidence": evidence["process_evidence"],
        "segments": score_entries,
        "created_at_utc": datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z"),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.chmod(output_path, 0o600)
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository-root", type=Path, required=True)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--final-freeze-receipt", type=Path, required=True)
    parser.add_argument("--custody-root", type=Path, required=True)
    parser.add_argument("--signal-root", type=Path, required=True)
    parser.add_argument("--score-root", type=Path, required=True)
    parser.add_argument("--signal-receipt", type=Path, required=True)
    parser.add_argument("--roster", type=Path, required=True)
    parser.add_argument("--output-receipt", type=Path, required=True)
    parser.add_argument("--private-absolute-path-log", type=Path, required=True)
    args = parser.parse_args()
    try:
        receipt = run_score_process(
            repository_root=args.repository_root,
            contract_path=args.contract,
            final_freeze_receipt_path=args.final_freeze_receipt,
            custody_root=args.custody_root,
            signal_root=args.signal_root,
            score_root=args.score_root,
            signal_receipt_path=args.signal_receipt,
            roster_path=args.roster,
            output_receipt_path=args.output_receipt,
            private_absolute_path_log=args.private_absolute_path_log,
        )
    except (OSError, ValueError, ScoreEntrypointError) as exc:
        parser.error(str(exc))
    print(
        json.dumps(
            {
                "status": receipt["status"],
                "system_id": receipt["system_id"],
                "record_segment_count": len(receipt["segments"]),
                "audited_process_count": receipt["audited_process_count"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
