#!/usr/bin/env python3
"""Stage 7 EDB custody evaluator.

This is a new, fail-closed evaluator for a future frozen score receipt. It is
not an unlock mechanism and is not invoked during tool preparation. It reads
labels only from custody-side label files, verifies all score/signal/label
receipts, and delegates each segment's official metrics to the shared
Stage 4 ``evaluate_one`` implementation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
import threading
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
from sklearn.metrics import average_precision_score


HERE = Path(__file__).resolve().parent
SUMMARY_SCHEMA = "S7_EDB_CUSTODY_EVALUATION_SUMMARY_V1"
SCORE_RECEIPT_SCHEMA = "S7_EDB_SCORE_RECEIPT_V1"
LABEL_RECEIPT_SCHEMA = "S7_EDB_LABEL_RECEIPT_V2"
SIGNAL_RECEIPT_SCHEMA = "S7_EDB_SIGNAL_EXPORT_RECEIPT_V1"
TOKEN_RE = re.compile(r"EDB-HMAC-SHA256:[0-9a-f]{64}\Z")
EXPECTED_RECORDS = 89
EXPECTED_GROUPS = 78
SEGMENT_LENGTH = 40_000
SEGMENT_COUNT = 45
SAMPLE_RATE_HZ = 250.0
BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 202712100710
COMPUTE_FAILURE_LIMIT = 0.05
STATUS_CATEGORIES = (
    "official_error",
    "undefined_no_positive_events",
    "missing_VUS-PR_row",
    "nonfinite_VUS-PR_value",
    "evaluate_one_exception",
    "score_computation_failure",
)
SENSITIVITY_WINDOWS = (100, 250)
CONTRACT_EXCLUSION_CATEGORIES = {
    "AMBIGUOUS_AUX",
    "AMBIGUOUS_NOTE_EPISODE",
    "AMBIGUOUS_STRUCTURE",
    "EXTREMUM_OUTSIDE_EPISODE",
    "UNPAIRED_ST_START",
    "UNPAIRED_ST_END",
    "UNPAIRED_T_START",
    "UNPAIRED_T_END",
}
PRIMARY_REQUIRED_ARMS = {"B0"}
_WINDOW_PATCH_LOCK = threading.RLock()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _opaque_digest(token: str) -> str:
    if not isinstance(token, str) or not TOKEN_RE.fullmatch(token):
        raise ValueError("invalid opaque record token")
    return token.split(":", 1)[1]


def _safe_relative(root: Path, name: str) -> Path:
    candidate = Path(name)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise ValueError("receipt contains an unsafe path")
    path = (root / candidate).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("receipt path escapes its input directory")
    return path


def _read_npy(path: Path, expected_sha256: str) -> np.ndarray:
    if not path.is_file() or sha256_file(path) != expected_sha256:
        raise ValueError("receipt file is absent or its hash differs")
    values = np.load(path, allow_pickle=False)
    if values.ndim != 1:
        raise ValueError("custody arrays must be one-dimensional")
    return values


def _read_roster(path: Path, *, require_production: bool) -> dict[str, str]:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    required_fields = {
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
    if not rows or set(rows[0]) != required_fields:
        raise ValueError("model roster schema is invalid")
    groups: dict[str, str] = {}
    for row in rows:
        record = row["record_token"]
        group = row["subject_group_token"]
        _opaque_digest(record)
        _opaque_digest(group)
        if record in groups or row["metadata_qualified"] != "True":
            raise ValueError("roster has duplicate or non-qualified records")
        if (
            row["signal_index"] != "0"
            or float(row["sampling_hz"]) != SAMPLE_RATE_HZ
            or int(row["record_length_samples"]) != SEGMENT_LENGTH * SEGMENT_COUNT
            or int(row["segment_length_samples"]) != SEGMENT_LENGTH
            or int(row["segment_count"]) != SEGMENT_COUNT
            or row["selection_lineage_status"] != "UNKNOWN"
            or row["historical_development_exposure"] not in {"UNKNOWN", "EXPOSED"}
        ):
            raise ValueError("roster metadata contract is invalid")
        groups[record] = group
    if require_production and (
        len(rows) != EXPECTED_RECORDS or len(set(groups.values())) != EXPECTED_GROUPS
    ):
        raise ValueError("production roster must bind 89 records and 78 metadata groups")
    return groups


def _receipt_entries(
    receipt: Mapping[str, Any],
    *,
    schema: str,
    list_key: str,
) -> dict[tuple[str, int], Mapping[str, Any]]:
    if receipt.get("schema_version") != schema:
        raise ValueError(f"unsupported {schema} receipt")
    entries = receipt.get(list_key)
    if not isinstance(entries, list):
        raise ValueError(f"receipt has no {list_key} list")
    out: dict[tuple[str, int], Mapping[str, Any]] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("malformed receipt entry")
        token = entry.get("record_token")
        _opaque_digest(token)
        segment = entry.get("segment_index")
        if not isinstance(segment, int) or isinstance(segment, bool):
            raise ValueError("invalid segment index")
        key = (token, segment)
        if key in out:
            raise ValueError("duplicate record/segment receipt entry")
        out[key] = entry
    return out


def _load_receipt(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("receipt root must be an object")
    return value


def _validate_keyset(
    entries: Mapping[tuple[str, int], Mapping[str, Any]],
    record_tokens: Iterable[str],
    *,
    segment_count: int,
) -> None:
    expected = {
        (token, segment)
        for token in record_tokens
        for segment in range(segment_count)
    }
    if set(entries) != expected:
        raise ValueError("receipts do not cover the complete roster/segment grid")


def _label_dispositions(
    receipt: Mapping[str, Any],
    record_tokens: Iterable[str],
    *,
    segment_count: int,
) -> tuple[dict[str, Mapping[str, Any]], set[str]]:
    rows = receipt.get("record_dispositions")
    if not isinstance(rows, list):
        raise ValueError("label receipt has no record_dispositions list")
    by_token: dict[str, Mapping[str, Any]] = {}
    included: set[str] = set()
    expected_tokens = set(record_tokens)
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("malformed label record disposition")
        token = row.get("record_token")
        _opaque_digest(token)
        if token in by_token:
            raise ValueError("duplicate label record disposition")
        if row.get("disposition") == "INCLUDE":
            if row.get("reason_category") is not None or row.get("reason_categories") != []:
                raise ValueError("INCLUDE disposition contains an exclusion reason")
            included.add(token)
        elif row.get("disposition") == "CONTRACT_EXCLUDED":
            categories = row.get("reason_categories")
            if (
                row.get("reason_category") not in CONTRACT_EXCLUSION_CATEGORIES
                or not isinstance(categories, list)
                or not categories
                or any(category not in CONTRACT_EXCLUSION_CATEGORIES for category in categories)
                or row.get("reason_category") not in categories
            ):
                raise ValueError("contract exclusion must have a named parser category")
        else:
            raise ValueError("unknown label record disposition")
        provenance = row.get("parser_provenance")
        if not isinstance(provenance, dict) or provenance.get("parser") != (
            "edb_annotation_core.parse_record"
        ):
            raise ValueError("label disposition lacks frozen parser provenance")
        for key in ("codebook_sha256", "annotation_core_sha256", "converter_sha256"):
            if not isinstance(provenance.get(key), str) or not re.fullmatch(
                r"[0-9a-f]{64}", provenance[key]
            ):
                raise ValueError("label parser provenance hash is invalid")
        by_token[token] = row
    if set(by_token) != expected_tokens:
        raise ValueError("label dispositions do not cover the complete metadata roster")
    if receipt.get("metadata_qualified_records") != len(expected_tokens):
        raise ValueError("label receipt metadata record count is inconsistent")
    if receipt.get("included_records") != len(included):
        raise ValueError("label receipt INCLUDE count is inconsistent")
    if receipt.get("contract_excluded_records") != len(expected_tokens) - len(included):
        raise ValueError("label receipt exclusion count is inconsistent")
    return by_token, included


def _events(label: np.ndarray) -> list[tuple[int, int]]:
    padded = np.r_[False, label.astype(bool), False]
    edges = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    return list(zip(starts.tolist(), ends.tolist(), strict=True))


def _candidate_budget_event_recall(
    label: np.ndarray,
    score: np.ndarray,
    fraction: float,
) -> float | None:
    events = _events(label)
    if not events:
        return None
    count = max(1, int(math.ceil(len(score) * fraction)))
    selected = np.zeros(len(score), dtype=bool)
    selected[np.argpartition(score, -count)[-count:]] = True
    return float(
        sum(bool(np.any(selected[start:end])) for start, end in events) / len(events)
    )


def _load_arm_scores(
    *,
    entry: Mapping[str, Any],
    allowed_arms: Sequence[str],
    score_root: Path,
) -> dict[str, np.ndarray]:
    arm_files = entry.get("scores")
    failed_arms = entry.get("failed_arms", [])
    if (
        not isinstance(arm_files, dict)
        or not isinstance(failed_arms, list)
        or len(failed_arms) != len(set(failed_arms))
        or any(arm not in allowed_arms for arm in failed_arms)
        or set(arm_files) & set(failed_arms)
        or set(arm_files) | set(failed_arms) != set(allowed_arms)
    ):
        raise ValueError("score entry contains an unlisted or missing arm")
    loaded: dict[str, np.ndarray] = {}
    for arm in arm_files:
        descriptor = arm_files[arm]
        if not isinstance(descriptor, dict) or set(descriptor) != {"path", "sha256"}:
            raise ValueError("malformed score-file descriptor")
        path = _safe_relative(score_root, str(descriptor["path"]))
        values = _read_npy(path, str(descriptor["sha256"]))
        if len(values) != SEGMENT_LENGTH:
            raise ValueError("score segment has the wrong length")
        values = np.asarray(values, dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError("score segment contains non-finite values")
        loaded[arm] = values
    return loaded


def _invoke_evaluate_one(
    *,
    harness_dir: Path,
    row: Mapping[str, Any],
    label: np.ndarray,
    raw_signal: np.ndarray,
    scores: Mapping[str, np.ndarray],
    window_length: int,
    evaluate_one: Callable[..., list[dict[str, Any]]] | None,
) -> list[dict[str, Any]]:
    if not 1 <= window_length <= SEGMENT_LENGTH:
        raise ValueError("receipt window length is outside the segment")
    if evaluate_one is None:
        resolved_harness = str(harness_dir.resolve())
        if resolved_harness not in sys.path:
            sys.path.insert(0, resolved_harness)
        import s4_metrics

        from TSB_AD.utils import slidingWindows
        harness_row = (
            SimpleNamespace(**row) if isinstance(row, Mapping) else row
        )

        # evaluate_one imports find_length_rank at call time. Bind it to the
        # already-frozen receipt value, then restore the process-global symbol.
        with _WINDOW_PATCH_LOCK:
            original = slidingWindows.find_length_rank

            def from_receipt(_raw_x: Any, rank: int = 1) -> int:
                return int(window_length)

            slidingWindows.find_length_rank = from_receipt
            try:
                return s4_metrics.evaluate_one(
                    harness_row,
                    label,
                    raw_signal,
                    dict(scores),
                )
            finally:
                slidingWindows.find_length_rank = original
    return evaluate_one(row, label, raw_signal, dict(scores))


def _arm_result(rows: Sequence[Mapping[str, Any]], arm: str) -> tuple[str, float | None]:
    arm_rows = [row for row in rows if row.get("method") == arm]
    if any(row.get("metric") == "official_error" for row in arm_rows):
        return "official_error", None
    if any(
        row.get("metric") == "official_vus_pr_status"
        and row.get("value") == "undefined_no_positive_events"
        for row in arm_rows
    ):
        return "undefined_no_positive_events", None
    vus_rows = [
        row
        for row in arm_rows
        if row.get("metric") == "VUS-PR"
        and row.get("scope") == "whole_series"
    ]
    if not vus_rows:
        return "missing_VUS-PR_row", None
    try:
        value = float(vus_rows[0].get("value"))
    except (TypeError, ValueError):
        return "nonfinite_VUS-PR_value", None
    if not math.isfinite(value):
        return "nonfinite_VUS-PR_value", None
    return "ok", value


def _decision(
    *,
    effective_groups: int,
    contrast: float | None,
    ci: tuple[float, float] | None,
) -> str:
    if effective_groups < 30:
        return "INSUFFICIENT_UNITS"
    if contrast is None or ci is None:
        return "TRANSFER_UNDEFINED"
    lower, upper = ci
    if lower > 0:
        result = "TRANSFER_SUPPORTED" if contrast >= 0.02 else "TRANSFER_POSITIVE_SMALL"
    elif upper < 0:
        result = "TRANSFER_HARMFUL"
    else:
        result = "TRANSFER_NO_GAIN"
    return f"EXPLORATORY_{result}" if effective_groups < 40 else result


def evaluate_score_receipt(
    *,
    score_receipt: Mapping[str, Any],
    signal_receipt: Mapping[str, Any],
    label_receipt: Mapping[str, Any],
    roster_groups: Mapping[str, str],
    score_root: Path,
    signal_root: Path,
    label_root: Path,
    harness_dir: Path,
    evaluate_one: Callable[..., list[dict[str, Any]]] | None = None,
    expected_segment_count: int = SEGMENT_COUNT,
) -> dict[str, Any]:
    """Evaluate a receipt bundle using record dispositions and paired contrasts.

    This function is a metric helper, not the release/unseal entry point. The
    Stage 7 orchestrator is the only production route to label receipts.
    """
    if score_receipt.get("schema_version") != SCORE_RECEIPT_SCHEMA:
        raise ValueError("unsupported score receipt")
    if score_receipt.get("status") != "FROZEN":
        raise ValueError("score receipt is not frozen")
    if label_receipt.get("status") != "COMPLETE":
        raise ValueError("label disposition receipt is not complete")
    if score_receipt.get("signal_index") != 0:
        raise ValueError("score receipt must bind signal zero")
    allowed_arms = score_receipt.get("allowed_arms")
    if (
        not isinstance(allowed_arms, list)
        or not allowed_arms
        or any(not isinstance(arm, str) or not arm for arm in allowed_arms)
        or len(allowed_arms) != len(set(allowed_arms))
    ):
        raise ValueError("score receipt arm allowlist is invalid")
    contrast_spec = score_receipt.get("primary_contrast")
    if not isinstance(contrast_spec, dict) or set(contrast_spec) != {
        "reference_arm",
        "contrast_arm",
    }:
        raise ValueError("primary contrast is malformed")
    reference_arm = contrast_spec["reference_arm"]
    contrast_arm = contrast_spec["contrast_arm"]
    if (
        reference_arm not in allowed_arms
        or contrast_arm not in allowed_arms
        or reference_arm != "B0"
        or contrast_arm == reference_arm
    ):
        raise ValueError("primary contrast must use the listed non-B0 arm against B0")

    score_entries = score_receipt.get("segments")
    if not isinstance(score_entries, list):
        raise ValueError("score receipt has no segment list")
    score_map: dict[tuple[str, int], Mapping[str, Any]] = {}
    for entry in score_entries:
        if not isinstance(entry, dict):
            raise ValueError("malformed score receipt segment")
        token = entry.get("record_token")
        _opaque_digest(token)
        segment = entry.get("segment_index")
        if not isinstance(segment, int) or isinstance(segment, bool):
            raise ValueError("invalid score segment index")
        key = (token, segment)
        if key in score_map:
            raise ValueError("duplicate score segment")
        base_fields = {
            "record_token",
            "segment_index",
            "window_length",
            "source_segment_sha256",
            "scores",
        }
        if frozenset(entry) not in {
            frozenset(base_fields),
            frozenset(base_fields | {"failed_arms"}),
        }:
            raise ValueError("score entry has unexpected fields")
        score_map[key] = entry
    signal_map = _receipt_entries(
        signal_receipt,
        schema=SIGNAL_RECEIPT_SCHEMA,
        list_key="export_directory_files",
    )
    label_map = _receipt_entries(
        label_receipt,
        schema=LABEL_RECEIPT_SCHEMA,
        list_key="label_files",
    )
    record_tokens = tuple(roster_groups)
    _validate_keyset(score_map, record_tokens, segment_count=expected_segment_count)
    _validate_keyset(signal_map, record_tokens, segment_count=expected_segment_count)
    dispositions, included_tokens = _label_dispositions(
        label_receipt,
        record_tokens,
        segment_count=expected_segment_count,
    )
    _validate_keyset(
        label_map,
        included_tokens,
        segment_count=expected_segment_count,
    )
    excluded_tokens = set(record_tokens) - included_tokens
    if any(token in {key[0] for key in label_map} for token in excluded_tokens):
        raise ValueError("CONTRACT_EXCLUDED record unexpectedly has label files")

    counters = {
        arm: Counter({category: 0 for category in STATUS_CATEGORIES})
        for arm in allowed_arms
    }
    window_counters = {
        window: {
            arm: Counter({category: 0 for category in STATUS_CATEGORIES})
            for arm in allowed_arms
        }
        for window in SENSITIVITY_WINDOWS
    }
    segment_metrics: dict[
        str, dict[int, dict[str, dict[str, tuple[str, float | None]]]]
    ] = defaultdict(dict)
    segment_labels: dict[str, dict[int, np.ndarray]] = defaultdict(dict)
    segment_arm_scores: dict[str, dict[int, dict[str, np.ndarray]]] = defaultdict(dict)
    definable_segments = 0
    single_class_segments = 0
    all_normal_segments = 0
    all_abnormal_segments = 0
    receipt_windows: list[int] = []
    exclusion_reasons = Counter()
    group_excluded_records = Counter()
    boundary_split_events = 0
    total_positive_points = 0
    total_included_points = 0
    group_positive_points = Counter()
    group_included_points = Counter()
    group_included_records = Counter()
    group_definable_segments = Counter()
    included_record_count = len(included_tokens)

    for token in excluded_tokens:
        reason = dispositions[token]["reason_category"]
        exclusion_reasons[str(reason)] += 1
        group_excluded_records[roster_groups[token]] += 1

    for token in record_tokens:
        if token not in included_tokens:
            continue
        group_included_records[roster_groups[token]] += 1
        record_label_parts: list[np.ndarray] = []
        for segment in range(expected_segment_count):
            key = (token, segment)
            score_entry = score_map[key]
            signal_entry = signal_map[key]
            label_entry = label_map[key]
            if score_entry["source_segment_sha256"] != signal_entry.get("sha256"):
                raise ValueError("score receipt does not bind to exported signal segment")
            raw_signal = _read_npy(
                _safe_relative(signal_root, str(signal_entry.get("path"))),
                str(signal_entry.get("sha256")),
            )
            label = _read_npy(
                _safe_relative(label_root, str(label_entry.get("path"))),
                str(label_entry.get("sha256")),
            )
            if (
                len(raw_signal) != SEGMENT_LENGTH
                or len(label) != SEGMENT_LENGTH
                or not np.isfinite(raw_signal).all()
                or not np.isin(label, (0, 1)).all()
            ):
                raise ValueError("signal or label segment violates the frozen contract")
            label = np.asarray(label, dtype=np.uint8)
            raw_signal = np.asarray(raw_signal)
            record_label_parts.append(label)
            total_positive_points += int(np.count_nonzero(label))
            total_included_points += len(label)
            group_positive_points[roster_groups[token]] += int(np.count_nonzero(label))
            group_included_points[roster_groups[token]] += len(label)
            is_definable = bool(np.any(label) and np.any(label == 0))
            if not is_definable:
                single_class_segments += 1
                if np.any(label):
                    all_abnormal_segments += 1
                else:
                    all_normal_segments += 1
            else:
                definable_segments += 1
                group_definable_segments[roster_groups[token]] += 1
                segment_labels[token][segment] = label

            scores = _load_arm_scores(
                entry=score_entry,
                allowed_arms=allowed_arms,
                score_root=score_root,
            )
            receipt_window = int(score_entry["window_length"])
            if not 1 <= receipt_window <= SEGMENT_LENGTH:
                raise ValueError("receipt window length is outside the segment")
            receipt_windows.append(receipt_window)
            segment_arm_scores[token][segment] = scores
            if not is_definable:
                continue

            row = {
                "id": f"synthetic-custody-segment-{segment}",
                "dataset": "European-ST-T",
                "family": "EDB",
                "train_end": 0,
            }
            windows = [("receipt", receipt_window)] + [
                (f"sw_{window}", window) for window in SENSITIVITY_WINDOWS
            ]
            segment_metrics[token][segment] = {}
            for window_name, window_length in windows:
                try:
                    metric_rows = _invoke_evaluate_one(
                        harness_dir=harness_dir,
                        row=row,
                        label=label,
                        raw_signal=raw_signal,
                        scores=scores,
                        window_length=window_length,
                        evaluate_one=evaluate_one,
                    )
                except Exception:
                    failed_arms = set(score_entry.get("failed_arms", []))
                    results = {
                        arm: (
                            ("score_computation_failure", None)
                            if arm in failed_arms
                            else ("evaluate_one_exception", None)
                        )
                        for arm in allowed_arms
                    }
                else:
                    failed_arms = set(score_entry.get("failed_arms", []))
                    results = {
                        arm: (
                            ("score_computation_failure", None)
                            if arm in failed_arms
                            else _arm_result(metric_rows, arm)
                        )
                        for arm in allowed_arms
                    }
                segment_metrics[token][segment][window_name] = results
                for arm, (status, value) in results.items():
                    if status != "ok":
                        if window_name == "receipt":
                            if status in counters[arm]:
                                counters[arm][status] += 1

        full_label = np.concatenate(record_label_parts)
        if len(full_label) != SEGMENT_LENGTH * expected_segment_count:
            raise ValueError("included record label length is inconsistent")
        boundary_split_events += sum(
            start // SEGMENT_LENGTH != (end - 1) // SEGMENT_LENGTH
            for start, end in _events(full_label)
        )

    definable_keys = {
        (token, segment)
        for token, segments in segment_labels.items()
        for segment in segments
    }
    failed_by_arm = {
        arm: sum(
            segment_metrics[token][segment]["receipt"][arm][0] != "ok"
            for token, segment in definable_keys
        )
        for arm in allowed_arms
    }
    failure_fractions = {
        arm: float(failed_by_arm[arm] / definable_segments) if definable_segments else 0.0
        for arm in allowed_arms
    }
    primary_failed_union = sum(
        any(
            segment_metrics[token][segment]["receipt"][arm][0] != "ok"
            for arm in (reference_arm, contrast_arm)
        )
        for token, segment in definable_keys
    )
    primary_failed_union_fraction = (
        float(primary_failed_union / definable_segments) if definable_segments else 0.0
    )
    blocked_compute = primary_failed_union_fraction > COMPUTE_FAILURE_LIMIT

    def pair_summary(arm: str) -> dict[str, Any]:
        per_record: dict[str, dict[str, Any]] = {}
        for token in included_tokens:
            differences: list[float] = []
            ref_values: list[float] = []
            arm_values: list[float] = []
            for segment in segment_labels.get(token, {}):
                result_map = segment_metrics[token][segment]["receipt"]
                if result_map[reference_arm][0] == "ok" and result_map[arm][0] == "ok":
                    ref_value = float(result_map[reference_arm][1])
                    arm_value = float(result_map[arm][1])
                    ref_values.append(ref_value)
                    arm_values.append(arm_value)
                    differences.append(arm_value - ref_value)
            if differences:
                per_record[token] = {
                    "difference": float(np.mean(differences)),
                    "reference": float(np.mean(ref_values)),
                    "contrast": float(np.mean(arm_values)),
                    "common_segments": len(differences),
                }
        grouped: dict[str, list[tuple[str, Mapping[str, Any]]]] = defaultdict(list)
        for token, values in per_record.items():
            grouped[roster_groups[token]].append((token, values))
        group_rows: dict[str, dict[str, Any]] = {}
        for group, members in grouped.items():
            group_rows[group] = {
                "mean_difference": float(np.mean([row["difference"] for _, row in members])),
                "mean_reference_vus_pr": float(np.mean([row["reference"] for _, row in members])),
                "mean_contrast_vus_pr": float(np.mean([row["contrast"] for _, row in members])),
                "included_records_with_common_scores": len(members),
                "included_records": int(group_included_records[group]),
                "definable_segments": int(group_definable_segments[group]),
                "common_definable_segment_count": int(
                    sum(row["common_segments"] for _, row in members)
                ),
                "positive_rate": (
                    float(
                        group_positive_points[group]
                        / group_included_points[group]
                    )
                    if group_included_points[group]
                    else None
                ),
                "contract_excluded_records": int(group_excluded_records[group]),
            }
        return {
            "per_record": per_record,
            "groups": group_rows,
            "effective_groups": len(group_rows),
            "mean_difference": (
                float(np.mean([row["mean_difference"] for row in group_rows.values()]))
                if group_rows
                else None
            ),
            "mean_reference": (
                float(np.mean([row["mean_reference_vus_pr"] for row in group_rows.values()]))
                if group_rows
                else None
            ),
            "mean_contrast": (
                float(np.mean([row["mean_contrast_vus_pr"] for row in group_rows.values()]))
                if group_rows
                else None
            ),
            "common_segments": int(
                sum(row["common_segments"] for row in per_record.values())
            ),
        }

    primary_pair = pair_summary(contrast_arm)
    effective_groups = primary_pair["effective_groups"]
    contrast = primary_pair["mean_difference"]
    arm_group_means = {
        reference_arm: primary_pair["mean_reference"],
        contrast_arm: primary_pair["mean_contrast"],
    }
    leave_one_out = {}
    for arm in allowed_arms:
        if arm in {reference_arm, contrast_arm}:
            continue
        paired = pair_summary(arm)
        leave_one_out[arm] = {
            "reference_arm": reference_arm,
            "contrast_arm": arm,
            "effective_subject_groups": paired["effective_groups"],
            "common_successful_definable_segments": paired["common_segments"],
            "mean_difference_vs_B0": paired["mean_difference"],
            "computation_failure_counts_by_arm": {
                pair_arm: int(failed_by_arm[pair_arm])
                for pair_arm in (reference_arm, arm)
            },
        }

    per_segment_metric_summaries: dict[str, dict[str, Any]] = {}
    for arm in allowed_arms:
        ap_by_record: dict[str, list[float]] = defaultdict(list)
        candidate_by_record: dict[str, dict[str, list[float]]] = defaultdict(
            lambda: {"1%": [], "5%": []}
        )
        for token, segment in definable_keys:
            label = segment_labels[token][segment]
            score = segment_arm_scores[token][segment].get(arm)
            if score is None:
                continue
            ap_by_record[token].append(
                float(average_precision_score(label, score))
            )
            for key, fraction in (("1%", 0.01), ("5%", 0.05)):
                value = _candidate_budget_event_recall(label, score, fraction)
                if value is not None:
                    candidate_by_record[token][key].append(value)
        ap_values = [float(np.mean(values)) for values in ap_by_record.values() if values]
        candidate_recall = {
            key: [
                float(np.mean(record_values[key]))
                for record_values in candidate_by_record.values()
                if record_values[key]
            ]
            for key in ("1%", "5%")
        }
        lab_vus_rows = [
            segment_metrics[token][segment]["sw_100"][arm][1]
            for token, segment in definable_keys
            if segment_metrics[token][segment]["sw_100"][arm][0] == "ok"
        ]
        per_segment_metric_summaries[arm] = {
            "mean_average_precision": float(np.mean(ap_values)) if ap_values else None,
            "lab_vus_pr_sw_100": (
                float(np.mean(lab_vus_rows)) if lab_vus_rows else None
            ),
            "candidate_budget_event_recall": {
                key: float(np.mean(values)) if values else None
                for key, values in candidate_recall.items()
            },
            "candidate_budget_defined_segment_count": {
                key: sum(
                    len(record_values[key])
                    for record_values in candidate_by_record.values()
                )
                for key in ("1%", "5%")
            },
        }

    sensitivity_summaries = {}
    for window in SENSITIVITY_WINDOWS:
        window_name = f"sw_{window}"
        window_pair_values: dict[str, list[float]] = defaultdict(list)
        per_record: dict[str, list[float]] = defaultdict(list)
        for token, segment in definable_keys:
            results = segment_metrics[token][segment][window_name]
            for arm in (reference_arm, contrast_arm):
                if results[arm][0] != "ok":
                    window_counters[window][arm][results[arm][0]] += 1
            if results[reference_arm][0] == "ok" and results[contrast_arm][0] == "ok":
                delta = float(results[contrast_arm][1]) - float(results[reference_arm][1])
                per_record[token].append(delta)
        grouped_window: dict[str, list[float]] = defaultdict(list)
        for token, values in per_record.items():
            if values:
                grouped_window[roster_groups[token]].append(float(np.mean(values)))
        for group, values in grouped_window.items():
            window_pair_values[group].append(float(np.mean(values)))
        sensitivity_summaries[str(window)] = {
            "effective_subject_groups": len(window_pair_values),
            "mean_paired_difference_vs_B0": (
                float(np.mean([values[0] for values in window_pair_values.values()]))
                if window_pair_values
                else None
            ),
            "common_successful_definable_segments": sum(
                len(values) for values in per_record.values()
            ),
            "computation_failure_counts_by_arm": {
                arm: {
                    category: int(window_counters[window][arm][category])
                    for category in STATUS_CATEGORIES
                }
                for arm in (reference_arm, contrast_arm)
            },
        }

    # Failures do not remove the primary segment set for these preregistered
    # sensitivity analyses: failed pair differences are imputed as 0 or -1.
    failure_sensitivity: dict[str, float | None] = {}
    for label_name, failed_difference in (("failed_as_zero", 0.0), ("failed_worst_case", -1.0)):
        record_differences: dict[str, list[float]] = defaultdict(list)
        for token, segment in definable_keys:
            result_map = segment_metrics[token][segment]["receipt"]
            if (
                result_map[reference_arm][0] == "ok"
                and result_map[contrast_arm][0] == "ok"
            ):
                delta = float(result_map[contrast_arm][1]) - float(
                    result_map[reference_arm][1]
                )
            else:
                delta = failed_difference
            record_differences[token].append(delta)
        group_differences: dict[str, list[float]] = defaultdict(list)
        for token, values in record_differences.items():
            group_differences[roster_groups[token]].append(float(np.mean(values)))
        group_means = [
            float(np.mean(values)) for values in group_differences.values()
        ]
        failure_sensitivity[label_name] = (
            float(np.mean(group_means)) if group_means else None
        )

    ci: tuple[float, float] | None = None
    if effective_groups >= 30:
        group_differences = np.asarray(
            [row["mean_difference"] for row in primary_pair["groups"].values()],
            dtype=np.float64,
        )
        generator = np.random.default_rng(BOOTSTRAP_SEED)
        indices = generator.integers(
            0, len(group_differences), size=(BOOTSTRAP_DRAWS, len(group_differences))
        )
        bootstrap_means = group_differences[indices].mean(axis=1)
        ci = (
            float(np.quantile(bootstrap_means, 0.025)),
            float(np.quantile(bootstrap_means, 0.975)),
        )
    decision = (
        "TRANSFER_BLOCKED_COMPUTE"
        if blocked_compute
        else _decision(
            effective_groups=effective_groups,
            contrast=contrast,
            ci=ci,
        )
    )
    positive_rate = (
        float(total_positive_points / total_included_points)
        if total_included_points
        else None
    )
    group_difference_rows = []
    for group, values in sorted(primary_pair["groups"].items()):
        group_difference_rows.append(
            {
                "subject_group_token": group,
                **values,
            }
        )
    return {
        "schema_version": SUMMARY_SCHEMA,
        "evaluation_status": decision,
        "metadata_qualified_records": len(roster_groups),
        "metadata_qualified_subject_groups": len(set(roster_groups.values())),
        "included_records": included_record_count,
        "contract_excluded_records": len(excluded_tokens),
        "contract_exclusion_counts_by_reason": dict(sorted(exclusion_reasons.items())),
        "allowed_arm_count": len(allowed_arms),
        "score_segment_count": len(score_map),
        "label_segment_count": len(label_map),
        "evaluate_one_calls_including_test_only_metrics": (
            definable_segments * (1 + len(SENSITIVITY_WINDOWS))
        ),
        "definable_segment_count": definable_segments,
        "single_class_segment_count": single_class_segments,
        "all_normal_segment_count": all_normal_segments,
        "all_abnormal_segment_count": all_abnormal_segments,
        "boundary_split_event_count": int(boundary_split_events),
        "positive_point_fraction_over_included_records": positive_rate,
        "computation_failure_counts_by_arm": {
            arm: {category: int(counters[arm][category]) for category in STATUS_CATEGORIES}
            for arm in allowed_arms
        },
        "computation_failure_fraction_by_arm": failure_fractions,
        "computation_failure_limit": COMPUTE_FAILURE_LIMIT,
        "primary_failed_segment_union_count": int(primary_failed_union),
        "primary_failed_segment_union_fraction": primary_failed_union_fraction,
        "primary_failed_segment_union_limit": COMPUTE_FAILURE_LIMIT,
        "computation_gate_passed": not blocked_compute,
        "records_with_defined_scores": len(primary_pair["per_record"]),
        "effective_subject_groups": effective_groups,
        "group_equal_mean_vus_pr_by_arm": arm_group_means,
        "group_level_primary_differences": group_difference_rows,
        "leave_one_out_vs_B0": leave_one_out,
        "failure_sensitivity_mean_group_difference": failure_sensitivity,
        "descriptive_metrics_by_arm": per_segment_metric_summaries,
        "median_receipt_window_length": (
            float(np.median(receipt_windows)) if receipt_windows else None
        ),
        "receipt_window_125_fraction": (
            float(sum(window == 125 for window in receipt_windows) / len(receipt_windows))
            if receipt_windows
            else None
        ),
        "fixed_window_sensitivity": sensitivity_summaries,
        "primary_contrast": {
            "reference_arm": reference_arm,
            "contrast_arm": contrast_arm,
            "mean_difference": contrast,
            "common_successful_definable_segments": primary_pair["common_segments"],
            "common_successful_failure_fraction": (
                float(
                    (definable_segments - primary_pair["common_segments"])
                    / definable_segments
                )
                if definable_segments
                else 0.0
            ),
            "bootstrap_ci_95": list(ci) if ci is not None else None,
            "bootstrap_draws": BOOTSTRAP_DRAWS,
            "bootstrap_seed": BOOTSTRAP_SEED,
        },
    }


def evaluate_from_custody(
    *,
    score_receipt_path: Path,
    signal_receipt_path: Path,
    label_receipt_path: Path,
    roster_path: Path,
    score_root: Path,
    signal_root: Path,
    label_root: Path,
    harness_dir: Path,
    output_path: Path | None = None,
    evaluate_one: Callable[..., list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    roster_groups = _read_roster(roster_path, require_production=True)
    score_receipt = _load_receipt(score_receipt_path)
    signal_receipt = _load_receipt(signal_receipt_path)
    label_receipt = _load_receipt(label_receipt_path)
    if signal_receipt.get("status") != "COMPLETE":
        raise ValueError("signal export receipt is not complete")
    if label_receipt.get("status") != "COMPLETE":
        raise ValueError("label receipt is not complete")
    result = evaluate_score_receipt(
        score_receipt=score_receipt,
        signal_receipt=signal_receipt,
        label_receipt=label_receipt,
        roster_groups=roster_groups,
        score_root=score_root,
        signal_root=signal_root,
        label_root=label_root,
        harness_dir=harness_dir,
    )
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.error(
        "direct evaluator execution is disabled; use "
        "s7_edb_unseal_orchestrator.py after all pre-label gates pass"
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
