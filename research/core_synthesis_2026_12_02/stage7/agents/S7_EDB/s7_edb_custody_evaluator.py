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


HERE = Path(__file__).resolve().parent
SUMMARY_SCHEMA = "S7_EDB_CUSTODY_EVALUATION_SUMMARY_V1"
SCORE_RECEIPT_SCHEMA = "S7_EDB_SCORE_RECEIPT_V1"
LABEL_RECEIPT_SCHEMA = "S7_EDB_LABEL_RECEIPT_V1"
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
)
SENSITIVITY_WINDOWS = (100, 250)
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


def _load_arm_scores(
    *,
    entry: Mapping[str, Any],
    allowed_arms: Sequence[str],
    score_root: Path,
) -> dict[str, np.ndarray]:
    arm_files = entry.get("scores")
    if not isinstance(arm_files, dict) or set(arm_files) != set(allowed_arms):
        raise ValueError("score entry contains an unlisted or missing arm")
    loaded: dict[str, np.ndarray] = {}
    for arm in allowed_arms:
        descriptor = arm_files[arm]
        if not isinstance(descriptor, dict) or set(descriptor) != {"path", "sha256"}:
            raise ValueError("malformed score-file descriptor")
        path = _safe_relative(score_root, str(descriptor["path"]))
        values = _read_npy(path, str(descriptor["sha256"]))
        if len(values) != SEGMENT_LENGTH:
            raise ValueError("score segment has the wrong length")
        loaded[arm] = np.asarray(values, dtype=np.float64)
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
    """Evaluate a complete custody bundle and return aggregate-only results."""
    if score_receipt.get("schema_version") != SCORE_RECEIPT_SCHEMA:
        raise ValueError("unsupported score receipt")
    if score_receipt.get("status") != "FROZEN":
        raise ValueError("score receipt is not frozen")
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
        if set(entry) != {
            "record_token",
            "segment_index",
            "window_length",
            "source_segment_sha256",
            "scores",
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
    _validate_keyset(label_map, record_tokens, segment_count=expected_segment_count)

    counters = {
        arm: Counter({category: 0 for category in STATUS_CATEGORIES})
        for arm in allowed_arms
    }
    sensitivity_counters = {
        window: {
            arm: Counter({category: 0 for category in STATUS_CATEGORIES})
            for arm in allowed_arms
        }
        for window in SENSITIVITY_WINDOWS
    }
    window_scores: dict[
        str, dict[str, dict[int, dict[str, float]]]
    ] = {
        "receipt": defaultdict(dict),
        **{f"sw_{window}": defaultdict(dict) for window in SENSITIVITY_WINDOWS},
    }
    failure_pairs: Counter[str] = Counter()
    definable_segments = 0
    single_class_segments = 0
    receipt_windows: list[int] = []
    for token in record_tokens:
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
            is_definable = bool(np.any(label) and np.any(label == 0))
            if not is_definable:
                single_class_segments += 1
            else:
                definable_segments += 1

            scores = _load_arm_scores(
                entry=score_entry,
                allowed_arms=allowed_arms,
                score_root=score_root,
            )
            receipt_window = int(score_entry["window_length"])
            if not 1 <= receipt_window <= SEGMENT_LENGTH:
                raise ValueError("receipt window length is outside the segment")
            receipt_windows.append(receipt_window)
            row = {
                "id": f"synthetic-custody-segment-{segment}",
                "dataset": "European-ST-T",
                "family": "EDB",
                "train_end": 0,
            }
            windows = [("receipt", receipt_window)] + [
                (f"sw_{window}", window) for window in SENSITIVITY_WINDOWS
            ]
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
                    results = {
                        arm: ("evaluate_one_exception", None) for arm in allowed_arms
                    }
                else:
                    results = {
                        arm: _arm_result(metric_rows, arm) for arm in allowed_arms
                    }

                segment_values: dict[str, float] = {}
                any_failed = False
                for arm, (status, value) in results.items():
                    if status != "ok":
                        any_failed = True
                        if window_name == "receipt":
                            if status in counters[arm]:
                                counters[arm][status] += 1
                            if is_definable:
                                failure_pairs[arm] += 1
                        else:
                            window = int(window_name.removeprefix("sw_"))
                            if status in sensitivity_counters[window][arm]:
                                sensitivity_counters[window][arm][status] += 1
                    elif value is not None:
                        segment_values[arm] = value
                if (
                    is_definable
                    and not any_failed
                    and len(segment_values) == len(allowed_arms)
                ):
                    window_scores[window_name][token][segment] = segment_values

    def aggregate_window(
        scores_by_record: Mapping[str, Mapping[int, Mapping[str, float]]],
    ) -> tuple[dict[str, dict[str, float]], dict[str, float | None], int, int]:
        record_arm_scores = {}
        for token, segment_map in scores_by_record.items():
            if segment_map:
                record_arm_scores[token] = {
                    arm: float(
                        np.mean([entry[arm] for entry in segment_map.values()])
                    )
                    for arm in allowed_arms
                }
        grouped: dict[str, dict[str, list[float]]] = defaultdict(
            lambda: {arm: [] for arm in allowed_arms}
        )
        for token, arm_values in record_arm_scores.items():
            group = roster_groups[token]
            for arm in allowed_arms:
                grouped[group][arm].append(arm_values[arm])
        group_values = {
            group: {
                arm: float(np.mean(values))
                for arm, values in arms.items()
                if values
            }
            for group, arms in grouped.items()
        }
        group_values = {
            group: values
            for group, values in group_values.items()
            if set(values) == set(allowed_arms)
        }
        means = {
            arm: (
                float(np.mean([values[arm] for values in group_values.values()]))
                if group_values
                else None
            )
            for arm in allowed_arms
        }
        return record_arm_scores, group_values, len(group_values), len(record_arm_scores)

    record_scores, group_scores, effective_groups, _ = aggregate_window(
        window_scores["receipt"]
    )
    sensitivity_summaries = {}
    for window in SENSITIVITY_WINDOWS:
        _, sensitivity_group_scores, sensitivity_group_count, sensitivity_records = (
            aggregate_window(window_scores[f"sw_{window}"])
        )
        sensitivity_means = {
            arm: (
                float(
                    np.mean(
                        [values[arm] for values in sensitivity_group_scores.values()]
                    )
                )
                if sensitivity_group_scores
                else None
            )
            for arm in allowed_arms
        }
        sensitivity_summaries[str(window)] = {
            "effective_subject_groups": sensitivity_group_count,
            "records_with_defined_scores": sensitivity_records,
            "group_equal_mean_vus_pr_by_arm": sensitivity_means,
            "computation_failure_counts_by_arm": {
                arm: {
                    category: int(sensitivity_counters[window][arm][category])
                    for category in STATUS_CATEGORIES
                }
                for arm in allowed_arms
            },
        }

    effective_groups = len(group_scores)
    failure_fractions = {
        arm: (
            float(failure_pairs[arm] / definable_segments)
            if definable_segments
            else 0.0
        )
        for arm in allowed_arms
    }
    blocked_compute = any(
        fraction > COMPUTE_FAILURE_LIMIT for fraction in failure_fractions.values()
    )

    arm_group_means = {
        arm: (
            float(np.mean([values[arm] for values in group_scores.values()]))
            if group_scores
            else None
        )
        for arm in allowed_arms
    }
    contrast = (
        arm_group_means[contrast_arm] - arm_group_means[reference_arm]
        if group_scores
        else None
    )
    ci: tuple[float, float] | None = None
    if effective_groups >= 30:
        group_differences = np.asarray(
            [
                values[contrast_arm] - values[reference_arm]
                for values in group_scores.values()
            ],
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
    return {
        "schema_version": SUMMARY_SCHEMA,
        "evaluation_status": decision,
        "metadata_qualified_records": len(roster_groups),
        "metadata_qualified_subject_groups": len(set(roster_groups.values())),
        "allowed_arm_count": len(allowed_arms),
        "evaluated_segment_count": len(score_map),
        "evaluate_one_calls_including_test_only_metrics": (
            len(score_map) * (1 + len(SENSITIVITY_WINDOWS))
        ),
        "definable_segment_count": definable_segments,
        "single_class_segment_count": single_class_segments,
        "computation_failure_counts_by_arm": {
            arm: {category: int(counters[arm][category]) for category in STATUS_CATEGORIES}
            for arm in allowed_arms
        },
        "computation_failure_fraction_by_arm": failure_fractions,
        "computation_failure_limit": COMPUTE_FAILURE_LIMIT,
        "computation_gate_passed": not blocked_compute,
        "records_with_defined_scores": len(record_scores),
        "effective_subject_groups": effective_groups,
        "group_equal_mean_vus_pr_by_arm": arm_group_means,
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
    parser.add_argument("--score-receipt", type=Path, required=True)
    parser.add_argument("--signal-receipt", type=Path, required=True)
    parser.add_argument("--label-receipt", type=Path, required=True)
    parser.add_argument("--roster", type=Path, required=True)
    parser.add_argument("--score-root", type=Path, required=True)
    parser.add_argument("--signal-root", type=Path, required=True)
    parser.add_argument("--label-root", type=Path, required=True)
    parser.add_argument(
        "--harness-dir",
        type=Path,
        default=HERE.parents[2] / "stage4" / "harness",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate_from_custody(
        score_receipt_path=args.score_receipt,
        signal_receipt_path=args.signal_receipt,
        label_receipt_path=args.label_receipt,
        roster_path=args.roster,
        score_root=args.score_root,
        signal_root=args.signal_root,
        label_root=args.label_root,
        harness_dir=args.harness_dir,
        output_path=args.output,
    )
    print(
        json.dumps(
            {
                "evaluation_status": result["evaluation_status"],
                "metadata_qualified_records": result["metadata_qualified_records"],
                "effective_subject_groups": result["effective_subject_groups"],
                "computation_gate_passed": result["computation_gate_passed"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
