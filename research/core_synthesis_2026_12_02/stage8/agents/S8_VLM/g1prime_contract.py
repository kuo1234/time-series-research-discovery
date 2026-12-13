"""Exact-k G1-prime request and fallback contract."""
from __future__ import annotations

import json
from typing import Mapping, Sequence

from packet_contract import (
    MAX_OUTPUT_TOKENS,
    MODEL_ID,
    MODEL_REVISION,
    _bounded_numeric_evidence,
    _candidate_rows,
    _reject_label_fields,
    _validate_image_uri,
)

MODEL_ARMS = ("B2", "V0", "V1")
MAX_CALLS = 216

NUMERIC_EVIDENCE_FIELDS = frozenset(
    {
        "candidate_id",
        "evidence_id",
        "reference_n",
        "reference_median",
        "reference_mad",
        "reference_iqr",
        "max_abs_robust_z",
        "missing_fraction",
    }
)
_FORBIDDEN_ERROR_METADATA = {
    "error_type",
    "error_category",
    "event_type",
    "anomaly_type",
    "fault_type",
}

SYSTEM_PROMPT = (
    "Select exactly k distinct candidate IDs from the supplied candidate set "
    "for this complete time-series packet. Use only the supplied intervals, "
    "numeric measurements, and charts. The listed baseline IDs are the current "
    "B0 alerts; if evidence is insufficient, return those baseline IDs. Do not "
    "create or edit candidate intervals. Return only a JSON "
    'object with the form {"selected_candidate_ids":["..."]}, containing '
    "exactly k IDs."
)


def _json(value) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _reject_error_metadata(value, path: str = "packet") -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            normalized = str(key).strip().lower()
            if normalized in _FORBIDDEN_ERROR_METADATA:
                raise ValueError(f"error-type metadata is forbidden in model input: {path}.{key}")
            _reject_error_metadata(item, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _reject_error_metadata(item, f"{path}[{index}]")


def _validate_evidence(evidence: Mapping, candidate_ids: Sequence[str]) -> str:
    if not isinstance(evidence, Mapping) or set(evidence) != {"measurements"}:
        raise ValueError("numeric evidence must contain only a measurements array")
    measurements = evidence["measurements"]
    if not isinstance(measurements, list):
        raise ValueError("numeric evidence measurements must be an array")

    by_id = {}
    for index, row in enumerate(measurements):
        if not isinstance(row, Mapping) or set(row) != NUMERIC_EVIDENCE_FIELDS:
            raise ValueError(f"numeric evidence row {index} has unknown or missing fields")
        _reject_label_fields(row, f"numeric_evidence.measurements[{index}]")
        candidate_id = row.get("candidate_id")
        if not isinstance(candidate_id, str) or not candidate_id:
            raise ValueError(f"numeric evidence row {index} has an invalid candidate_id")
        if candidate_id in by_id:
            raise ValueError(f"duplicate numeric evidence for {candidate_id}")
        reference_n = row.get("reference_n")
        if isinstance(reference_n, bool) or not isinstance(reference_n, int) or reference_n < 0:
            raise ValueError(f"{candidate_id}: reference_n must be a nonnegative integer")
        evidence_id = row.get("evidence_id")
        if not isinstance(evidence_id, str) or not evidence_id:
            raise ValueError(f"{candidate_id}: evidence_id must be a nonempty string")
        missing_fraction = row.get("missing_fraction")
        if (
            isinstance(missing_fraction, bool)
            or not isinstance(missing_fraction, (int, float))
            or not 0 <= missing_fraction <= 1
        ):
            raise ValueError(f"{candidate_id}: missing_fraction must be in [0, 1]")
        for field in (
            "reference_median",
            "reference_mad",
            "reference_iqr",
            "max_abs_robust_z",
        ):
            value = row.get(field)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, (int, float))
            ):
                raise ValueError(f"{candidate_id}: {field} must be numeric or null")
        by_id[candidate_id] = dict(row)

    if set(by_id) != set(candidate_ids):
        raise ValueError("numeric evidence must contain each candidate exactly once")
    normalized = {"measurements": [by_id[candidate_id] for candidate_id in candidate_ids]}
    _reject_label_fields(normalized, "numeric_evidence")
    return _bounded_numeric_evidence(normalized, len(candidate_ids))


def _selection_schema(candidate_ids: Sequence[str], k: int) -> dict:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "g1prime_exact_k_selection",
            "schema": {
                "type": "object",
                "properties": {
                    "selected_candidate_ids": {
                        "type": "array",
                        "items": {"type": "string", "enum": list(candidate_ids)},
                        "minItems": k,
                        "maxItems": k,
                    }
                },
                "required": ["selected_candidate_ids"],
                "additionalProperties": False,
            },
        },
    }


def fallback_b0(baseline_candidate_ids: Sequence[str], *, reason: str) -> dict:
    """Return the whole packet's frozen baseline selection after request failure."""
    if (
        not isinstance(baseline_candidate_ids, Sequence)
        or isinstance(baseline_candidate_ids, (str, bytes))
        or not baseline_candidate_ids
        or any(not isinstance(item, str) or not item for item in baseline_candidate_ids)
        or len(set(baseline_candidate_ids)) != len(baseline_candidate_ids)
        or not isinstance(reason, str)
        or not reason
    ):
        raise ValueError("invalid B0 fallback payload")
    return {
        "status": "FALLBACK_B0",
        "selected_candidate_ids": list(baseline_candidate_ids),
        "reason": reason,
    }


def make_request(
    arm: str,
    candidates: Sequence[Mapping],
    *,
    baseline_candidate_ids: Sequence[str],
    k: int,
    numeric_evidence: Mapping | None = None,
    global_chart: str | None = None,
    candidate_crops: Mapping[str, str] | None = None,
    served_model: str = MODEL_ID,
) -> dict:
    """Build one exact-k request. Empty candidate packets are never called."""
    if arm not in MODEL_ARMS:
        raise ValueError(f"{arm!r} is not a G1-prime model-call arm")
    _reject_error_metadata(candidates, "candidates")
    rows = _candidate_rows(candidates)
    if not rows:
        raise ValueError("empty candidate packets are retained as empty output and not called")
    if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= len(rows):
        raise ValueError("k must be an integer in [1, candidate_count]")

    candidate_ids = [row["candidate_id"] for row in rows]
    if (
        not isinstance(baseline_candidate_ids, Sequence)
        or isinstance(baseline_candidate_ids, (str, bytes))
        or any(not isinstance(item, str) or not item for item in baseline_candidate_ids)
        or len(baseline_candidate_ids) != k
        or len(set(baseline_candidate_ids)) != k
        or not set(baseline_candidate_ids).issubset(candidate_ids)
    ):
        raise ValueError("baseline candidate IDs must be k unique IDs from the candidate set")

    if arm in {"B2", "V1"}:
        if numeric_evidence is None:
            raise ValueError(f"{arm} requires the frozen numeric evidence")
        serialized_evidence = _validate_evidence(numeric_evidence, candidate_ids)
    elif numeric_evidence is not None:
        raise ValueError("V0 must not receive numeric evidence")
    else:
        serialized_evidence = None

    content = [
        {
            "type": "text",
            "text": (
                "Packet selection constraints:\n"
                + _json(
                    {
                        "k": k,
                        "baseline_candidate_ids": list(baseline_candidate_ids),
                        "candidates": rows,
                    }
                )
            ),
        }
    ]
    if serialized_evidence is not None:
        content.append(
            {
                "type": "text",
                "text": "Numeric evidence:\n" + serialized_evidence,
            }
        )

    if arm in {"V0", "V1"}:
        if global_chart is None:
            raise ValueError(f"{arm} requires the frozen whole-sequence chart")
        content.append({"type": "text", "text": "Whole-sequence chart:"})
        content.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": _validate_image_uri(global_chart, "global_chart")
                },
            }
        )
    elif global_chart is not None:
        raise ValueError("B2 must not receive an image")

    if arm == "V1":
        crops = candidate_crops or {}
        missing = [candidate_id for candidate_id in candidate_ids if candidate_id not in crops]
        extra = set(crops) - set(candidate_ids)
        if missing:
            raise ValueError(f"V1 missing fixed local crop(s): {missing}")
        if extra:
            raise ValueError(f"V1 has crops for unknown candidates: {sorted(extra)}")
        for candidate_id in candidate_ids:
            content.append({"type": "text", "text": f"Fixed local crop for {candidate_id}:"})
            content.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": _validate_image_uri(
                            crops[candidate_id], f"crop[{candidate_id}]"
                        )
                    },
                }
            )
    elif candidate_crops is not None:
        raise ValueError(f"{arm} must not receive local crops")

    _reject_label_fields(content)
    return {
        "model": served_model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": content},
        ],
        "temperature": 0,
        "top_p": 1,
        "seed": 20261211,
        "max_tokens": MAX_OUTPUT_TOKENS,
        "response_format": _selection_schema(candidate_ids, k),
    }


def parse_exact_k(
    response_text: str,
    candidate_ids: Sequence[str],
    *,
    k: int,
    baseline_candidate_ids: Sequence[str],
) -> dict:
    """Parse an exact-k selection or return the entire B0 set on any error."""
    allowed = list(candidate_ids)
    baseline = list(baseline_candidate_ids)
    if (
        any(not isinstance(item, str) or not item for item in allowed)
        or len(allowed) != len(set(allowed))
    ):
        raise ValueError("candidate IDs must be nonempty and unique")
    if (
        isinstance(k, bool)
        or not isinstance(k, int)
        or not 0 <= k <= len(allowed)
        or any(not isinstance(item, str) or not item for item in baseline)
        or len(baseline) != k
        or len(set(baseline)) != k
        or not set(baseline).issubset(allowed)
    ):
        raise ValueError("invalid exact-k fallback contract")
    if k == 0:
        return {"status": "EMPTY_NO_CALL", "selected_candidate_ids": []}

    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key}")
            result[key] = value
        return result

    try:
        parsed = json.loads(response_text, object_pairs_hook=unique_object)
    except (json.JSONDecodeError, TypeError, ValueError):
        return fallback_b0(baseline, reason="INVALID_JSON")
    if not isinstance(parsed, Mapping) or set(parsed) != {"selected_candidate_ids"}:
        return fallback_b0(baseline, reason="INVALID_OBJECT_SHAPE")
    selected = parsed["selected_candidate_ids"]
    if not isinstance(selected, list) or len(selected) != k:
        return fallback_b0(baseline, reason="WRONG_SELECTION_COUNT")
    if any(not isinstance(item, str) or not item for item in selected):
        return fallback_b0(baseline, reason="INVALID_CANDIDATE_ID")
    if len(set(selected)) != k:
        return fallback_b0(baseline, reason="DUPLICATE_CANDIDATE_ID")
    if not set(selected).issubset(allowed):
        return fallback_b0(baseline, reason="UNKNOWN_CANDIDATE_ID")
    return {"status": "OK", "selected_candidate_ids": selected}
