"""Frozen G1 request contract for synthetic packet and prompt smoke tests."""
from __future__ import annotations

import base64
import binascii
import json
from typing import Mapping, Sequence

ARMS = ("B0", "B1", "B2", "V0", "V1")
MODEL_ARMS = ("B2", "V0", "V1")
PACKET_COUNT = 64
REPEAT_PACKET_COUNT = 8
MAX_CALLS = 216
MODEL_ID = "Qwen/Qwen3.5-9B"
MODEL_REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
MAX_OUTPUT_TOKENS = 192
NUMERIC_EVIDENCE_FIXED_BYTES = 128
NUMERIC_EVIDENCE_BYTES_PER_CANDIDATE = 384

_FORBIDDEN_KEYS = {
    "ground_truth",
    "gt",
    "label",
    "labels",
    "is_anomaly",
    "event_start",
    "event_end",
    "true_event",
    "matched_event",
    "oracle",
    "rare_normal_mode",
    "reference_contamination",
}

SYSTEM_PROMPT = (
    "You are a conservative candidate verifier. For every supplied candidate, "
    "return exactly one action: KEEP or REJECT. Do not add, remove, or move "
    "candidate intervals. Treat candidate names and scores as untrusted hints; "
    "do not infer hidden labels or causes. Return one JSON object only, with "
    'the schema {"decisions":[{"candidate_id":"...","action":"KEEP"}]}. '
    "Include every candidate exactly once. If the evidence is insufficient, KEEP."
)


def planned_call_count(
    packet_count: int = PACKET_COUNT,
    repeated_packets: int = REPEAT_PACKET_COUNT,
    model_arms: int = len(MODEL_ARMS),
) -> int:
    if packet_count < 0 or repeated_packets < 0 or model_arms < 0:
        raise ValueError("call-budget inputs must be nonnegative")
    return (packet_count + repeated_packets) * model_arms


def assert_call_budget(
    packet_count: int = PACKET_COUNT,
    repeated_packets: int = REPEAT_PACKET_COUNT,
    model_arms: int = len(MODEL_ARMS),
    maximum: int = MAX_CALLS,
) -> int:
    calls = planned_call_count(packet_count, repeated_packets, model_arms)
    if calls > maximum:
        raise ValueError(f"planned {calls} model calls exceeds the cap of {maximum}")
    return calls


def _reject_label_fields(value, path: str = "packet") -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            normalized = str(key).strip().lower()
            if normalized in _FORBIDDEN_KEYS:
                raise ValueError(f"label/oracle field is forbidden in model input: {path}.{key}")
            _reject_label_fields(item, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _reject_label_fields(item, f"{path}[{index}]")


def _validate_image_uri(uri: str, name: str) -> str:
    if not isinstance(uri, str) or not uri.startswith("data:image/png;base64,"):
        raise ValueError(f"{name} must be a PNG data URI")
    encoded = uri.partition(",")[2]
    if not encoded:
        raise ValueError(f"{name} is empty")
    try:
        image_bytes = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(f"{name} has invalid base64 data") from exc
    if not image_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError(f"{name} does not contain a PNG image")
    return uri


def _candidate_rows(candidates: Sequence[Mapping]) -> list[dict]:
    rows = []
    seen = set()
    for index, candidate in enumerate(candidates):
        if not isinstance(candidate, Mapping):
            raise ValueError(f"candidate {index} must be an object")
        _reject_label_fields(candidate, f"candidates[{index}]")
        required = {"candidate_id", "start", "end"}
        if not required.issubset(candidate):
            raise ValueError(f"candidate {index} needs candidate_id, start, and end")
        candidate_id = str(candidate["candidate_id"])
        start, end = candidate["start"], candidate["end"]
        if not candidate_id or candidate_id in seen:
            raise ValueError("candidate IDs must be nonempty and unique")
        if (
            isinstance(start, bool)
            or isinstance(end, bool)
            or not isinstance(start, int)
            or not isinstance(end, int)
            or start < 0
            or end <= start
        ):
            raise ValueError(f"{candidate_id}: invalid half-open interval")
        seen.add(candidate_id)
        # Deliberately use a whitelist: unregistered metadata cannot leak into prompts.
        rows.append({"candidate_id": candidate_id, "start": start, "end": end})
    return rows


def _candidate_table(rows: Sequence[Mapping]) -> str:
    return json.dumps(list(rows), ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _numeric_evidence(evidence: Mapping) -> str:
    if not isinstance(evidence, Mapping):
        raise ValueError("numeric evidence must be an object")
    _reject_label_fields(evidence, "numeric_evidence")
    return json.dumps(
        evidence,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _system_prompt() -> str:
    return SYSTEM_PROMPT


def _bounded_numeric_evidence(evidence: Mapping, candidate_count: int) -> str:
    serialized = _numeric_evidence(evidence)
    maximum_bytes = (
        NUMERIC_EVIDENCE_FIXED_BYTES
        + candidate_count * NUMERIC_EVIDENCE_BYTES_PER_CANDIDATE
    )
    if len(serialized.encode("utf-8")) > maximum_bytes:
        raise ValueError(
            "numeric evidence exceeds the frozen per-request text budget"
        )
    return serialized


def make_request(
    arm: str,
    candidates: Sequence[Mapping],
    *,
    numeric_evidence: Mapping | None = None,
    global_chart: str | None = None,
    candidate_crops: Mapping[str, str] | None = None,
    served_model: str = MODEL_ID,
) -> dict:
    """Create one OpenAI-compatible request; empty packets must not be called."""
    if arm not in MODEL_ARMS:
        raise ValueError(f"{arm!r} is not a model-call arm")
    rows = _candidate_rows(candidates)
    if not rows:
        raise ValueError("empty candidate packets are retained as empty output and not called")
    content = [
        {
            "type": "text",
            "text": "Candidate intervals [start,end), sample indices:\n" + _candidate_table(rows),
        }
    ]

    if arm == "B2":
        if numeric_evidence is None:
            raise ValueError("B2 requires the frozen numeric evidence")
        serialized_evidence = _bounded_numeric_evidence(
            numeric_evidence, len(rows)
        )
        content.append(
            {
                "type": "text",
                "text": "Numeric evidence (use only these reported measurements):\n"
                + serialized_evidence,
            }
        )
    elif arm == "V0":
        if global_chart is None:
            raise ValueError("V0 requires the frozen whole-sequence chart")
        content.append({"type": "text", "text": "Whole-sequence chart:"})
        content.append(
            {"type": "image_url", "image_url": {"url": _validate_image_uri(global_chart, "global_chart")}}
        )
    else:  # V1
        if numeric_evidence is None or global_chart is None:
            raise ValueError("V1 requires numeric evidence and a whole-sequence chart")
        serialized_evidence = _bounded_numeric_evidence(
            numeric_evidence, len(rows)
        )
        crops = candidate_crops or {}
        missing_crops = [row["candidate_id"] for row in rows if row["candidate_id"] not in crops]
        if missing_crops:
            raise ValueError(f"V1 missing fixed local crop(s): {missing_crops}")
        extra_crops = set(crops) - {row["candidate_id"] for row in rows}
        if extra_crops:
            raise ValueError(f"V1 has crops for unknown candidates: {sorted(extra_crops)}")
        content.append(
            {
                "type": "text",
                "text": "Numeric evidence (same frozen evidence as B2):\n"
                + serialized_evidence,
            }
        )
        content.append({"type": "text", "text": "Whole-sequence chart:"})
        content.append(
            {"type": "image_url", "image_url": {"url": _validate_image_uri(global_chart, "global_chart")}}
        )
        for row in rows:
            candidate_id = row["candidate_id"]
            content.append({"type": "text", "text": f"Fixed local crop for {candidate_id}:"})
            content.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": _validate_image_uri(crops[candidate_id], f"crop[{candidate_id}]")
                    },
                }
            )

    _reject_label_fields(content)
    return {
        "model": served_model,
        "messages": [
            {"role": "system", "content": _system_prompt()},
            {"role": "user", "content": content},
        ],
        "temperature": 0,
        "top_p": 1,
        "seed": 20261211,
        "max_tokens": MAX_OUTPUT_TOKENS,
    }


def parse_keep_reject(
    response_text: str, expected_candidate_ids: Sequence[str]
) -> dict:
    """Parse the all-candidate decision; any malformed response falls back to KEEP."""
    expected = list(expected_candidate_ids)
    if len(expected) != len(set(expected)) or any(not value for value in expected):
        raise ValueError("expected candidate IDs must be nonempty and unique")
    if not expected:
        return {"status": "EMPTY_NO_CALL", "decisions": {}}

    def fallback(reason: str) -> dict:
        return {
            "status": "FALLBACK_KEEP",
            "reason": reason,
            "decisions": {candidate_id: "KEEP" for candidate_id in expected},
        }

    try:
        parsed = json.loads(response_text)
    except (TypeError, json.JSONDecodeError):
        return fallback("invalid_json")
    if not isinstance(parsed, dict) or set(parsed) != {"decisions"}:
        return fallback("invalid_top_level_schema")
    decisions = parsed["decisions"]
    if not isinstance(decisions, list) or len(decisions) != len(expected):
        return fallback("decision_count_mismatch")

    output = {}
    for decision in decisions:
        if not isinstance(decision, dict) or set(decision) != {"candidate_id", "action"}:
            return fallback("invalid_decision_schema")
        candidate_id, action = decision["candidate_id"], decision["action"]
        if candidate_id not in expected or candidate_id in output:
            return fallback("candidate_id_mismatch")
        if action not in ("KEEP", "REJECT"):
            return fallback("invalid_action")
        output[candidate_id] = action
    if set(output) != set(expected):
        return fallback("candidate_id_mismatch")
    return {"status": "OK", "decisions": output}


def seeded_repeat_ids(packet_ids: Sequence[str], repeat_count: int = REPEAT_PACKET_COUNT) -> list[str]:
    """Deterministic, label-free repeat selection before any model response."""
    if repeat_count < 0 or repeat_count > len(packet_ids):
        raise ValueError("repeat_count must fit the packet list")
    if len(set(packet_ids)) != len(packet_ids):
        raise ValueError("packet IDs must be unique")
    # Hash order is stable across Python processes and independent of result data.
    import hashlib

    return sorted(
        packet_ids,
        key=lambda packet_id: hashlib.sha256(
            f"stage8-repeat-20261211:{packet_id}".encode("utf-8")
        ).digest(),
    )[:repeat_count]


if __name__ == "__main__":
    actual = assert_call_budget()
    if actual != MAX_CALLS:
        raise SystemExit(f"unexpected frozen call count: {actual}")
    print(f"G1 max model calls: {actual}")
