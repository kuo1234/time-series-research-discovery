from __future__ import annotations

import base64
from io import BytesIO
import math

from PIL import Image
import pytest

from packet_contract import (
    MAX_CALLS,
    MODEL_ARMS,
    NUMERIC_EVIDENCE_BYTES_PER_CANDIDATE,
    NUMERIC_EVIDENCE_FIXED_BYTES,
    assert_call_budget,
    make_request,
    parse_keep_reject,
    planned_call_count,
    seeded_repeat_ids,
)


def _synthetic_png(color: tuple[int, int, int]) -> str:
    image = Image.new("RGB", (64, 32), color)
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def test_frozen_five_arm_call_budget_is_exactly_216() -> None:
    assert MODEL_ARMS == ("B2", "V0", "V1")
    assert planned_call_count() == 216
    assert assert_call_budget() == MAX_CALLS
    with pytest.raises(ValueError, match="exceeds"):
        assert_call_budget(packet_count=65, repeated_packets=8)


def test_arm_requests_hold_candidate_scope_and_input_contract() -> None:
    candidates = [{"candidate_id": "C0001", "start": 240, "end": 480}]
    evidence = {"median_z": 2.1, "reference_iqr": 0.4}
    chart = _synthetic_png((20, 30, 40))
    crop = _synthetic_png((200, 210, 220))

    b2 = make_request("B2", candidates, numeric_evidence=evidence)
    v0 = make_request("V0", candidates, global_chart=chart)
    v1 = make_request(
        "V1",
        candidates,
        numeric_evidence=evidence,
        global_chart=chart,
        candidate_crops={"C0001": crop},
    )

    for request in (b2, v0, v1):
        assert request["temperature"] == 0
        assert request["top_p"] == 1
        assert request["messages"][0]["role"] == "system"
        assert "KEEP" in request["messages"][0]["content"]
    assert not any(item["type"] == "image_url" for item in b2["messages"][1]["content"])
    assert sum(item["type"] == "image_url" for item in v0["messages"][1]["content"]) == 1
    assert sum(item["type"] == "image_url" for item in v1["messages"][1]["content"]) == 2
    assert "median_z" in str(v1["messages"][1]["content"])


@pytest.mark.parametrize(
    ("arm", "kwargs"),
    [
        ("B2", {"numeric_evidence": {"source": {"ground_truth": "leak"}}}),
        ("B2", {"numeric_evidence": {"oracle": True}}),
        ("B2", {"numeric_evidence": {"invalid": math.nan}}),
        ("V0", {"global_chart": "not-a-data-uri"}),
        ("V0", {"global_chart": "data:image/png;base64,not_base64!?"}),
    ],
)
def test_packet_rejects_oracle_fields_and_bad_images(arm: str, kwargs: dict) -> None:
    with pytest.raises(ValueError):
        make_request(
            arm,
            [{"candidate_id": "C1", "start": 0, "end": 240}],
            **kwargs,
        )


def test_model_packet_requires_unique_candidates_and_all_v1_crops() -> None:
    chart = _synthetic_png((0, 0, 0))
    with pytest.raises(ValueError, match="unique"):
        make_request(
            "B2",
            [
                {"candidate_id": "C1", "start": 0, "end": 240},
                {"candidate_id": "C1", "start": 240, "end": 480},
            ],
            numeric_evidence={},
        )
    with pytest.raises(ValueError, match="missing fixed local crop"):
        make_request(
            "V1",
            [{"candidate_id": "C1", "start": 0, "end": 240}],
            numeric_evidence={},
            global_chart=chart,
            candidate_crops={},
        )
    with pytest.raises(ValueError, match="not called"):
        make_request("B2", [], numeric_evidence={})


def test_numeric_evidence_has_the_frozen_byte_budget() -> None:
    candidate = [{"candidate_id": "C1", "start": 0, "end": 240}]
    make_request("B2", candidate, numeric_evidence={"x": "a" * 300})
    with pytest.raises(ValueError, match="text budget"):
        make_request(
            "B2",
            candidate,
            numeric_evidence={
                "x": "a"
                * (
                    NUMERIC_EVIDENCE_FIXED_BYTES
                    + NUMERIC_EVIDENCE_BYTES_PER_CANDIDATE
                )
            },
        )


def test_verdict_parser_requires_exact_complete_keep_reject_set_and_falls_back_keep() -> None:
    expected = ["C1", "C2"]
    valid = '{"decisions":[{"candidate_id":"C2","action":"REJECT"},{"candidate_id":"C1","action":"KEEP"}]}'
    parsed = parse_keep_reject(valid, expected)
    assert parsed == {"status": "OK", "decisions": {"C2": "REJECT", "C1": "KEEP"}}

    for malformed in (
        "not json",
        '{"decisions":[{"candidate_id":"C1","action":"REJECT"}]}',
        '{"decisions":[{"candidate_id":"C1","action":"REJECT"},{"candidate_id":"C1","action":"KEEP"}]}',
        '{"decisions":[{"candidate_id":"C1","action":"MAYBE"},{"candidate_id":"C2","action":"KEEP"}]}',
        '{"decisions":[{"candidate_id":"C1","action":"REJECT","reason":"extra"},{"candidate_id":"C2","action":"KEEP"}]}',
    ):
        output = parse_keep_reject(malformed, expected)
        assert output["status"] == "FALLBACK_KEEP"
        assert output["decisions"] == {"C1": "KEEP", "C2": "KEEP"}


def test_empty_packet_does_not_call_and_repeats_are_stable() -> None:
    assert parse_keep_reject("", []) == {"status": "EMPTY_NO_CALL", "decisions": {}}
    ids = [f"P{i:02d}" for i in range(64)]
    assert seeded_repeat_ids(ids) == seeded_repeat_ids(list(reversed(ids)))
    assert len(seeded_repeat_ids(ids)) == 8
