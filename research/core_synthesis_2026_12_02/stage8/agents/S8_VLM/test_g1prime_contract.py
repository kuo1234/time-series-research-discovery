from __future__ import annotations

import base64
from io import BytesIO
import json

from PIL import Image
import pytest

from g1prime_contract import (
    MODEL_ARMS,
    SYSTEM_PROMPT,
    fallback_b0,
    make_request,
    parse_exact_k,
)


def _png(color: tuple[int, int, int]) -> str:
    image = Image.new("RGB", (64, 32), color)
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _evidence(candidate_ids: list[str]) -> dict:
    return {
        "measurements": [
            {
                "candidate_id": candidate_id,
                "evidence_id": f"EV-{candidate_id}",
                "reference_n": 480,
                "reference_median": 0.0,
                "reference_mad": 0.5,
                "reference_iqr": 0.7,
                "max_abs_robust_z": 2.1,
                "missing_fraction": 0.0,
            }
            for candidate_id in candidate_ids
        ]
    }


def _candidates() -> list[dict]:
    return [
        {"candidate_id": "C1", "start": 0, "end": 240, "rank_hint": 1},
        {"candidate_id": "C2", "start": 480, "end": 720, "rank_hint": 2},
        {"candidate_id": "C3", "start": 960, "end": 1200, "rank_hint": 3},
    ]


def test_exact_k_requests_use_fixed_arms_schema_and_candidate_whitelist() -> None:
    candidates = _candidates()
    ids = [row["candidate_id"] for row in candidates]
    chart = _png((10, 20, 30))
    crops = {candidate_id: _png((30, 20, 10)) for candidate_id in ids}
    requests = {
        "B2": make_request(
            "B2",
            candidates,
            baseline_candidate_ids=["C1"],
            k=1,
            numeric_evidence=_evidence(ids),
        ),
        "V0": make_request(
            "V0",
            candidates,
            baseline_candidate_ids=["C1"],
            k=1,
            global_chart=chart,
        ),
        "V1": make_request(
            "V1",
            candidates,
            baseline_candidate_ids=["C1"],
            k=1,
            numeric_evidence=_evidence(ids),
            global_chart=chart,
            candidate_crops=crops,
        ),
    }

    assert MODEL_ARMS == ("B2", "V0", "V1")
    assert "KEEP" not in SYSTEM_PROMPT
    for request in requests.values():
        assert request["temperature"] == 0
        assert request["top_p"] == 1
        assert request["max_tokens"] == 192
        assert request["response_format"]["type"] == "json_schema"
        schema = request["response_format"]["json_schema"]["schema"]
        assert schema["properties"]["selected_candidate_ids"]["minItems"] == 1
        assert schema["properties"]["selected_candidate_ids"]["maxItems"] == 1
        # Non-whitelisted score/rank metadata is never serialized.
        assert "rank_hint" not in str(request["messages"])
        assert "C1" in str(request["messages"])

    b2_content = requests["B2"]["messages"][1]["content"]
    v0_content = requests["V0"]["messages"][1]["content"]
    v1_content = requests["V1"]["messages"][1]["content"]
    assert sum(item["type"] == "image_url" for item in b2_content) == 0
    assert sum(item["type"] == "image_url" for item in v0_content) == 1
    assert sum(item["type"] == "image_url" for item in v1_content) == 4


def test_system_prompt_contains_no_label_or_error_type_information() -> None:
    prompt = SYSTEM_PROMPT.lower()
    assert "label" not in prompt
    assert "ground_truth" not in prompt
    assert "error type" not in prompt
    assert "anomaly_type" not in prompt


@pytest.mark.parametrize(
    "bad_candidate",
    [
        {"candidate_id": "C1", "start": 0, "end": 240, "label": "event"},
        {"candidate_id": "C1", "start": 0, "end": 240, "error_type": "spike"},
    ],
)
def test_request_rejects_label_or_error_type_fields(bad_candidate: dict) -> None:
    with pytest.raises(ValueError):
        make_request(
            "B2",
            [bad_candidate],
            baseline_candidate_ids=["C1"],
            k=1,
            numeric_evidence=_evidence(["C1"]),
        )


def test_request_requires_complete_whitelisted_numeric_evidence() -> None:
    evidence = _evidence(["C1"])
    evidence["measurements"][0]["ground_truth"] = False
    with pytest.raises(ValueError):
        make_request(
            "B2",
            [{"candidate_id": "C1", "start": 0, "end": 240}],
            baseline_candidate_ids=["C1"],
            k=1,
            numeric_evidence=evidence,
        )
    with pytest.raises(ValueError, match="exactly once"):
        make_request(
            "B2",
            [
                {"candidate_id": "C1", "start": 0, "end": 240},
                {"candidate_id": "C2", "start": 480, "end": 720},
            ],
            baseline_candidate_ids=["C1"],
            k=1,
            numeric_evidence=_evidence(["C1"]),
        )


def test_request_checks_exact_k_baseline_and_crop_scope() -> None:
    candidate = [{"candidate_id": "C1", "start": 0, "end": 240}]
    with pytest.raises(ValueError, match="baseline"):
        make_request(
            "B2",
            candidate,
            baseline_candidate_ids=["unknown"],
            k=1,
            numeric_evidence=_evidence(["C1"]),
        )
    with pytest.raises(ValueError, match="missing fixed local crop"):
        make_request(
            "V1",
            candidate,
            baseline_candidate_ids=["C1"],
            k=1,
            numeric_evidence=_evidence(["C1"]),
            global_chart=_png((0, 0, 0)),
            candidate_crops={},
        )
    with pytest.raises(ValueError, match="not called"):
        make_request("B2", [], baseline_candidate_ids=[], k=0, numeric_evidence={})


def test_exact_k_parser_accepts_only_a_unique_subset_and_falls_back_whole_packet() -> None:
    candidates = ["C1", "C2", "C3"]
    baseline = ["C1", "C2"]
    valid = parse_exact_k(
        '{"selected_candidate_ids":["C3","C1"]}',
        candidates,
        k=2,
        baseline_candidate_ids=baseline,
    )
    assert valid == {"status": "OK", "selected_candidate_ids": ["C3", "C1"]}

    for response in (
        "not json",
        '{"selected_candidate_ids":["C1"]}',
        '{"selected_candidate_ids":["C1","C1"]}',
        '{"selected_candidate_ids":["C1","unknown"]}',
        '{"selected_candidate_ids":["C1","C2"],"reason":"extra"}',
        '{"selected_candidate_ids":["C1"],"selected_candidate_ids":["C2"]}',
    ):
        result = parse_exact_k(
            response,
            candidates,
            k=2,
            baseline_candidate_ids=baseline,
        )
        assert result["status"] == "FALLBACK_B0"
        assert result["selected_candidate_ids"] == baseline

    assert parse_exact_k(
        "",
        [],
        k=0,
        baseline_candidate_ids=[],
    ) == {"status": "EMPTY_NO_CALL", "selected_candidate_ids": []}
    assert fallback_b0(
        baseline,
        reason="API_TIMEOUT",
    ) == {
        "status": "FALLBACK_B0",
        "selected_candidate_ids": baseline,
        "reason": "API_TIMEOUT",
    }
