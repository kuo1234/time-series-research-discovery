from __future__ import annotations

import pytest

from build_recall_manifest_v2 import build_candidate_layers
from build_packet_manifest import estimate_request_tokens
from g0_ledger import Candidate


def test_tier2_is_exactly_the_5_percent_selector_minus_layer1() -> None:
    tier1 = [
        Candidate("C0001", 0, 240, 9.0),
        Candidate("C0002", 240, 480, 8.0),
    ]
    tier5 = [
        *tier1,
        Candidate("C0003", 600, 840, 7.0),
        Candidate("C0004", 900, 1_140, 6.0),
    ]

    first, second, union = build_candidate_layers(tier1, tier5)

    assert [item.candidate_id for item in first] == ["C0001", "C0002"]
    assert [item.candidate_id for item in second] == ["C0003", "C0004"]
    assert [row["candidate_id"] for row in union] == [
        "C0001",
        "C0002",
        "C0003",
        "C0004",
    ]
    assert [row["tier"] for row in union] == ["T1", "T1", "T2", "T2"]
    assert len(first) + len(second) == len(union)


def test_second_layer_fails_closed_if_one_percent_is_not_exact_prefix() -> None:
    tier1 = [Candidate("C0001", 0, 240, 9.0)]
    tier5 = [
        Candidate("C0001", 120, 360, 9.0),
        Candidate("C0002", 600, 840, 8.0),
    ]
    with pytest.raises(ValueError, match="exact prefix"):
        build_candidate_layers(tier1, tier5)


def test_recall_union_token_estimate_accounts_for_every_layer2_crop() -> None:
    tier1 = [Candidate("C0001", 0, 240, 9.0)]
    tier5 = [
        *tier1,
        Candidate("C0002", 600, 840, 8.0),
        Candidate("C0003", 1_200, 1_440, 7.0),
    ]
    _first, _second, union_rows = build_candidate_layers(tier1, tier5)
    candidates = [
        Candidate(row["candidate_id"], row["start"], row["end"], 0.0)
        for row in union_rows
    ]

    estimate = estimate_request_tokens(
        candidates, sequence_length=2_000, arm="V1"
    )

    assert estimate["image_count"] == 1 + len(union_rows)
    assert estimate["total_token_estimate"] > estimate["image_token_estimate"]
