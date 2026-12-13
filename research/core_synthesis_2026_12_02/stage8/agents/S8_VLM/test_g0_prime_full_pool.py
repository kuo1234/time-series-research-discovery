from __future__ import annotations

from itertools import combinations

import numpy as np

from g0_ledger import Candidate
from g0_prime_full_pool import (
    _b1_robust_z,
    _event_ranges,
    _hits_from_ranges,
    _max_unique_event_oracle,
    _markdown_report,
    _r_del_prime,
    _rank_b1,
    _split_layers,
)


def test_tier2_is_exactly_five_percent_selector_minus_tier1() -> None:
    tier1 = [
        Candidate("C0001", 0, 240, 10.0),
        Candidate("C0002", 300, 540, 9.0),
    ]
    tier5 = [
        *tier1,
        Candidate("C0003", 600, 840, 8.0),
        Candidate("C0004", 900, 1_140, 7.0),
    ]

    first, second, union = _split_layers(tier1, tier5)

    assert first == tier1
    assert second == tier5[2:]
    assert union == tier5


def test_fixed_k_oracle_maximizes_unique_events_and_returns_exact_k() -> None:
    candidates = [
        Candidate("T1", 0, 240, 1.0),
        Candidate("T2a", 300, 540, 1.0),
        Candidate("T2b", 600, 840, 1.0),
        Candidate("T2c", 900, 1_140, 1.0),
    ]
    # T1 hits one event; T2a+T2b jointly hit four unique events.
    event_ranges = [(0, 0), (1, 2), (3, 4), None]

    selected, hit_count = _max_unique_event_oracle(
        candidates, event_ranges, 2, tier1_count=1
    )

    assert len(selected) == 2
    assert hit_count == 4
    assert {candidate.candidate_id for candidate in selected} == {"T2a", "T2b"}


def test_fixed_k_oracle_dynamic_program_matches_exhaustive_small_cases() -> None:
    candidates = [
        Candidate(f"C{i}", i * 10, i * 10 + 240, 0.0) for i in range(5)
    ]
    ranges = [(0, 1), (1, 3), (4, 5), (2, 4), None]
    k = 2

    selected, hit_count = _max_unique_event_oracle(
        candidates, ranges, k, tier1_count=1
    )
    exhaustive = max(
        sum(
            any(
                ranges[index] is not None
                and ranges[index][0] <= event <= ranges[index][1]
                for index in chosen
            )
            for event in range(6)
        )
        for chosen in combinations(range(len(candidates)), k)
    )

    assert len(selected) == k
    assert hit_count == exhaustive


def test_b1_prime_ties_preserve_union_order_and_missing_defaults_keep() -> None:
    candidates = [
        Candidate("T1a", 0, 240, 0.0),
        Candidate("T1b", 300, 540, 0.0),
        Candidate("T2a", 600, 840, 0.0),
    ]

    ranked = _rank_b1(
        candidates,
        {"T1a": 3.0, "T1b": 5.0, "T2a": 5.0},
        2,
    )
    missing_first = _rank_b1(
        candidates,
        {"T1a": 3.0, "T1b": 5.0, "T2a": None},
        1,
    )

    assert [candidate.candidate_id for candidate in ranked] == ["T1b", "T2a"]
    assert [candidate.candidate_id for candidate in missing_first] == ["T2a"]


def test_r_del_prime_counts_only_baseline_hit_events_dropped() -> None:
    result = _r_del_prime(
        [True, False, True, False],
        [False, True, True, False],
    )

    assert result == {
        "deleted_baseline_hit_events": 1,
        "baseline_hit_events": 2,
        "r_del_prime": 0.5,
    }


def test_event_ranges_and_overlap_count_unique_events() -> None:
    candidates = [
        Candidate("left", 0, 240, 1.0),
        Candidate("middle", 100, 340, 1.0),
        Candidate("empty", 500, 740, 1.0),
    ]
    events = [(10, 20), (150, 160), (230, 260), (400, 410)]

    ranges = _event_ranges(candidates, events)

    assert ranges == [(0, 2), (1, 2), None]
    assert _hits_from_ranges(ranges[:2], len(events)) == [True, True, True, False]


def test_b1_robust_z_uses_iqr_fallback_when_reference_mad_is_zero() -> None:
    signal = np.zeros(1_000, dtype=float)
    signal[:144] = -1.0
    signal[480:528] = 1.0
    signal[240:480] = 2.0
    candidate = Candidate("c", 240, 480, 1.0)

    assert _b1_robust_z(signal, candidate) == 2.0 / (1.0 / 1.349)


def test_report_renderer_returns_markdown_text() -> None:
    empty_recall = {
        "raw_recall_increment": 0.0,
        "group_equal_recall_increment": 0.0,
        "group_equal_h0_recall": 0.5,
        "group_equal_selected_recall": 0.5,
    }
    result = {
        "status": "STOP_G0_PRIME",
        "run": {"started_utc": "t0", "completed_utc": "t1"},
        "manifest": {"sha256": "abc"},
        "data": {"series": 511, "groups": 381},
        "information_state": {"label_files_read": 511},
        "summary": {
            "reachable_missed_events": {
                "raw_numerator": 0,
                "raw_denominator": 0,
                "raw_rate": None,
                "group_equal_rate": None,
                "group_equal_scaled_to_D48": 0.0,
            },
            "tier2_candidate_event_hit_proportion": {
                "raw_numerator": 0,
                "raw_denominator": 0,
                "raw_rate": None,
                "group_equal_rate": None,
            },
            "oracle_rerank": empty_recall,
            "b1_prime_rerank": empty_recall,
            "true_event_count": 0,
            "h0_missed_event_count": 0,
            "event_length_distribution": {
                "tercile_cutpoints_points": [1, 2],
                "reachable_missed_events": {
                    "min": None,
                    "median": None,
                    "max": None,
                },
            },
            "event_type_profiles": {},
        },
        "stop_gate": {
            "decision": "STOP_G0_PRIME",
            "triggered_conditions": ["STOP_NO_RECALL_ROOM"],
            "conditions": {
                "STOP_NO_RECALL_ROOM": True,
                "STOP_TOO_FEW": False,
                "STOP_NUMERIC_SUFFICIENT": False,
            },
        },
    }

    report = _markdown_report(result)

    assert isinstance(report, str)
    assert "`STOP_G0_PRIME`" in report
