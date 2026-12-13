from __future__ import annotations

import numpy as np
import pytest

from g0_ledger import (
    Candidate,
    CandidateAnnotation,
    ImageObservation,
    build_sequence_ledger,
    candidate_ledger,
    classify_h0_missed_events,
    event_spans,
    point_budget_threshold,
    select_fixed_candidates,
)


def test_event_spans_are_half_open_and_handle_edges() -> None:
    assert event_spans([1, 1, 0, 0, 1, 0, 1]) == [(0, 2), (4, 5), (6, 7)]
    assert event_spans([0, 0, 0]) == []


def test_fixed_selector_matches_budget_ties_and_nms_contract() -> None:
    scores = np.zeros(20_000, dtype=np.float64)
    candidates = select_fixed_candidates(scores)
    # 331 windows => ceil(1%) = 4; stable equal-score order and 120-step NMS.
    assert [candidate.start for candidate in candidates] == [0, 120, 240, 360]
    assert all(candidate.end - candidate.start == 240 for candidate in candidates)


def test_terminal_window_is_added_and_can_win() -> None:
    scores = np.zeros(500, dtype=np.float64)
    scores[260:] = 1.0
    candidates = select_fixed_candidates(scores)
    assert candidates[0].start == 260
    assert candidates[0].end == 500


def test_candidate_selection_is_independent_of_labels_including_all_normal() -> None:
    scores = np.zeros(20_000, dtype=np.float64)
    scores[8_000:8_240] = 5.0
    arms = {arm: scores.copy() for arm in ("H0", "H-R", "H-Q", "H-RQ")}
    all_normal = np.zeros_like(scores, dtype=np.uint8)
    all_positive = np.ones_like(scores, dtype=np.uint8)

    normal_ledger = build_sequence_ledger(arms, all_normal)
    positive_ledger = build_sequence_ledger(arms, all_positive)
    assert normal_ledger["summary"]["event_count"] == 0
    assert positive_ledger["summary"]["event_count"] == 1
    assert normal_ledger["candidates_by_arm"] == positive_ledger["candidates_by_arm"]
    assert normal_ledger["selector"]["label_access_during_selection"] is False


def test_candidate_ledger_separates_support_fp_tags_and_image_resolution() -> None:
    candidates = [
        Candidate("supported", 0, 240, 2.0),
        Candidate("near-fp", 120, 360, 1.0),
    ]
    events = [(100, 120), (500, 540)]
    annotations = {
        "supported": CandidateAnnotation(
            cheap_numeric_reject=True, numeric_context=(0, 1_000)
        ),
        "near-fp": CandidateAnnotation(
            rare_normal_mode=True,
            reference_contamination=True,
            cheap_numeric_reject=True,
            numeric_context=(0, 1_000),
        ),
    }
    rows = candidate_ledger(
        candidates,
        events,
        annotations=annotations,
        image=ImageObservation(start=0, end=1_000, width_px=50),
    )
    supported, false_positive = rows

    assert supported["role"] == "event_supporting"
    assert supported["matched_event_indices"] == [1]
    assert supported["boundary_excess_fraction"] == pytest.approx(1 - 20 / 240)
    assert supported["wide_boundary_candidate"] is True
    assert supported["image_matched_event_width_pixels"] == pytest.approx(1.0)
    assert supported["event_below_2_rendered_pixels"] is True
    assert supported["numeric_context_matches_image"] is True
    assert false_positive["role"] == "unmatched_candidate"
    assert false_positive["wide_boundary_candidate"] is False
    assert false_positive["near_event"] is True
    assert false_positive["rare_normal_mode"] is True
    assert false_positive["reference_contamination"] is True
    assert false_positive["cheap_numeric_reject"] is True


def test_headroom_miss_family_precedence_and_local_score_split() -> None:
    events = [(300, 330), (700, 730), (1_100, 1_130), (1_500, 1_530), (1_900, 1_930)]
    h0 = np.zeros(2_300, dtype=np.float64)
    h0[1_500:1_523] = 10.0  # the top 1% point budget sets the threshold to 10.
    assert point_budget_threshold(h0) == 10.0
    candidates = {
        "H0": [],
        "H-R": [Candidate("r", 300, 540, 1.0)],
        "H-Q": [Candidate("q", 700, 940, 1.0)],
        "H-RQ": [Candidate("rq", 1_100, 1_340, 1.0)],
    }

    rows = classify_h0_missed_events(events, candidates, h0)
    assert [row["h0_miss_error_family"] for row in rows] == [
        "R_can_rescue",
        "Q_can_rescue",
        "only_RQ_can_rescue",
        "budget_or_NMS_failure",
        "no_local_separable_signal",
    ]


def test_candidate_ledger_tags_can_be_absent_without_false_numeric_claims() -> None:
    rows = candidate_ledger(
        [Candidate("c1", 100, 340, 1.0)],
        [],
        annotations={"c1": CandidateAnnotation()},
    )
    assert rows[0]["role"] == "unmatched_candidate"
    assert rows[0]["near_event"] is False
    assert rows[0]["cheap_numeric_reject"] is None


def test_missed_event_image_scope_is_reported_separately_from_candidate_hit() -> None:
    scores = np.zeros(5_000, dtype=np.float64)
    labels = np.zeros(5_000, dtype=np.uint8)
    labels[4_000:4_100] = 1
    ledger = build_sequence_ledger(
        {arm: scores for arm in ("H0", "H-R", "H-Q", "H-RQ")},
        labels,
        image=ImageObservation(start=0, end=5_000, width_px=500),
    )
    event = ledger["event_bridge"][0]
    assert event["h0_hit"] is False
    assert event["event_in_image_time_range"] is True
    assert event["image_event_time_coverage_fraction"] == 1.0
    assert event["image_event_width_pixels"] == 10.0
    assert ledger["summary"]["h0_missed_events_in_image_time_range"] == 1


def test_explicit_empty_upstream_candidate_set_is_preserved() -> None:
    scores = np.zeros(500, dtype=np.float64)
    labels = np.zeros(500, dtype=np.uint8)
    labels[300:320] = 1
    arms = ("H0", "H-R", "H-Q", "H-RQ")
    ledger = build_sequence_ledger(
        {arm: scores for arm in arms},
        labels,
        candidate_overrides={arm: [] for arm in arms},
    )
    assert ledger["summary"]["baseline_no_candidate_sequence"] is True
    assert ledger["summary"]["baseline_candidate_count"] == 0
    assert ledger["summary"]["baseline_captured_events"] == 0
    assert ledger["event_bridge"][0]["h0_hit"] is False


def test_build_ledger_validates_arm_shapes() -> None:
    with pytest.raises(ValueError, match="same length"):
        build_sequence_ledger(
            {
                "H0": np.zeros(300),
                "H-R": np.zeros(300),
                "H-Q": np.zeros(301),
                "H-RQ": np.zeros(300),
            },
            np.zeros(300),
        )
