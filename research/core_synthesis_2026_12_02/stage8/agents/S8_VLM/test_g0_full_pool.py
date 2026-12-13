from __future__ import annotations

import pytest

from g0_full_pool import (
    FAMILY_ORDER,
    IMAGE_WIDTH_PX,
    _aggregate_candidate_rows,
    _candidate_list_sha256,
    _manifest_candidate_check,
    _stop_gate,
    _summarize_event_bridge,
)
from g0_ledger import Candidate


def _sequence(
    series: str,
    group: str,
    *,
    candidates: int,
    unmatched: int,
) -> dict:
    return {
        "series_id": series,
        "group_id": group,
        "stratum": "UCR",
        "candidate_count": candidates,
        "unmatched_fp_candidates": unmatched,
        "matched_candidate_count": candidates - unmatched,
        "wide_boundary_candidates": 0,
        "unmatched_near_240": unmatched,
        "unmatched_far_240": 0,
        "unmatched_no_labeled_event": 0,
        "event_count": 1,
        "h0_missed_events": 0,
        "small_rendered_events": 0,
        "false_positive_normal_points": 1,
        "false_positive_points_near_240": 1,
        "false_positive_points_outside_240": 0,
    }


def test_group_equal_g0_gate_uses_strict_preregistered_boundaries() -> None:
    rows = [
        _sequence("s1", "g1", candidates=10, unmatched=2),
        _sequence("s2", "g2", candidates=10, unmatched=2),
    ]
    summary = _aggregate_candidate_rows(rows)
    assert summary["unmatched_fp_fraction_group_equal"] == pytest.approx(0.2)
    assert summary["oracle_filter"]["removable_fp_candidates_scaled_to_D48"] == 96
    assert _stop_gate(summary)["decision"] == "G0_GATE_PASSES"

    low_fp_rows = [
        _sequence("s1", "g1", candidates=10, unmatched=1),
        _sequence("s2", "g2", candidates=10, unmatched=1),
    ]
    stopped = _stop_gate(_aggregate_candidate_rows(low_fp_rows))
    assert stopped["stop_unmatched_fp_fraction"] is True
    assert stopped["decision"] == "STOP_NO_FP_ROOM"


def test_global_event_width_uses_renderers_actual_plot_area() -> None:
    assert IMAGE_WIDTH_PX == 1024 - 48 - 18


def test_manifest_candidate_receipt_matches_frozen_packet_rows() -> None:
    candidates = [
        Candidate("C0001", 120, 360, 2.5),
        Candidate("C0002", 600, 840, 1.5),
    ]
    rows = [
        {"candidate_id": item.candidate_id, "start": item.start, "end": item.end}
        for item in candidates
    ]
    manifest = {
        "packetization": {
            "packets": [
                {
                    "packet_id": "packet-1",
                    "series_id": "S1",
                    "segment_start": 0,
                    "segment_end": 1_000,
                    "candidate_list_sha256": _candidate_list_sha256(rows),
                }
            ]
        }
    }
    receipt = _manifest_candidate_check(manifest, {"S1": candidates})
    assert receipt == {
        "packets_checked": 1,
        "all_candidate_hashes_match": True,
    }


def test_event_bridge_reports_arm_rescues_and_fixed_error_families() -> None:
    rows = []
    for stat in ("x30", "k3"):
        rows.append(
            {
                "stat": stat,
                "series_id": "S1",
                "group_id": "G1",
                "event_index": 1,
                "event_count_bin": "1",
                "event_length_tercile": "short",
                "hr_remaining_reference_tercile": "low",
                "h0_miss_error_family": "R_can_rescue",
                "arms": {
                    "H0": {"hit": False, "point_coverage": 0.0},
                    "H-R": {"hit": True, "point_coverage": 0.8},
                    "H-Q": {"hit": False, "point_coverage": 0.0},
                    "H-RQ": {"hit": True, "point_coverage": 0.8},
                },
            }
        )
    summary = _summarize_event_bridge(rows)
    for stat in ("x30", "k3"):
        assert summary[stat]["arms"]["H-R"]["rescued_h0_misses"][
            "selected_events"
        ] == 1
        assert summary[stat]["arms"]["H-RQ"]["rescued_h0_misses"][
            "group_equal_event_rate"
        ] == 1.0
        assert summary[stat]["h0_miss_error_families"]["R_can_rescue"][
            "selected_events"
        ] == 1
        assert all(
            family in summary[stat]["h0_miss_error_families"]
            for family in FAMILY_ORDER
        )
