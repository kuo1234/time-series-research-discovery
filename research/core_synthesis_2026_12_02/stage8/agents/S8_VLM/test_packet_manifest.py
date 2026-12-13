from __future__ import annotations

import pytest

from build_packet_manifest import (
    estimate_request_tokens,
    select_label_free_rows,
    _split_candidates,
)
from g0_ledger import Candidate


def _metadata_rows() -> list[dict]:
    rows = []
    # Every selected group has capacity, while the exact row count remains
    # independent of any labels or score values.
    for group_index in range(48):
        for replicate in range(2):
            rows.append(
                {
                    "series": f"S{group_index:03d}_{replicate}",
                    "group_id": f"G{group_index:03d}",
                    "stratum": "synthetic",
                    "T": 10_000,
                    "n_windows": 164,
                    "crop": False,
                }
            )
    return rows


def test_label_free_selection_is_deterministic_and_group_disjoint() -> None:
    dev, calibration, receipt = select_label_free_rows(_metadata_rows())
    dev_again, calibration_again, _ = select_label_free_rows(
        list(reversed(_metadata_rows()))
    )

    assert [row["series"] for row in dev] == [row["series"] for row in dev_again]
    assert [row["series"] for row in calibration] == [
        row["series"] for row in calibration_again
    ]
    assert len(dev) == 48
    assert len(calibration) == 16
    assert receipt["D_group_count"] == 36
    assert receipt["C_group_count"] == 12
    assert {row["group_id"] for row in dev}.isdisjoint(
        {row["group_id"] for row in calibration}
    )
    assert receipt["labels_read"] is False
    assert receipt["scores_used_for_sampling"] is False


def test_label_and_metric_fields_are_rejected_at_selection_boundary() -> None:
    rows = _metadata_rows()
    rows[0]["labels"] = [0, 1]
    with pytest.raises(ValueError, match="forbidden"):
        select_label_free_rows(rows)

    rows = _metadata_rows()
    rows[0]["metric"] = {"vus_pr": 0.1}
    with pytest.raises(ValueError, match="forbidden"):
        select_label_free_rows(rows)


def test_token_estimates_cover_all_arms_and_maximum_selector_candidates() -> None:
    candidates = [
        Candidate(f"C{index:04d}", index * 500, index * 500 + 240, 1.0)
        for index in range(7)
    ]
    estimates = {
        arm: estimate_request_tokens(
            candidates, sequence_length=10_000, arm=arm
        )
        for arm in ("B2", "V0", "V1")
    }
    assert estimates["B2"]["image_count"] == 0
    assert estimates["V0"]["image_count"] == 1
    assert estimates["V1"]["image_count"] == 8
    assert all(item["fits"] for item in estimates.values())
    assert all(
        item["total_token_estimate"] <= item["max_model_len"]
        for item in estimates.values()
    )
    assert all(item["requires_processor_validation_before_G1"] for item in estimates.values())


def test_over_limit_packet_is_split_without_dropping_or_cutting_candidates() -> None:
    candidates = [
        Candidate(f"C{index:04d}", index * 600, index * 600 + 240, 1.0)
        for index in range(40)
    ]
    row = {
        "series": "synthetic-series",
        "group_id": "synthetic-group",
        "stratum": "synthetic",
        "split": "D",
        "T": 24_000,
        "n_windows": 397,
        "crop": False,
    }
    packets = _split_candidates(row, candidates, max_model_len=8192)

    assigned = [
        candidate["candidate_id"]
        for packet in packets
        for candidate in packet["candidates"]
    ]
    assert len(packets) > 1
    assert sorted(assigned) == sorted(item.candidate_id for item in candidates)
    assert len(assigned) == len(set(assigned))
    for packet in packets:
        assert packet["segment_start"] < packet["segment_end"]
        for candidate in packet["candidates"]:
            assert packet["segment_start"] <= candidate["start"]
            assert candidate["end"] <= packet["segment_end"]
        assert all(
            estimate["fits"] for estimate in packet["token_estimates"].values()
        )
