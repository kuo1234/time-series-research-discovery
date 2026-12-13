from __future__ import annotations

import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd

RESEARCH = Path(__file__).resolve().parents[3]
S5_P5 = RESEARCH / "stage5/agents/S5_P5"
if str(S5_P5) not in sys.path:
    sys.path.insert(0, str(S5_P5))

from headroom_core import (
    anomalous_windows,
    compute_h0_hr_grids,
    grids_from_distances,
    hq_stitch,
    hq_sham_stitch,
    hr_sham_keep_mask,
)
import rr_features as rr
import headroom_analysis as analysis
import headroom_core


def test_hr_drops_anomaly_overlapping_reference_and_recomputes_quantiles():
    starts = np.arange(5, dtype=np.int64) * 240
    labels = np.zeros(5 * 240, dtype=np.uint8)
    labels[2 * 240 + 10] = 1
    bad = np.array([False, False, True, False, False])
    np.testing.assert_array_equal(anomalous_windows(labels, starts), bad)
    # For query 0, local exclusion leaves refs 1..4; ref 2 is the closest.
    distances = np.array([9, 4, 1, 2, 3], dtype=np.float32)[None, None, :]
    distances = np.repeat(distances, 5, axis=0)
    refs = np.arange(5, dtype=np.int64)
    baseline = {
        "x30": np.zeros((5, 1), dtype=np.float32),
        "k3": np.zeros((5, 1), dtype=np.float32),
    }
    grids, receipt = grids_from_distances(
        distances, starts, refs, bad, baseline_grids=baseline
    )
    # H0 count=4: x30 averages 1 and 2; H-R count=3: x30 is 2.
    np.testing.assert_allclose(grids["x30"][0, 0], 2.0)
    # H-R's k3 is the third order statistic among 2,3,4.
    np.testing.assert_allclose(grids["k3"][0, 0], 4.0)
    assert receipt["anomalous_reference_fraction"] == 0.2


def test_hr_falls_back_to_h0_when_fewer_than_three_legal_references():
    starts = np.arange(4, dtype=np.int64) * 240
    refs = np.arange(4, dtype=np.int64)
    bad = np.array([False, True, True, True])
    distances = np.arange(16, dtype=np.float32).reshape(4, 1, 4)
    h0 = {
        "x30": np.full((4, 1), 0.25, dtype=np.float32),
        "k3": np.full((4, 1), 0.75, dtype=np.float32),
    }
    grids, receipt = grids_from_distances(
        distances, starts, refs, bad, baseline_grids=h0
    )
    # Query 0 has only ref 0 as local-allowed, and H-R must retain the H0 row.
    assert receipt["fallback_query_windows"] > 0
    np.testing.assert_array_equal(grids["x30"][0], h0["x30"][0])
    np.testing.assert_array_equal(grids["k3"][0], h0["k3"][0])


def test_hq_rewrites_only_normal_points_using_clean_covering_views():
    starts = np.array([0, 60, 120, 180], dtype=np.int64)
    labels = np.zeros(420, dtype=np.uint8)
    labels[120:130] = 1
    baseline = np.full(420, 7.0)
    # Each view's readout is constant and identifies which view contributed.
    vectors = np.stack([np.full(240, float(i + 1)) for i in range(4)])
    got, receipt = hq_stitch(baseline, vectors, starts, labels)

    # Point 120 is anomalous, so it must remain H0 even though a clean view covers it.
    assert got[120] == baseline[120]
    # Point 250 is normal; only the clean view starting at 180 covers it.
    assert got[250] == 4.0
    # Point 30 has only the anomalous view at 0, so it falls back to H0.
    assert got[30] == baseline[30]
    assert receipt["anomalous_points_changed"] == 0
    assert receipt["normal_points_rewritten"] > 0
    assert receipt["normal_points_without_eligible_view"] > 0
    assert receipt["near_event_240_normal_points"] > 0


def test_hrq_retains_hr_on_overlapping_anomaly_and_no_clean_view_points():
    starts = np.array([0, 60, 120, 180], dtype=np.int64)
    labels = np.zeros(420, dtype=np.uint8)
    labels[120:130] = 1
    # The event overlaps three views. Point 30 has no clean covering view;
    # point 250 has exactly one clean view (the view starting at 180).
    hr_scores = np.full(420, 7.0)
    h0_scores = np.full(420, 2.0)
    hr_views = np.stack([np.full(240, float(i + 10)) for i in range(4)])
    hrq, receipt = hq_stitch(hr_scores, hr_views, starts, labels)

    assert h0_scores[30] != hr_scores[30]
    assert hrq[30] == hr_scores[30]
    assert hrq[125] == hr_scores[125]
    assert hrq[250] == hr_views[3, 250 - starts[3]]
    assert receipt["anomalous_points_changed"] == 0


def test_make_headroom_scores_uses_hr_fallback_for_overlapping_fixture(monkeypatch):
    starts = np.array([0, 60, 120, 180], dtype=np.int64)
    labels = np.zeros(420, dtype=np.uint8)
    labels[120:130] = 1
    h0_scores = np.full(420, 2.0)
    hr_scores = np.full(420, 7.0)
    h0_views = np.stack([np.full(240, float(i + 1)) for i in range(4)])
    hr_views = np.stack([np.full(240, float(i + 10)) for i in range(4)])
    grids_h0 = {stat: np.zeros((4, 1), dtype=np.float32) for stat in ("x30", "k3")}
    grids_hr = {stat: np.ones((4, 1), dtype=np.float32) for stat in ("x30", "k3")}

    class StubLab:
        @staticmethod
        def readout(grid, _starts, _length, _window):
            return h0_scores if grid[0, 0] == 0 else hr_scores

    monkeypatch.setattr(
        headroom_core,
        "window_readout_vectors",
        lambda _lab, grid: h0_views if grid[0, 0] == 0 else hr_views,
    )
    scores, _ = headroom_core.make_headroom_scores(
        StubLab(), grids_h0, grids_hr, starts, labels, len(labels)
    )

    for stat in ("x30", "k3"):
        assert scores[f"H-RQ_{stat}"][30] == hr_scores[30]
        assert scores[f"H-RQ_{stat}"][125] == hr_scores[125]
        assert scores[f"H-RQ_{stat}"][250] == hr_views[3, 250 - starts[3]]
        assert scores[f"H0_{stat}"][30] != scores[f"H-RQ_{stat}"][30]


def test_hq_sham_keeps_at_least_one_view_and_uses_hq_changed_points():
    starts = np.array([0, 60, 120, 180], dtype=np.int64)
    labels = np.zeros(420, dtype=np.uint8)
    labels[120:130] = 1
    baseline = np.full(420, 99.0)
    vectors = np.stack([np.full(240, float(i + 1)) for i in range(4)])
    hq, _ = hq_stitch(baseline, vectors, starts, labels)
    sham, receipt = hq_sham_stitch(
        baseline, hq, vectors, starts, labels, seed=20261211
    )

    assert receipt["seed"] == 20261211
    assert receipt["normal_points_sampled_by_sham"] > 0
    assert sham[120] == baseline[120]
    assert np.isfinite(sham).all()


def test_hr_sham_marks_insufficient_clean_reference_support_not_applicable():
    allowed = np.array([[True, True, True, False]])
    bad_references = np.array([True, True, False, False])
    keep, not_applicable = hr_sham_keep_mask(
        allowed, bad_references, np.random.default_rng(20261211)
    )

    assert not_applicable.tolist() == [True]
    np.testing.assert_array_equal(keep, allowed)


def test_event_bridge_uses_frozen_fixed_candidate_budget_selector():
    labels = np.zeros(1_000, dtype=np.uint8)
    labels[420:460] = 1
    scores = np.zeros(1_000, dtype=np.float64)
    scores[420:460] = 10.0
    summary, events = analysis._candidate_event_details(
        scores, labels, [(420, 460)]
    )

    assert summary["candidate_budget"] == 1
    assert events[0]["hit"] is True
    assert events[0]["first_hit_rank"] == 1
    assert events[0]["point_coverage"] == 1.0


def test_event_bridge_error_families_and_group_equal_receipts(tmp_path, monkeypatch):
    name = "synthetic_event"
    geo_root = tmp_path / "geo"
    label_dir = geo_root / "S5_P4/store/labels"
    label_dir.mkdir(parents=True)
    score_dir = tmp_path / "out/scores"
    score_dir.mkdir(parents=True)
    labels = np.zeros(2_000, dtype=np.uint8)
    labels[500:530] = 1
    np.save(label_dir / f"{name}.npy", labels)
    starts = np.arange(0, len(labels) - 240 + 1, 60, dtype=np.int64)
    scores = {}
    for stat in ("x30", "k3"):
        for arm in ("H0", "H-R", "H-Q", "H-RQ"):
            values = np.zeros(len(labels), dtype=np.float64)
            if arm == "H-R":
                values[500:530] = 10.0
            scores[f"{arm}_{stat}"] = values
    query_support = [
        {"remaining": 7, "original_legal": 8, "removed": 1,
         "x30_aggregation_count": 3, "fallback_to_h0": False}
        for _ in starts
    ]
    np.savez(
        score_dir / f"{name}.npz",
        starts=starts,
        metadata_json=np.asarray(
            json.dumps({"query_reference_support": query_support})
        ),
        **scores,
    )
    monkeypatch.setenv("GEO_ROOT", str(geo_root))
    pool = pd.DataFrame(
        [{"series": name, "crop": False, "group_id": "g", "stratum": "UCR"}]
    )

    bridge = analysis.event_level_bridge(tmp_path / "out", pool, (10.0, 20.0))

    result = bridge["by_stat"]["x30"]
    assert result["h0_miss_error_families"]["R_can_rescue"]["raw_selected_events"] == 1
    assert result["arms"]["H-R"]["rescued"]["group_equal_rate"] == 1.0
    assert result["h0_miss_error_families"]["Q_can_rescue"]["raw_selected_events"] == 0
    assert bridge["events"][0]["H0_first_hit_rank"] is None
    assert bridge["events"][0]["H-R_first_hit_rank"] == 1
    assert type(bridge["events"][0]["H-R_first_hit_rank"]) is int


def test_support_receipts_keep_per_group_counts_and_derive_rates(tmp_path):
    name = "support_fixture"
    score_dir = tmp_path / "scores"
    score_dir.mkdir()
    query_rows = [
        {"original_legal": 4, "removed": 1, "remaining": 3,
         "x30_aggregation_count": 1, "fallback_to_h0": False},
        {"original_legal": 6, "removed": 2, "remaining": 4,
         "x30_aggregation_count": 2, "fallback_to_h0": True},
    ]
    sham_rows = [
        {**row, "removed": 1, "remaining": row["original_legal"] - 1}
        for row in query_rows
    ]
    q_receipt = {
        "normal_points": 100,
        "normal_points_rewritten": 20,
        "normal_points_without_eligible_view": 10,
        "normal_points_rewritten_fraction": 0.2,
        "normal_points_without_eligible_view_fraction": 0.1,
        "near_event_240_normal_points": 40,
        "near_event_240_normal_points_rewritten": 12,
        "near_event_240_normal_points_without_eligible_view": 4,
        "anomalous_points_changed": 0,
    }
    metadata = {
        "n_windows": 2,
        "query_reference_support": query_rows,
        "H-R-sham": {
            "query_reference_support": sham_rows,
            "not_applicable_query_windows": 1,
            "fallback_query_windows": 0,
        },
        "support_by_arm": {
            "H0": {"events": 1, "normal_points": 100},
            "H-R": {"affected_events": 1, "affected_normal_points": 30},
        },
        "q_receipts": {
            stat: {
                "H-Q": q_receipt,
                "H-RQ": q_receipt,
                "H-Q-sham": {
                    "normal_points_rewritten_by_hq": 20,
                    "normal_points_sampled_by_sham": 20,
                    "normal_points_sham_changed": 15,
                    "seed": 20261211,
                },
            }
            for stat in ("x30", "k3")
        },
    }
    np.savez(
        score_dir / f"{name}.npz",
        metadata_json=np.asarray(json.dumps(metadata)),
    )
    pool = pd.DataFrame(
        [{"series": name, "group_id": "g1", "stratum": "UCR"}]
    )

    support = analysis.support_receipts(tmp_path, pool)

    all_support = support["by_stratum"]["ALL"]
    assert all_support["groups"] == 1
    assert all_support["arms"]["H-R"]["original_legal_sum"] == 10
    assert all_support["arms"]["H-R"]["original_legal_mean_per_query"] == 5.0
    assert all_support["arms"]["H-R"]["fallback_query_fraction"] == 0.5
    assert all_support["arms"]["H-Q_x30"]["normal_points_rewritten_fraction"] == 0.2
    assert all_support["arms"]["H-RQ_references"]["removed_sum"] == 3
    assert support["by_group"]["g1"]["arms"]["H-R-sham"][
        "not_applicable_query_windows"
    ] == 1


def test_h0_grid_calculation_matches_frozen_rr_implementation():
    rng = np.random.default_rng(77)
    tokens = rng.normal(size=(5, 225, 896)).astype(np.float32)
    starts = np.arange(5, dtype=np.int64) * 240
    labels = np.zeros(int(starts[-1]) + 240, dtype=np.uint8)
    labels[2 * 240 + 3] = 1
    baseline, _, _, _ = compute_h0_hr_grids(
        tokens, starts, labels, rr, device="cpu", batch_windows=1
    )
    frozen = rr.e21_k3_x30_grids(tokens, starts, device="cpu", batch_windows=1)
    for stat in ("x30", "k3"):
        np.testing.assert_array_equal(baseline[stat], frozen[stat])


def test_a1_interpretation_uses_ci_upper_and_negative_estimate():
    assert "證據不足" in analysis.interpretation(0.0193, 0.0296)
    negative = analysis.interpretation(-0.0010, 0.0020)
    assert "移除了有用資訊" in negative
    assert "不表示可修補性為零" in negative
    assert "潛在的改善空間" in analysis.interpretation(0.0206, 0.0311)
