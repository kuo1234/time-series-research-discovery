from __future__ import annotations

import numpy as np
import pytest

from gx_geometry.geometry import (
    GX_FULL_240,
    GX_PAD_28,
    GX_PARTIAL_120,
    aggregate_time_windows,
    make_mapping,
    project_pixel_scores,
    reduce_score_map,
)


@pytest.mark.parametrize("placement", ["LEFT", "CENTER", "RIGHT"])
def test_pad_places_exactly_28_source_samples_and_leaves_blank_columns_unmapped(placement):
    mapping = make_mapping(GX_PAD_28, placement, window_start=100)
    assert mapping.valid_pixel_columns.sum() == 28
    assert np.flatnonzero(mapping.valid_pixel_columns).tolist() == list(
        range(int(mapping.pixel_left), int(mapping.pixel_right))
    )
    assert mapping.observed_time_mask.all()
    assert np.isnan(mapping.pixel_to_original_time[~mapping.valid_pixel_columns]).all()
    assert np.allclose(mapping.raw_point_x, np.arange(mapping.pixel_left + 0.5, mapping.pixel_right, 1.0))
    for local in range(28):
        absolute = 100 + local
        x = mapping.raw_index_to_pixel(absolute)
        assert mapping.pixel_to_raw_index(x) == pytest.approx(absolute)
    outside = mapping.pixel_left - 0.5 if mapping.pixel_left >= 0.5 else mapping.pixel_right + 0.5
    if 0 <= outside < 240:
        assert np.isnan(mapping.pixel_to_raw_index(outside))
    else:
        with pytest.raises(ValueError, match="outside the canvas"):
            mapping.pixel_to_raw_index(outside)


@pytest.mark.parametrize("mode", [GX_FULL_240, GX_PARTIAL_120])
def test_ramp_pixel_projection_maps_back_to_exact_28_indices(mode):
    mapping = make_mapping(mode, "CENTER", window_start=17)
    pixel_time = mapping.pixel_to_original_time
    pixels = pixel_time.copy()
    projected = project_pixel_scores(pixels, mapping.valid_pixel_columns, mapping)
    assert projected.observed_mask.all()
    expected = np.arange(17, 45, dtype=np.float64)
    assert np.max(np.abs(projected.values - expected)) <= 0.057


def test_partial120_is_centered_and_has_four_point_four_pixels_per_time_gap():
    mapping = make_mapping(GX_PARTIAL_120, "CENTER")
    assert mapping.pixel_left == 60
    assert mapping.pixel_right == 180
    assert mapping.valid_pixel_columns.sum() == 120
    assert mapping.x_pixels_per_sample == pytest.approx(119 / 27)
    assert mapping.raw_point_x[0] == pytest.approx(60.5)
    assert mapping.raw_point_x[-1] == pytest.approx(179.5)


def test_full240_uses_pinned_axes_edges_and_explicit_half_pixel_edge_support():
    mapping = make_mapping(GX_FULL_240, "CENTER")
    assert mapping.valid_pixel_columns.all()
    assert mapping.raw_point_x[0] == 0
    assert mapping.raw_point_x[-1] == 240
    assert mapping.pixel_to_raw_index(0.5) == pytest.approx(27 * 0.5 / 240)
    assert mapping.pixel_to_raw_index(239.5) == pytest.approx(27 * 239.5 / 240)
    ramp = mapping.pixel_to_original_time.copy()
    values = project_pixel_scores(ramp, mapping.valid_pixel_columns, mapping)
    assert values.values[0] == pytest.approx(mapping.pixel_to_original_time[0])
    assert values.values[-1] == pytest.approx(mapping.pixel_to_original_time[-1])
    assert values.observed_mask.all()


def test_interpolation_does_not_bridge_a_missing_pixel_column():
    mapping = make_mapping(GX_FULL_240, "CENTER")
    times = mapping.pixel_to_original_time.copy()
    valid = mapping.valid_pixel_columns.copy()
    valid[9] = False
    times[9] = np.nan
    projection = project_pixel_scores(times, valid, mapping)
    # Source time 1 maps between pixel centers 8 and 9. One missing endpoint
    # invalidates that value; the algorithm does not jump to center 10.
    assert not projection.observed_mask[1]
    assert np.isfinite(projection.values[0])


def test_all_invalid_pixel_support_returns_28_unobserved_values():
    mapping = make_mapping(GX_FULL_240, "CENTER")
    projected = project_pixel_scores(
        np.full(240, np.nan), np.zeros(240, dtype=bool), mapping,
    )
    assert not projected.observed_mask.any()
    assert np.isnan(projected.values).all()


def test_overlap_means_are_on_original_time_indices_order_invariant_and_counted():
    windows = []
    for start, offset in ((0, 0.0), (3, 2.0), (6, 4.0)):
        mapping = make_mapping(GX_PAD_28, "CENTER", window_start=start)
        values = np.arange(28, dtype=np.float64) + offset
        valid = np.ones(28, dtype=bool)
        windows.append((mapping, values, valid))
    forward = aggregate_time_windows(windows, output_length=34)
    reverse = aggregate_time_windows(reversed(windows), output_length=34)
    assert np.array_equal(forward.support_count, reverse.support_count)
    assert np.array_equal(forward.observed_mask, reverse.observed_mask)
    assert np.array_equal(forward.values, reverse.values)
    assert forward.support_count[0] == 1
    assert forward.support_count[6] == 3
    assert forward.support_count[33] == 1
    assert not forward.observed_mask[34 - 1 + 1 :].any()
    assert np.isnan(forward.values[~forward.observed_mask]).all()


def test_overlap_projection_retains_holes_and_rejects_mixed_geometry():
    full = make_mapping(GX_FULL_240, "CENTER", window_start=0)
    mask = np.ones(28, dtype=bool)
    mask[4] = False
    score = np.arange(28, dtype=np.float64)
    score[~mask] = np.nan
    with_hole = aggregate_time_windows([(full, score, mask)], output_length=28)
    assert not with_hole.observed_mask[4]
    assert with_hole.support_count[4] == 0
    pad = make_mapping(GX_PAD_28, "CENTER", window_start=0)
    with pytest.raises(ValueError, match="share one rendering mode"):
        aggregate_time_windows([(full, score, mask), (pad, score, mask)], output_length=28)


def test_top_quarter_reduction_excludes_a_column_with_any_blank_row():
    support = np.ones((4, 240), dtype=bool)
    scores = np.tile(np.arange(240, dtype=np.float64), (4, 1))
    support[:, :28] = False
    scores[:, :28] = np.nan
    support[0, 120] = False
    scores[0, 120] = np.nan
    reduced, valid_columns = reduce_score_map(scores, support, top_fraction=0.25)
    assert not valid_columns[:28].any()
    assert not valid_columns[120]
    assert np.isnan(reduced[:28]).all()
    assert np.isnan(reduced[120])
    assert reduced[29] == pytest.approx(29.0)


def test_top_quarter_reduction_rejects_empty_height_and_nonfinite_fraction():
    with pytest.raises(ValueError, match="positive rows"):
        reduce_score_map(np.empty((0, 240)), np.empty((0, 240), dtype=bool))
    valid = np.ones(240, dtype=bool)
    score = np.ones((4, 240), dtype=np.float64)
    for fraction in (float("nan"), float("inf"), -float("inf"), 0.0, 1.01):
        with pytest.raises(ValueError, match="top_fraction"):
            reduce_score_map(score, valid, top_fraction=fraction)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"mode": GX_FULL_240, "placement": "LEFT"},
        {"mode": GX_PAD_28, "placement": "OTHER"},
        {"mode": "GX-AUTO-Y", "placement": "CENTER"},
    ],
)
def test_unknown_modes_and_placement_are_rejected(kwargs):
    with pytest.raises(ValueError):
        make_mapping(**kwargs)
