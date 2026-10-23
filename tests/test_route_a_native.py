import numpy as np
import pytest

from tools.route_a_native import (
    finish_native_score_window,
    prepare_native_memory,
    score_native_multiscale,
    score_native_with_memory,
)


def test_native_score_is_zero_for_identical_nonzero_memory_tokens():
    tokens = np.ones((196, 3), dtype=np.float64)
    score = score_native_multiscale(tokens, np.stack([tokens, tokens]))

    assert score.shape == (14, 14)
    assert np.allclose(score, 0.0)


def test_prepared_memory_matches_compatibility_wrapper():
    rng = np.random.default_rng(481)
    references = rng.normal(size=(4, 196, 8))
    query = rng.normal(size=(196, 8))

    prepared = prepare_native_memory(references)
    assert np.allclose(
        score_native_with_memory(query, prepared),
        score_native_multiscale(query, references),
    )


def test_finish_window_upsamples_then_averages_top_56_rows_per_column():
    patch_map = np.zeros((14, 14), dtype=np.float64)
    patch_map[-1, :] = 1.0
    result = finish_native_score_window(patch_map)

    assert result.shape == (224,)
    assert result[0] == pytest.approx(2.0 / 7.0)
    assert np.all(np.diff(result) >= 0)
    assert result[-1] == pytest.approx(2.0 / 7.0)


@pytest.mark.parametrize("agg_percent", [0.0, 1.1, np.nan])
def test_finish_window_rejects_invalid_aggregation_fraction(agg_percent):
    with pytest.raises(ValueError, match="agg_percent"):
        finish_native_score_window(np.zeros((14, 14)), agg_percent=agg_percent)


def test_native_score_uses_lower_median_for_even_memory_size():
    # For the patch scale's one-token-per-position memory, the official torch
    # median selects the lower row (zero), rather than NumPy's averaged median.
    low = np.zeros((196, 2), dtype=np.float64)
    high = np.zeros((196, 2), dtype=np.float64)
    low[:, 0] = 1.0
    high[:, 1] = 1.0
    query = high.copy()

    # The patch-scale lower median is zero, so cosine is zero. The source's
    # idx+1 mask lookup also leaves final patch index 195 without a group.
    score = score_native_multiscale(query, np.stack([low, high]))
    expected = np.full((14, 14), 0.5)
    expected[-1, -1] = 0.5 / 3.0
    assert np.allclose(score, expected)


@pytest.mark.parametrize(
    ("query", "references"),
    [
        (np.ones((195, 2)), np.ones((1, 196, 2))),
        (np.ones((196, 2)), np.ones((0, 196, 2))),
        (np.ones((196, 2)), np.ones((1, 196, 3))),
        (np.ones((196, 2)), np.full((1, 196, 2), np.nan)),
    ],
)
def test_native_score_rejects_invalid_tokens(query, references):
    with pytest.raises(ValueError):
        score_native_multiscale(query, references)
