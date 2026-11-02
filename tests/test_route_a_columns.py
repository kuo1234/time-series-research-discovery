import numpy as np
import pytest

from tools.route_a_columns import (
    pool_aligned_columns,
    score_marginal_unpositioned,
    score_paired_columns,
)


def _one_hot_pair(left_index, right_index, *, width=3):
    pair = np.zeros((2, 14, width), dtype=np.float64)
    pair[0, :, left_index] = 1.0
    pair[1, :, right_index] = 1.0
    return pair


def test_pooling_preserves_the_14_column_axis_and_panel_row_order():
    grid = np.zeros((14, 14, 3), dtype=np.float64)
    for row in range(14):
        for col in range(14):
            grid[row, col] = [1.0, col + 1.0, float(row >= 7)]

    pooled = pool_aligned_columns(grid.reshape(196, 3))

    assert pooled.shape == (2, 14, 3)
    assert np.allclose(np.linalg.norm(pooled, axis=-1), 1.0)
    top = np.array([1, 1, 0], dtype=float)
    bottom = np.array([1, 14, 1], dtype=float)
    assert np.allclose(pooled[0, 0], top / np.linalg.norm(top))
    assert np.allclose(pooled[1, 13], bottom / np.linalg.norm(bottom))


@pytest.mark.parametrize(
    "bad_tokens",
    [np.ones((195, 4)), np.ones((196, 0)), np.full((196, 2), np.nan)],
)
def test_pooling_rejects_invalid_token_geometry_and_values(bad_tokens):
    with pytest.raises(ValueError):
        pool_aligned_columns(bad_tokens)


def test_shared_reference_detects_broken_pairing_while_marginal_control_does_not():
    refs = np.stack([_one_hot_pair(0, 0), _one_hot_pair(1, 1)])
    valid = _one_hot_pair(0, 0)
    recombined = _one_hot_pair(0, 1)

    assert score_paired_columns(valid, refs) == pytest.approx(0.0)
    assert score_paired_columns(recombined, refs) > 0.45
    assert score_paired_columns(recombined, refs, independent=True) == pytest.approx(0.0)
    assert score_marginal_unpositioned(recombined, refs) == pytest.approx(0.0)


def test_column_permutation_changes_alignment_score_but_preserves_unpositioned_shape():
    pair = np.zeros((2, 14, 14), dtype=np.float64)
    for col in range(14):
        pair[0, col, col] = 1.0
        pair[1, col, col] = 1.0
    refs = pair[None, ...]
    shifted = pair.copy()
    shifted[1] = np.roll(shifted[1], 1, axis=0)

    assert score_paired_columns(pair, refs) == pytest.approx(0.0)
    assert score_paired_columns(shifted, refs) > 0.45
    assert score_marginal_unpositioned(pair, refs) == pytest.approx(0.0)
    assert score_marginal_unpositioned(shifted, refs) == pytest.approx(0.0)


def test_scorers_reject_bad_shapes_zero_vectors_and_nonfinite_values():
    refs = np.stack([_one_hot_pair(0, 0)])
    with pytest.raises(ValueError, match="query must have shape"):
        score_paired_columns(np.ones((2, 13, 3)), refs)
    with pytest.raises(ValueError, match="zero descriptor"):
        score_paired_columns(np.zeros((2, 14, 3)), refs)
    bad_refs = refs.copy()
    bad_refs[0, 0, 0, 0] = np.inf
    with pytest.raises(ValueError, match="finite"):
        score_marginal_unpositioned(refs[0], bad_refs)
