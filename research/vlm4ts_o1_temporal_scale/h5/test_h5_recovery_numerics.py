from __future__ import annotations

import importlib.util
import pathlib

import numpy as np
import pytest

HERE = pathlib.Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("h5_recovery_numerics_test", HERE / "h5_recovery_numerics.py")
assert SPEC and SPEC.loader
numerics = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(numerics)


def test_zero_based_mask_ids_use_upstream_one_based_lookup_and_last_pixel_is_zero_over_zero():
    # Transposed rows are mask-patch ID sets. Source checks idx + 1, so IDs
    # zero through seven support output pixels 0 through 6; output ID 225 has
    # no match in the final [14,14] location.
    mask = np.array([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=np.float32)
    support, counts = numerics.mask_support(mask)
    assert support.shape == (15, 15)
    assert support.ravel().tolist()[:8] == [True] * 7 + [False]
    assert counts[14, 14] == 0
    assert counts[0, 0] == 1


def test_nan_is_allowed_only_at_unsupported_harmonic_positions_and_parity_is_aggregate():
    support = np.ones((15, 15), dtype=bool)
    support[14, 14] = False
    left = np.ones((1, 15, 15), dtype=np.float64)
    right = np.ones((1, 15, 15), dtype=np.float64)
    left[0, 14, 14] = np.nan
    right[0, 14, 14] = np.nan
    result = numerics.compare_raw_branch(left, right, support, "large", 1e-8)
    assert result["pass"] is True
    assert result["finite_count"] == 224
    assert len(result["support_sha256"]) == 64
    assert "values" not in result

    right[0, 14, 14] = 0.0
    assert numerics.compare_raw_branch(left, right, support, "large", 1e-8)["pass"] is False
    right[0, 14, 14] = np.nan
    right[0, 0, 0] = np.nan
    assert numerics.compare_raw_branch(left, right, support, "large", 1e-8)["pass"] is False
    right[0, 14, 14] = np.inf
    assert numerics.compare_raw_branch(left, right, support, "large", 1e-8)["pass"] is False


def test_bilinear_validity_marks_every_output_touching_an_unsupported_pixel():
    source = np.ones((2, 2), dtype=bool)
    source[1, 1] = False
    output = numerics.bilinear_valid_support(source, (8, 8))
    assert output.shape == (8, 8)
    assert output[0, 0]
    assert not output[2, 2]
    assert not output[-1, -1]


def test_time_support_requires_both_interpolation_endpoints():
    result = numerics.diagnostic_time_support(
        np.array([True, False]), view=0, n_windows=2, T=3,
        pixel_width=2, pixel_step=1, time_width=2, time_step=1,
    )
    assert result.tolist() == [False, False, False]


def test_infinite_values_and_wrong_shape_are_rejected():
    support = np.ones((15, 15), dtype=bool)
    actual = np.ones((1, 15, 15), dtype=np.float64)
    expected = actual.copy()
    actual[0, 0, 0] = np.inf
    assert numerics.compare_raw_branch(actual, expected, support, "large", 1e-8)["pass"] is False
    assert numerics.compare_raw_branch(actual[:, :14], expected[:, :14], support, "large", 1e-8)["pass"] is False
    assert numerics.compare_raw_branch(actual.astype(np.float32), expected, support, "large", 1e-8)["pass"] is False
    with pytest.raises(ValueError):
        numerics.mask_support(np.ones(15))
    invalid_mask = np.array([[225.0]])
    with pytest.raises(ValueError, match="fixed zero-based"):
        numerics.mask_support(invalid_mask)


def test_branch_nan_propagates_through_bilinear_and_invalidates_top_fraction_column():
    raw_support = np.ones((15, 15), dtype=bool)
    raw_support[14, 14] = False
    resized_support = numerics.bilinear_valid_support(raw_support, (240, 240))
    column_support = numerics.top_fraction_column_support(resized_support, 0.25)
    assert resized_support.shape == (240, 240)
    assert column_support[0]
    assert not column_support[-1]
    assert np.count_nonzero(~column_support) > 0
    with pytest.raises(ValueError, match="top-fraction validity"):
        numerics.top_fraction_column_support(resized_support, 0.0)
