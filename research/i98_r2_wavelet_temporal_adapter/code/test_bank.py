import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from bank import FeatureScale, WIDTHS, fit_scale, profile, representations


@pytest.mark.parametrize("location", [0, 50, 99])
def test_impulse_window_coefficients_and_padding(location):
    x = np.zeros(100)
    x[location] = 1
    arms = representations(x)
    assert tuple(arms) == ("HAAR", "DILATED", "FIR", "RAW", "DIFF", "ROLL")
    for band, width in enumerate(WIDTHS):
        half = width // 2
        offsets = np.arange(1 - half, half + 1)
        windows = x[np.clip(np.arange(len(x))[:, None] + offsets, 0, len(x) - 1)]
        step_weights = np.r_[-np.ones(half), np.ones(half)]
        endpoint_weights = np.eye(1, width, width - 1)[0] - np.eye(1, width)[0]
        slope_weights = offsets - 0.5
        for arm, weights in (
            ("HAAR", step_weights),
            ("DILATED", endpoint_weights),
            ("FIR", slope_weights),
        ):
            expected = windows @ (weights / np.linalg.norm(weights))
            assert_allclose(arms[arm][:, band], expected, atol=1e-15)
    assert_array_equal(arms["RAW"][:, 0], x)
    assert_array_equal(arms["DIFF"][:, 0], arms["DILATED"][:, 0])
    assert_array_equal(arms["DIFF"][:, 0], arms["HAAR"][:, 0])
    assert_array_equal(arms["DIFF"][:, 0], arms["FIR"][:, 0])
    assert_allclose(arms["ROLL"][:, 0], x - windows.mean(axis=1))


def test_step_sign_alignment_translation_and_amplitude():
    x = np.zeros(180)
    x[60:] = 1
    y = np.zeros(180)
    y[71:] = 1
    arms = representations(x)
    shifted = representations(y)
    rescaled = representations(17.0 - 3.0 * x)
    for arm in ("HAAR", "DILATED", "FIR", "ROLL"):
        assert_allclose(rescaled[arm], -3.0 * arms[arm], atol=1e-15)
        assert_allclose(shifted[arm][11:], arms[arm][:-11], atol=1e-15)
    for arm in ("HAAR", "DILATED", "FIR"):
        assert np.all(arms[arm] >= 0)
        assert_allclose(arms[arm][59], arms[arm].max(axis=0))
        assert_array_equal(arms[arm][:40], 0)
        assert_array_equal(arms[arm][80:], 0)
    assert_allclose(arms["HAAR"][59], np.sqrt(WIDTHS) / 2)


def test_recursive_haar_reconstruction_and_energy_of_one_dyadic_block():
    x = np.random.default_rng(32).normal(size=100)
    haar = representations(x)["HAAR"]
    start, end = 19, 51
    values = np.array([x[start:end].sum() / np.sqrt(end - start)])
    energy = np.square(values).sum()
    # Read one nonoverlapping basis from the overlapping detail bank.
    for band, width in reversed(tuple(enumerate(WIDTHS))):
        rows = np.arange(start + width // 2 - 1, end, width)
        details = haar[rows, band]
        energy += np.square(details).sum()
        values = np.column_stack((values - details, values + details)).ravel() / np.sqrt(2)
    assert_allclose(values, x[start:end], atol=1e-14)
    assert_allclose(energy, np.square(x[start:end]).sum(), atol=1e-14)


def test_chirp_energy_switches_haar_scales():
    t = np.arange(4096)
    x = np.sin(2 * np.pi * (0.01 * t + 0.32 * t**2 / (2 * t.size)))
    arms = representations(x)
    for name in ("HAAR", "DILATED", "FIR"):
        early = np.square(arms[name][64:256]).mean(axis=0)
        late = np.square(arms[name][-256:-64]).mean(axis=0)
        assert early[-1] > early[0]
        assert late[0] > late[-1]
    assert abs(np.square(x[64:256]).mean() - np.square(x[-256:-64]).mean()) < 0.02


def test_scale_fallback_sparse_constant_and_near_constant():
    features = np.column_stack(
        (
            [0.0, 1.0, 2.0, 3.0, 100.0],
            [0.0, 0.0, 0.0, 0.0, 10.0],
            np.full(5, 9.0),
            [1.0, 1.0, 1.0, np.nextafter(1.0, 2.0), np.nextafter(1.0, 2.0)],
        )
    )
    fitted = fit_scale(features)
    assert fitted.method == ("mad", "rms", "unit", "unit")
    assert_allclose(fitted.center, [2.0, 0.0, 9.0, 1.0])
    assert_allclose(fitted.scale, [1.4826, 10 / np.sqrt(5), 1.0, 1.0])
    assert profile(features[:, 1], gap=1)[-1] > 0
    assert_array_equal(profile(features[:, 2], gap=1), np.zeros(5))
    assert np.max(profile(features[:, 3], gap=1)) <= np.finfo(np.float64).eps


def _brute_force(features, gap, k, scale):
    scaled = (features - scale.center) / scale.scale
    scores = []
    for t, row in enumerate(scaled):
        distances = [
            np.linalg.norm(row - reference)
            for j, reference in enumerate(scaled)
            if j != t and abs(t - j) >= gap
        ]
        scores.append(np.mean(sorted(distances)[:k]) if len(distances) >= k else np.nan)
    return np.array(scores)


@pytest.mark.parametrize("gap,k", [(0, 1), (33, 3), (65, 3), (120, 5)])
def test_profile_matches_brute_force_with_temporal_ties(gap, k):
    t = np.arange(130)
    features = np.stack((t // 3, np.round(np.sin(t / 10), 1)), axis=1)
    features[40:80] = features[40]
    fitted = fit_scale(features)
    expected = _brute_force(features, gap, k, fitted)
    assert_allclose(profile(features, gap=gap, k=k), expected, atol=1e-14)
    assert_array_equal(profile(features, gap=gap, k=k), profile(features, gap=gap, k=k))


def test_profile_default_exclusion_and_external_reference_scale():
    x = np.arange(481, dtype=np.float64)
    fitted = FeatureScale(np.array([0.0]), np.array([1.0]), ("unit",))
    scores = profile(x, scale=fitted)
    assert_array_equal(scores[[0, -1]], [241.0, 241.0])
    assert np.isnan(scores[240])
    assert_allclose(profile(x * 2, scale=fitted), scores * 2)
    assert_allclose(profile(x * 2 + 100), profile(x), atol=1e-14)
    for features in representations(x).values():
        assert_array_equal(np.isnan(profile(features)), np.isnan(scores))


def test_short_or_invalid_series_fail_closed():
    assert profile(np.empty((0, 2))).size == 0
    assert np.isnan(profile(np.arange(10))).all()
    assert np.isnan(profile(np.arange(3), gap=1)).all()
    for arm, values in representations([4.0]).items():
        if arm != "RAW":
            assert_array_equal(values, 0)
        assert np.isnan(profile(values)).all()
    for invalid in ([np.nan, 1.0], [np.inf], np.empty((1, 0))):
        with pytest.raises(ValueError):
            profile(invalid)
    for invalid in ([np.nan], [], [[0.0]]):
        with pytest.raises(ValueError):
            representations(invalid)
    with pytest.raises(ValueError, match="invalid FeatureScale"):
        profile(np.ones(10), gap=1, scale=fit_scale(np.ones((10, 2))))
