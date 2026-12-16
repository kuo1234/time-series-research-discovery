import numpy as np

from calibration import (
    rank_cdf,
    split_ks_reliability,
    fuse,
    weight_from_reliability,
    z_calibrate,
)


def test_rank_cdf_ties_monotonic_and_scale_invariant():
    x = np.array([1.0, 2.0, 2.0, 3.0, 4.0])
    z = rank_cdf(x, cut=4)
    assert np.allclose(z[:4], [-0.3, 0.0, 0.0, 0.3])
    assert np.all(np.diff(z[:4]) >= 0)
    assert np.allclose(z, rank_cdf(7 * x + 11, cut=4))


def test_constant_and_empty_prefixes_are_unavailable():
    assert z_calibrate(np.ones(4), cut=3) is None
    assert rank_cdf(np.ones(4), cut=3) is None
    assert z_calibrate(np.arange(4.0), cut=0) is None
    assert rank_cdf(np.arange(4.0), cut=0) is None


def test_z_calibration_uses_iqr_then_std_fallback():
    calibrated = z_calibrate(np.array([0.0, 1.0, 2.0, 3.0]), cut=3)
    assert np.allclose(calibrated, [-1.0, 0.0, 1.0, 2.0])
    sparse = np.r_[np.zeros(100), 10.0]
    calibrated_sparse = z_calibrate(sparse, cut=len(sparse))
    assert calibrated_sparse is not None
    assert np.isfinite(calibrated_sparse).all()


def test_split_half_ks_reliability_is_bounded_and_short_prefix_is_zero():
    assert split_ks_reliability(np.tile(np.arange(30.0), 2)) == 1.0
    shifted = split_ks_reliability(np.r_[np.arange(30.0), np.arange(30.0) + 60])
    assert 0.0 <= shifted < 1.0
    assert split_ks_reliability(np.arange(59.0)) == 0.0


def test_reliability_weights_keep_at_least_half_for_b0():
    assert weight_from_reliability(0.5, 0.5) == 0.25
    assert weight_from_reliability(1.0, 0.0) == 0.0
    assert weight_from_reliability(0.0, 1.0) == 0.5
    assert weight_from_reliability(0.0, 0.0) == 0.0


def test_fusion_uses_b0_when_branch_point_is_missing():
    fused = fuse(
        np.array([1.0, 2.0, np.nan]),
        np.array([3.0, np.nan, 4.0]),
        branch_weight=0.25,
    )
    assert np.allclose(fused[:2], [1.5, 2.0])
    assert np.isnan(fused[2])


if __name__ == "__main__":
    for test in (
        test_rank_cdf_ties_monotonic_and_scale_invariant,
        test_constant_and_empty_prefixes_are_unavailable,
        test_z_calibration_uses_iqr_then_std_fallback,
        test_split_half_ks_reliability_is_bounded_and_short_prefix_is_zero,
        test_reliability_weights_keep_at_least_half_for_b0,
        test_fusion_uses_b0_when_branch_point_is_missing,
    ):
        test()
    print("6 calibration tests passed")
