import hashlib
import json
from pathlib import Path

import numpy as np
from calibration import (
    rank_cdf,
    split_ks_reliability,
    fuse,
    weight_from_reliability,
    z_calibrate,
)
from run import expected_events

HERE = Path(__file__).resolve().parent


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


def test_part_e_reproduction_filter_only_keeps_b0_and_z50_rows():
    rows = [
        {"id": "001", "region": "main", "system": "B0"},
        {"id": "001", "region": "main", "system": "mean+W6"},
        {"id": "001", "region": "main", "system": "mean+PERM"},
        {"id": "134", "region": "main", "system": "B0"},
        {"id": "001", "region": "C", "system": "B0"},
    ]
    selected = expected_events(rows)
    assert set(selected) == {("001", "B0"), ("001", "mean+W6")}


def test_manifest_binds_calibration_code_evalx_and_data_identity():
    manifest = json.loads((HERE / "out/manifest.json").read_text())
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    edir = HERE.parent.parent / "S12_FUSE/E"
    archive = json.loads((edir / "archive.json").read_text())
    assert manifest["manifest_writer_sha256"] == sha(HERE / "run.py")
    assert manifest["calibration_py_sha256"] == sha(HERE / "calibration.py")
    assert manifest["evalx_py_sha256"] == sha(HERE.parent / "A/evalx.py")
    identity = manifest["data_identity"]
    assert identity["archive_json_sha256"] == manifest["archive_json_sha256"]
    assert identity["archive_json_sha256"] == sha(edir / "archive.json")
    assert identity["events_csv_sha256"] == manifest["events_csv_sha256"]
    assert identity["events_csv_sha256"] == sha(edir / "events.csv")
    assert identity["points_sha256"] == manifest["points_sha256_expected_and_verified"]
    assert identity["points_sha256"] == archive["points_sha256"]
    assert identity["sample_ids"] == manifest["sample_ids"]
    assert identity["E"] == 1
    assert identity["systems"] == ["B0", "W6"]


if __name__ == "__main__":
    for test in (
        test_rank_cdf_ties_monotonic_and_scale_invariant,
        test_constant_and_empty_prefixes_are_unavailable,
        test_z_calibration_uses_iqr_then_std_fallback,
        test_split_half_ks_reliability_is_bounded_and_short_prefix_is_zero,
        test_reliability_weights_keep_at_least_half_for_b0,
        test_fusion_uses_b0_when_branch_point_is_missing,
        test_part_e_reproduction_filter_only_keeps_b0_and_z50_rows,
        test_manifest_binds_calibration_code_evalx_and_data_identity,
    ):
        test()
    print("8 calibration tests passed")
