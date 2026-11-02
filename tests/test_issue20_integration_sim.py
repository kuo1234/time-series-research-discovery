import importlib.util
from pathlib import Path

import numpy as np

MODULE = Path(__file__).parents[1] / "research" / "issue20_integration_design" / "simulate.py"
spec = importlib.util.spec_from_file_location("issue20_integration_sim", MODULE)
sim = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sim)


def test_context_descriptor_uses_flanks_only():
    left = np.arange(32, dtype=float)
    right = np.arange(32, dtype=float) + 40
    center = np.zeros(17)
    a = sim.context_descriptor(left, center, right, use_fft=True)
    b = sim.context_descriptor(left, center + 10000, right, use_fft=True)
    np.testing.assert_array_equal(a, b)


def test_empirical_tail_p_is_conservative_on_ties():
    calibration = np.array([1.0, 2.0, 2.0, 3.0])
    assert sim.empirical_tail_p(2.0, calibration) == 0.8
    assert sim.empirical_tail_p(4.0, calibration) == 0.2


def test_realizations_are_deterministic_but_seed_separated():
    a = sim.make_realization(202610250, "point")
    b = sim.make_realization(202610250, "point")
    c = sim.make_realization(202610251, "point")
    np.testing.assert_array_equal(a.values, b.values)
    np.testing.assert_array_equal(a.labels, b.labels)
    assert not np.array_equal(a.values, c.values)


def test_scoring_is_finite_and_has_no_label_input():
    reference = sim.make_normal_series(1, 512)
    model = sim.fit_model(reference, width=17, variant="conditional")
    scores = sim.score_windows(model, sim.make_normal_series(2, 160), variant="conditional")
    assert scores.shape == (160 - 128,)
    assert np.isfinite(scores).all()


def test_reference_calibration_and_test_use_distinct_seed_streams():
    assert set(sim.SEEDS).isdisjoint(sim.REFERENCE_SEEDS)
    assert set(sim.SEEDS).isdisjoint(sim.CALIBRATION_SEEDS)
    assert set(sim.REFERENCE_SEEDS).isdisjoint(sim.CALIBRATION_SEEDS)
    assert set(sim.REGIME_CONTROL_SEEDS).isdisjoint(sim.SEEDS)
    assert set(sim.REGIME_CONTROL_SEEDS).isdisjoint(sim.REFERENCE_SEEDS)
    assert set(sim.REGIME_CONTROL_SEEDS).isdisjoint(sim.CALIBRATION_SEEDS)


def test_synthetic_anomaly_durations_match_frozen_families():
    expected = {"level": 48, "inversion": 48, "frequency": 64, "omission": 32}
    for family, duration in expected.items():
        assert int(sim.make_realization(17, family).labels.sum()) == duration
    assert int(sim.make_realization(17, "repeated").labels.sum()) == 72
    assert not np.array_equal(sim.make_realization(17, "clean").values,
                              sim.make_realization(17, "regime").values)


def test_descriptor_cache_preserves_raw_scores_and_calibration_pvalues():
    ref = sim.make_normal_series(101, 768)
    cal = sim.make_normal_series(102, 256)
    test = sim.make_realization(103, "level")
    for width in sim.WIDTHS:
        for variant in ("conditional", "global", "random", "time_only"):
            sim._DESCRIPTOR_CACHE.clear()
            model = sim.fit_model(ref, width, variant)
            raw_cal = sim.score_windows(model, cal, variant)
            raw_test = sim.score_windows(model, test.values, variant)
            pvalues = np.asarray([sim.empirical_tail_p(float(x), raw_cal) for x in raw_test])

            # Repeat identical inputs to exercise cache hits before clearing it.
            entries_after_miss = len(sim._DESCRIPTOR_CACHE)
            hit_cal = sim.score_windows(model, cal, variant)
            hit_test = sim.score_windows(model, test.values, variant)
            assert len(sim._DESCRIPTOR_CACHE) == entries_after_miss
            np.testing.assert_array_equal(raw_cal, hit_cal)
            np.testing.assert_array_equal(raw_test, hit_test)
            hit_p = np.asarray([sim.empirical_tail_p(float(x), hit_cal) for x in hit_test])
            np.testing.assert_array_equal(pvalues, hit_p)

            sim._DESCRIPTOR_CACHE.clear()
            uncached_model = sim.fit_model(ref, width, variant)
            uncached_cal = sim.score_windows(uncached_model, cal, variant)
            uncached_test = sim.score_windows(uncached_model, test.values, variant)
            uncached_p = np.asarray([sim.empirical_tail_p(float(x), uncached_cal)
                                     for x in uncached_test])
            np.testing.assert_array_equal(raw_cal, uncached_cal)
            np.testing.assert_array_equal(raw_test, uncached_test)
            np.testing.assert_array_equal(pvalues, uncached_p)
