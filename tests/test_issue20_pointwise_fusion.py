import importlib.util
from pathlib import Path

import numpy as np

MODULE = Path(__file__).parents[1] / "research" / "issue20_integration_design" / "pointwise_fusion.py"
spec = importlib.util.spec_from_file_location("issue20_pointwise_fusion", MODULE)
fusion = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fusion)


def test_split_streams_are_disjoint_and_fixed():
    assert len(fusion.TRAIN_SEEDS) == 16
    assert len(fusion.VALIDATION_SEEDS) == 6
    assert len(fusion.TEST_SEEDS) == 12
    assert not (set(fusion.TRAIN_SEEDS) & set(fusion.VALIDATION_SEEDS))
    assert not (set(fusion.TRAIN_SEEDS) & set(fusion.TEST_SEEDS))
    assert not (set(fusion.VALIDATION_SEEDS) & set(fusion.TEST_SEEDS))
    for seeds in (fusion.TRAIN_SEEDS, fusion.VALIDATION_SEEDS, fusion.TEST_SEEDS):
        refs = {seed + 1_000_000 for seed in seeds}
        cals = {seed + 2_000_000 for seed in seeds}
        assert not (set(seeds) & refs or set(seeds) & cals or refs & cals)


def test_signed_log_transform_preserves_unbounded_values():
    raw = np.array([[-10.], [0.], [10.]])
    transformed = fusion._transform(raw, np.array([0.]), np.array([1.]))
    assert transformed[0, 0] < 0 < transformed[2, 0]
    assert transformed[2, 0] > np.log1p(4.)
    assert np.isfinite(transformed).all()


def test_channel_scaler_is_fitted_from_each_seed_calibration():
    a = np.array([[1., 3.], [3., 7.]])
    b = np.array([[10., 1.], [14., 5.]])
    mu_a, sd_a = fusion._calibration_params(a)
    mu_b, sd_b = fusion._calibration_params(b)
    np.testing.assert_allclose(mu_a, [2., 5.])
    np.testing.assert_allclose(mu_b, [12., 3.])
    assert not np.array_equal(mu_a, mu_b)
    assert (sd_a > 0).all() and (sd_b > 0).all()


def test_empirical_tail_and_alarm_threshold_ties_are_conservative():
    cal = np.array([1., 2., 2., 3.])
    np.testing.assert_allclose(fusion._tail(np.array([2., 4.]), cal), [4/5, 1/5])
    threshold = fusion._threshold(np.arange(100.))
    assert threshold == 99.
    assert not (np.array([threshold]) > threshold).any()


def test_frozen_baselines_keep_raw_local_and_local_global_continuous_max():
    raw = np.array([[3., 1., 2., 4., 8., 7., 6.], [1., 4., 3., 2., 8., 7., 6.]])
    scores = fusion._scores(raw, raw, {}, raw)
    np.testing.assert_array_equal(scores["local_raw"], raw[:, 0])
    # Only local plus global channels contribute; conditional spikes do not.
    expected = np.max((raw[:, :4] - raw[:, :4].mean(axis=0)) / raw[:, :4].std(axis=0), axis=1)
    np.testing.assert_array_equal(scores["continuous_max"], expected)


def test_head_ablation_columns_match_preregistered_channels():
    assert fusion.HEAD_FEATURES["local_only"] == (0,)
    assert fusion.HEAD_FEATURES["local_global_head"] == (0, 1, 2, 3)
    assert fusion.HEAD_FEATURES["local_conditional_head"] == (0, 4, 5, 6)
    assert fusion.HEAD_FEATURES["full_head"] == tuple(range(7))
    assert fusion.MODEL_CONFIG["l2_regularization"] == 1.


def test_event_hit_fraction_counts_each_inclusive_event_once():
    labels = np.zeros(100, dtype=bool)
    labels[10:12] = True
    labels[40:42] = True
    labels[70:72] = True
    scores = np.zeros(100)
    scores[10] = 2.
    assert fusion._event_hit_fraction(labels, scores) == 1 / 3


def test_scoring_has_no_label_input():
    import inspect
    assert "labels" not in inspect.signature(fusion._scores).parameters


def test_evaluator_keeps_control_ap_missing_without_dropping_alarm_metrics(tmp_path):
    import json

    path = tmp_path / "scores.json"
    rows = []
    for split in ("validation", "test"):
        for family in (*fusion.FAMILIES, *fusion.CONTROLS):
            for method in fusion.METHODS:
                labels = [0] * 10 if family in fusion.CONTROLS else [1, 1] + [0] * 8
                rows.append({"split": split, "seed": 330000, "family": family,
                             "method": method, "scores": list(range(10)),
                             "threshold": 8.0, "labels": labels})
    path.write_text(json.dumps(rows))
    metrics = fusion.evaluate(path)
    assert metrics["per_family"]["clean"]["full_head"]["ap"] is None
    assert metrics["per_family"]["clean"]["full_head"]["normal_fpr"] == .1
    assert metrics["gates"]["control_fpr_by_family"]["clean"] == .1


def test_pointwise_channels_align_to_frozen_common_valid_centers():
    reference = fusion.sim.make_normal_series(71, 512)
    sample = fusion.sim.make_realization(72, "point").values[:256]
    scores = fusion._raw_channels(sample, reference)
    assert scores.shape == (256 - 128, 7)
    assert np.isfinite(scores).all()


def test_heads_train_from_explicit_feature_matrix_and_labels_only():
    x = np.arange(140, dtype=float).reshape(20, 7)
    y = np.array([0] * 16 + [1] * 4, dtype=np.int8)
    heads = fusion._fit_heads(x, y)
    assert set(heads) == {"local_only", "local_global_head", "local_conditional_head", "full_head"}
    assert all(np.isfinite(model.predict_proba(x[:, indices])).all()
               for model, indices in heads.values())
