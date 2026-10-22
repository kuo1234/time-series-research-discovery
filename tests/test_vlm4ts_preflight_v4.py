import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location('preflight_v4', ROOT/'experiments/vlm4ts_g0/preflight_v4.py')
pre = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pre)


@pytest.fixture
def inputs():
    cfg = {'channels': 3, 'ar_phi': .6, 'coupling': .8, 'normal_lag_per_channel': 4,
        'relation_roll': 56, 'test_points': 4096, 'relation_event_starts': [1024],
        'event_length': 1024, 'window_size': 224, 'stride': 56}
    return cfg, {'seed': 8917, 'normal': 'lagged', 'injection': 'independent_segment'}


def test_v4_injection_meets_relation_marginal_psd_and_channel_invariants(inputs):
    cfg, case = inputs
    test, evidence = pre.inject_relation(cfg, case)
    assert evidence['lag_corr_change'] >= .20
    assert evidence['marginal_sorted_max_abs'] <= 1e-9
    assert evidence['psd_relative_l2'] <= .05
    assert evidence['unchanged_other_channels_max_abs'] == 0
    assert evidence['local_valid_window_count'] > 0
    assert len(evidence['local_feature_max_abs_shift_mean_std_psd']) == 3
    assert test.shape == (cfg['test_points'], cfg['channels'])


def test_v4_rejects_injection_with_no_relation_change(inputs, monkeypatch):
    cfg, case = inputs
    monkeypatch.setattr(pre, 'phase_surrogate', lambda x, rng: x.copy())
    with pytest.raises(ValueError, match='injection invariant failed'):
        pre.inject_relation(cfg, case)


def test_v4_rejects_injection_that_changes_other_channels(inputs, monkeypatch):
    cfg, case = inputs
    before = pre.series(1024, cfg, case['seed']+200, case['normal'])
    after = before.copy()
    after[:, 1] = pre.phase_surrogate(before[:, 1], np.random.default_rng(case['seed']+3000))
    after[:, 2] += 1
    with pytest.raises(ValueError, match='injection invariant failed'):
        pre.validate_relation(before, after, cfg['normal_lag_per_channel'])
