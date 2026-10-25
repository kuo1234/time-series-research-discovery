"""Handmade numerical/99500-development fixtures; no models or scientific splits."""
import importlib.util
from pathlib import Path
from collections import Counter
import numpy as np
import pytest

ROOT = Path(__file__).parents[1] / 'research/issue20_integration_design'


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / (name+'.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


c = load('p07_contract_draft')
g = load('p07_generator_draft')


@pytest.mark.parametrize('values', [np.ones(880), np.r_[np.zeros(600), np.arange(280.)],
                                   np.linspace(-1e-8, 1e-8, 880)])
def test_reject_constant_majority_ties_near_zero_mad(values):
    with pytest.raises(c.CustomScaleIneligible, match='MAD_SCALE_TOO_SMALL') as err:
        c.fit_operator_context(np.linspace(-1, 1, 896), np.pad(values, 8, mode='edge'))
    assert 'mad' in err.value.audit
    assert err.value.audit['reject_reason'] == 'MAD_SCALE_TOO_SMALL'


def test_allowed_quantization_is_audited_not_unconditionally_rejected():
    fit = c.fit_scale(np.repeat(np.linspace(.01, .99, 10), 88))
    assert fit['unique_count'] == 10
    assert fit['unique_fraction'] == pytest.approx(10/880)
    assert fit['max_equal_fraction'] == pytest.approx(.1)
    assert np.isfinite(fit['max_abs_standardized'])


@pytest.mark.parametrize('bad', [np.nan, np.inf, -np.inf])
def test_nonfinite_is_rejected_for_all_operators(bad):
    fit = c.fit_operator_context(np.linspace(-1, 1, 896), np.linspace(.01, .99, 896))
    a = np.linspace(-1, 1, 896); a[20] = bad
    with pytest.raises(c.CustomScaleIneligible, match='NONFINITE'):
        c.score_operators(a, np.linspace(.01, .99, 896), fit)


def test_extreme_magnitude_rejected_without_clipping():
    fit = c.fit_scale(np.linspace(-1, 1, 880))
    with pytest.raises(c.CustomScaleIneligible, match='MAGNITUDE'):
        c.normalize(fit, np.full(896, 1e308))
    with pytest.raises(c.CustomScaleIneligible, match='OVERFLOW') as err:
        c.fit_scale(np.r_[np.full(440, -1e308), np.full(440, 1e308)])
    assert err.value.audit['unique_count'] == 2
    assert err.value.audit['max_equal_fraction'] == .5
    assert err.value.audit['nonfinite_statistic_fields']
    assert all(err.value.audit[name] is None for name in err.value.audit['nonfinite_statistic_fields'])


def test_point_prominence_uses_exactly_sixteen_neighbors_and_excludes_center():
    l = np.zeros(896); f = np.zeros(896); l[40] = 100
    result = c.fuse(l, f, hard_cutoff=2)
    assert result['D'][32] == 100
    assert result['w'][32] == pytest.approx(1/101)
    assert result['scores']['candidate'][32] == pytest.approx(10000/101)
    assert result['scores']['hardgate'][32] == 100
    # Eight distinct values on each side, center excluded: median of 0..15=7.5.
    l[32:40] = np.arange(8); l[41:49] = np.arange(8, 16)
    assert c.prominence(l)[32] == pytest.approx(92.5)


def test_common_mask_and_finite_extreme_convex_outputs():
    result = c.fuse(np.full(896, -1e6), np.full(896, 1e6), hard_cutoff=0)
    assert set(result['scores']) == set(c.OPERATORS)
    assert all(a.shape == (880,) and np.isfinite(a).all() for a in result['scores'].values())
    np.testing.assert_array_equal(result['scores']['candidate'], result['scores']['fusion_only'])
    with pytest.raises(ValueError, match='896'):
        c.fuse(np.zeros(895), np.zeros(896), hard_cutoff=0)


def test_hard_cutoff_fitted_only_on_scale_cal_not_query():
    a = np.linspace(-1, 1, 896); b = np.linspace(.01, .99, 896)
    context = c.fit_operator_context(a, b)
    saved = context['hard_cutoff']
    query = a.copy(); query[40] = 100
    scores = c.score_operators(query, b, context)
    assert context['hard_cutoff'] == saved
    assert scores['scores']['candidate'].shape == (880,)
    assert scores['normalization_audit']['local']['max_abs_standardized'] > 1


def test_single_joint_alarm_threshold_and_strict_ties():
    score = np.arange(880, dtype=float)
    threshold = c.joint_threshold(score)
    assert threshold == np.quantile(score, .99, method='higher')
    assert not (threshold > threshold)
    assert int((score > threshold).sum()) == 8


@pytest.mark.parametrize('low,high,expected', [(-.02,.01,'PASS'),(-.03,-.02,'INCONCLUSIVE'),
    (-.04,-.02001,'FAIL'),(None,.1,'INCONCLUSIVE'),(np.nan,.1,'INCONCLUSIVE'),(.2,.1,'INCONCLUSIVE')])
def test_noninferiority_ci_boundaries(low, high, expected):
    assert c.classify_ci(low, high, -.02) == expected


def test_plans_strata_and_stream_identities_without_rng_or_series(monkeypatch):
    monkeypatch.setattr(g.np.random, 'default_rng', lambda *_: pytest.fail('plan drew RNG'))
    confirm, validation = g.plan('confirm'), g.plan('validation')
    assert [r['seed'] for r in confirm] == list(range(350000,350024))
    assert [r['seed'] for r in validation] == list(range(360000,360012))
    assert Counter(r['stratum'] for r in confirm) == dict.fromkeys(range(12),2)
    assert Counter(r['stratum'] for r in validation) == dict.fromkeys(range(12),1)
    assert {r['period'] for r in confirm}.isdisjoint(r['period'] for r in validation)
    ids = [r['seed']+offset*1_000_000 for r in (*confirm,*validation) for offset in range(1,8)]
    assert len(ids) == len(set(ids))
    assert g.source_sha256() == g.P06_SOURCE_SHA256
    for row in (*confirm,*validation):
        with pytest.raises(RuntimeError,match='disabled'):
            g.generate_episode(row, allow_scientific=True)


def test_only_fixture99500_constructed_no_model_or_forward(monkeypatch):
    monkeypatch.setattr(g.p06, 'load_frozen_model', lambda *_: pytest.fail('model loaded'))
    with pytest.raises(RuntimeError):
        g.generate_episode(g.fixture_spec())
    episode = g.generate_episode(g.fixture_spec(), allow_scientific=True)
    streams = episode['streams']; params = episode['parameters']
    assert len(streams['reference']) == 2048
    assert all(len(streams[k]) == 1024 for k in ['scale_calibration','alarm_calibration','query_background'])
    assert set(streams['families']) == set(g.ALL_FAMILIES)
    clean = streams['query_background']
    np.testing.assert_array_equal(clean, streams['families']['clean']['values'])
    period = g.p06.periodic_component({**params,'phase':g.p06.stream_phase(99500+4_000_000)},np.arange(1024))
    for name, family in streams['families'].items():
        assert len(family['values']) == 1024
        assert family['labels'].shape == (1024,)
        assert all(128 <= lo < hi <= 896 for lo,hi in family['event_spans'])
    point = streams['families']['point']; idx = point['event_spans'][0][0]
    assert 3 <= (point['values'][idx]-clean[idx])/params['noise_sigma'] <= 5.5
    omit = streams['families']['omission']; lo,hi = omit['event_spans'][0]
    np.testing.assert_allclose(omit['values'][lo:hi], (clean-period)[lo:hi])
    assert np.std(omit['values'][lo:hi]) > 0
    repeated = streams['families']['repeated']['event_spans']
    assert len(repeated)==3
    assert all(16 <= hi-lo <= 48 for lo,hi in repeated)
    assert all(repeated[i+1][0]-repeated[i][1]>=32 for i in range(2))
    with pytest.raises(ValueError): g.fixture_spec(99501)
