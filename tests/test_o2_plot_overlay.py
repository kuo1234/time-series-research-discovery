import importlib.util
from pathlib import Path
import numpy as np
import pytest

P = Path(__file__).parents[1] / 'tools/o2_plot_overlay.py'
spec = importlib.util.spec_from_file_location('o2_plot_overlay', P)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def series():
    t = np.linspace(0, 8 * np.pi, 96)
    base = np.sin(t)
    return np.column_stack([base, base + .03*np.cos(2*t), np.cos(t), np.cos(t)+.02*np.sin(3*t), np.sin(t+.8), np.ones_like(t)])


def test_fit_groups_are_deterministic_capped_and_partition_every_channel():
    x = series()
    g = m.group_channels(x, units=['a']*6, sample_rates=[1]*6, max_group_size=2)
    assert g == m.group_channels(x, units=['a']*6, sample_rates=[1]*6, max_group_size=2)
    assert sorted(i for group in g for i in group) == list(range(6))
    assert max(map(len, g)) <= 2
    assert [0, 1] in g
    incompatible = m.group_channels(x[:, :2], units=['m', 's'], sample_rates=[1, 1], max_group_size=2)
    assert all(not ({0, 1} <= set(group)) for group in incompatible)


def test_random_groups_keep_sim_group_size_distribution():
    x = series()
    sim = m.group_channels(x, units=['x']*6, sample_rates=[1]*6, max_group_size=2)
    rnd = m.random_groups(sim, seed=7)
    assert sorted(map(len, rnd)) == sorted(map(len, sim))
    assert sorted(i for group in rnd for i in group) == list(range(6))
    assert rnd == m.random_groups(sim, seed=7)


def test_frozen_fit_scaler_and_groups_do_not_depend_on_test_values():
    train = series()
    fitted = m.fit(train, units=['u']*6, sample_rates=[1]*6, max_group_size=2)
    changed_test = np.full((12, 6), 1e8)
    a = m.render_arms(changed_test, fitted)
    b = m.render_arms(-changed_test, fitted)
    assert fitted['groups'] == a['OVERLAY_SIM_G']['render_config']['similarity_groups']
    assert fitted['scaler'] == a['OVERLAY_SIM_G']['scaler'] == b['OVERLAY_SIM_G']['scaler']
    assert all(not np.array_equal(a[arm]['image'], b[arm]['image']) for arm in m.ARMS)
    assert a['OVERLAY_SIM_G']['source_sha256'] != b['OVERLAY_SIM_G']['source_sha256']
    assert a['OVERLAY_SIM_G']['render_config']['viewport'] == [-.5, 1.5]
    assert a['OVERLAY_SIM_G']['render_config']['outside_fit_viewport_values'] == 72
    assert len(a['OVERLAY_SIM_G']['provenance']) == 6


def test_five_arms_and_lossy_controls_are_labeled():
    x = series()
    f = m.fit(x, units=['u']*6, sample_rates=[1]*6, max_group_size=2)
    arms = m.render_arms(x, f)
    assert set(arms) == {'SEP_C', 'OVERLAY_SIM_G', 'OVERLAY_RANDOM_G', 'REP_G', 'MEAN_G'}
    assert arms['OVERLAY_SIM_G']['lossy'] is False
    assert arms['REP_G']['lossy'] and arms['MEAN_G']['lossy']
    assert arms['SEP_C']['image'].size == (224, 224)
    assert arms['REP_G']['omitted_channels']
    assert all(row['contributors'] for row in arms['MEAN_G']['provenance'])
    assert arms['MEAN_G']['render_config']['palette'] == list(m.PALETTE)
    lo, hi = np.array(f['scaler']['min']), np.array(f['scaler']['max'])
    scaled = (x-lo) / np.where(hi != lo, hi-lo, 1.)
    mean_data = np.column_stack([scaled[:, g].mean(axis=1) for g in f['groups']])
    expected = m.render_series(mean_data, [[i] for i in range(len(f['groups']))],
                               {'min': [0.]*len(f['groups']), 'max': [1.]*len(f['groups'])},
                               color_indices=[g[0] for g in f['groups']])
    assert np.array_equal(arms['MEAN_G']['image'], expected)


def test_identical_opaque_overlays_hide_earlier_curve():
    x = np.column_stack([np.zeros(20), np.ones(20)])
    f = m.fit(x, units=['u']*2, sample_rates=[1]*2, max_group_size=2)
    f['groups'] = [[0, 1]]
    f['scaler'] = {'min': [0., 1.], 'max': [0., 1.]}
    # Coincident trajectories and same color make first and last draw identical.
    a = m.render_series(np.zeros((20, 1)), [[0]], {'min': [0.], 'max': [0.]}, colors=['black'], alpha=1)
    b = m.render_series(np.zeros((20, 2)), [[0, 1]], {'min': [0., 0.], 'max': [0., 0.]}, colors=['black', 'black'], alpha=1)
    assert np.array_equal(a, b)


def test_average_ties_and_constant_channels_do_not_create_similarity():
    tied = np.array([[0., 1., 5.], [0., 2., 5.], [2., 3., 5.], [2., 4., 5.]])
    assert m._rank(tied[:, 0]).tolist() == [0.5, 0.5, 2.5, 2.5]
    groups = m.group_channels(tied, ['u']*3, [1]*3, max_group_size=3)
    assert [2] in groups
    assert all(2 not in g or len(g) == 1 for g in groups)


def test_invalid_fit_data_rejected():
    with pytest.raises(ValueError):
        m.fit(np.ones((1, 2)), units=['u', 'u'], sample_rates=[1, 1], max_group_size=2)
    with pytest.raises(ValueError):
        m.fit(np.array([[0., np.nan], [1., 2.]]), units=['u', 'u'], sample_rates=[1, 1], max_group_size=2)



def test_color_alpha_and_antialias_are_visible_rendering_controls():
    x = series()[:, :2]
    scale = {'min': x.min(axis=0).tolist(), 'max': x.max(axis=0).tolist()}
    groups = [[0, 1]]
    a = np.asarray(m.render_series(x, groups, scale, colors=['black', 'red']))
    b = np.asarray(m.render_series(x, groups, scale, colors=['black', 'blue']))
    c = np.asarray(m.render_series(x, groups, scale, alpha=1))
    d = np.asarray(m.render_series(x, groups, scale, antialias=2))
    assert not np.array_equal(a, b)
    assert not np.array_equal(a, c)
    assert not np.array_equal(a, d)


def test_constant_fit_channel_deviation_remains_visible_and_counts_off_viewport():
    train = np.column_stack([np.arange(20, dtype=float), np.ones(20)])
    fitted = m.fit(train, ['u', 'u'], [1, 1], max_group_size=2)
    normal = m.render_arms(train, fitted)
    changed = train.copy(); changed[:, 1] = 3.
    varied = m.render_arms(changed, fitted)
    assert not np.array_equal(normal['SEP_C']['image'], varied['SEP_C']['image'])
    assert varied['SEP_C']['render_config']['outside_fit_viewport_by_channel'][1] == 20
    assert varied['SEP_C']['scaler'] == fitted['scaler']


def test_mean_uses_equal_weight_fit_scaled_values_across_different_units():
    t = np.linspace(0, 4*np.pi, 80)
    x = np.column_stack([1000*np.sin(t), 2*np.sin(t)])
    fitted = m.fit(x, ['a', 'b'], [1, 1], max_group_size=2)
    fitted['groups'] = [[0, 1]]
    out = m.render_arms(x, fitted)['MEAN_G']
    scaled = (x - x.min(axis=0)) / (x.max(axis=0)-x.min(axis=0))
    mean = scaled.mean(axis=1, keepdims=True)
    expected = m.render_series(mean, [[0]], {'min': [0.], 'max': [1.]}, color_indices=[0])
    assert np.array_equal(out['image'], expected)
    assert out['provenance'][0]['contributors'] == [0, 1]



def test_phase0_palette_limit_and_channel_metadata_are_validated():
    nine = np.tile(np.arange(4, dtype=float)[:, None], (1, 9))
    with pytest.raises(ValueError, match='at most 8'):
        m.fit(nine, ['u']*9, [1]*9)
    with pytest.raises(ValueError, match='non-empty unit'):
        m.fit(series()[:, :2], ['', 'u'], [1, 1])
    with pytest.raises(ValueError, match='positive sample rate'):
        m.fit(series()[:, :2], ['u', 'u'], [1, 0])
    with pytest.raises(ValueError, match='palette must cover'):
        m.render_series(np.ones((4, 2)), [[0, 1]], {'min': [0., 0.], 'max': [1., 1.]}, colors=['black'])
