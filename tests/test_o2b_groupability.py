import importlib.util
from pathlib import Path
import numpy as np
import pytest

P = Path(__file__).parents[1] / 'tools/o2b_groupability.py'
spec = importlib.util.spec_from_file_location('o2b_groupability', P)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_average_ranks_and_constants_are_correct():
    x = np.array([[0., 7., 2.], [0., 7., 1.], [1., 7., 1.], [1., 7., 2.]])
    r = m.average_rank_columns(x)
    assert r[:, 0].tolist() == [0.5, 0.5, 2.5, 2.5]
    assert np.all(r[:, 1] == r[0, 1])
    groups = m.fit_groups(x, .8, 4)
    assert [1] in groups
    assert all(1 not in g or len(g) == 1 for g in groups)


def test_complete_link_uses_fit_only_and_keeps_negative_or_incompatible_singletons():
    t = np.linspace(0, 2*np.pi, 64)
    fit = np.column_stack([np.sin(t), np.sin(t)+.01*np.cos(t), -np.sin(t), np.cos(t)])
    held = np.column_stack([np.sin(t), np.cos(t), -np.sin(t), np.cos(2*t)])
    groups = m.fit_groups(fit, .8, 4, ['u']*4, [1]*4)
    assert [0, 1] in groups
    assert all(len(g) == 1 for g in groups if g[0] in (2, 3))
    assert groups == m.fit_groups(fit, .8, 4, ['u']*4, [1]*4)
    assert m.fit_groups(held, .8, 4, ['u']*4, [1]*4) != groups


def test_random_size_and_diverse50_selection_are_deterministic():
    x = np.random.default_rng(2).normal(size=(40, 80))
    diverse = m.diverse_indices(x, 50)
    assert diverse == m.diverse_indices(x, 50)
    assert len(set(diverse)) == 50
    t = np.linspace(0, 2*np.pi, 80)
    with_constant = np.column_stack([np.sin(t), np.cos(t), np.full_like(t, 7.)])
    assert 2 not in m.diverse_indices(with_constant, 2)
    constant_first = with_constant[:, [2,0,1]]
    assert m.diverse_indices(constant_first, 2) == [1,2]
    with pytest.raises(ValueError, match='non-constant'):
        m.diverse_indices(with_constant, 3)
    chosen = m.random_indices(80, 50, seed=17)
    assert chosen == m.random_indices(80, 50, seed=17)
    assert len(set(chosen)) == 50
    groups = [[0, 1, 2, 3], [4, 5], [6], [7]]
    shuffled = m.random_groups(groups, seed=17)
    assert sorted(map(len, shuffled)) == sorted(map(len, groups))
    assert sorted(i for g in shuffled for i in g) == list(range(8))


def test_max50_group_packing_reports_actual_coverage_and_targets():
    groups = [[i, i+100] for i in range(0, 100, 2)] + [[i] for i in range(200, 321)]
    packed = m.pack_groups(groups, max_groups=50)
    assert len(packed['groups']) == 50
    assert packed['covered_channels'] == sum(map(len, packed['groups']))
    assert packed['channel_ids'] == sorted(i for g in packed['groups'] for i in g)
    assert all(len(g) <= 4 for g in packed['groups'])
    assert packed['groups'] == m.pack_groups(groups, 50)['groups']


def test_holdout_metrics_are_diagnostic_and_pairset_jaccard_defined():
    t = np.linspace(0, 2*np.pi, 48)
    fit = np.column_stack([np.sin(t), np.sin(t)+.01*np.cos(t), np.cos(t)])
    held = np.column_stack([np.cos(t), np.cos(t)+.01*np.sin(t), -np.sin(t)])
    groups = m.fit_groups(fit, .8, 4, ['u']*3, [1]*3)
    refit = m.fit_groups(held, .8, 4, ['u']*3, [1]*3)
    metrics = m.group_metrics(fit, held, groups, .8, refit)
    assert metrics['G'] == len(groups)
    assert metrics['C'] == 3
    assert 'within_holdout_rho_min' in metrics
    assert 0 <= metrics['holdout_pairset_jaccard'] <= 1
    assert 'fit_scaled_within_pair_mae' in metrics
    assert 'within_pair_abs_rho_drift_median' in metrics


def test_renderer_leave_one_out_is_patch_aware_and_identity_traced():
    t = np.linspace(0, 2*np.pi, 80)
    x = np.column_stack([np.sin(t), np.sin(t)+.02*np.cos(3*t), np.cos(t)])
    fit = m.fit_groups(x, .8, 4, ['u']*3, [1]*3)
    rendered = m.render_arm(x[:32], fit, 'OVERLAY_SIM_G', ['a','b','c'], size=224, scaler=m.fit_scaler(x))
    assert rendered['image'].size == (224, 224)
    assert len(rendered['channel_mapping']) == 3
    assert all('changed_16px_patches' in row and 'changed_14px_patches' in row for row in rendered['leave_one_out'])
    assert 'crowding_pixels' in rendered['visibility']
    assert rendered['metadata']['window_rows'] == 32
    by_id = {row['channel_id']: tuple(row['rgb']) for row in rendered['channel_mapping']}
    assert all(by_id[i] == m._channel_rgb(i) for i in range(3))
    assert len(set(by_id.values())) == 3
    assert len({m._channel_rgb(i) for i in range(321)}) == 321
    rep = m.render_arm(x[:32], fit, 'REP_G', ['a','b','c'], size=168, scaler=m.fit_scaler(x))
    omitted = [row for row in rep['leave_one_out'] if not row['rendered']]
    assert len(omitted) == 1 and omitted[0]['changed_pixels'] == 0


def test_fixed_fit_scaler_no_holdout_leak_and_invalid_inputs():
    fit = np.array([[0., 10.], [1., 12.], [2., 14.]])
    hold1 = np.array([[.5, 11.], [1.5, 13.]])
    hold2 = np.array([[100., 1000.], [200., 2000.]])
    scaler = m.fit_scaler(fit)
    a, ma = m.scale_for_render(hold1, scaler)
    b, mb = m.scale_for_render(hold2, scaler)
    assert scaler == m.fit_scaler(fit)
    assert ma['outside_fit_viewport'] == 0
    assert mb['outside_fit_viewport'] == 4
    assert np.max(b) == 1.5 and np.min(b) == 1.5
    with pytest.raises(ValueError):
        m.fit_groups(np.array([[1., np.nan], [2., 3.]]), .8, 4)



def test_small_csv_prefix_parser_preserves_timestamp_and_names(tmp_path):
    path = tmp_path / 'prefix.csv'
    path.write_text('date,a,b\n2016-07-01 00:00:00,1,2\n2016-07-01 01:00:00,3,4\n', encoding='utf-8')
    data, names, stamps = m.load_csv_prefix(path, rows=2, channels=2)
    assert data.tolist() == [[1., 2.], [3., 4.]]
    assert names == ['a', 'b']
    assert stamps[0] == '2016-07-01 00:00:00'




def test_fifty_subplot_leave_one_out_reports_global_patch_counts():
    t = np.linspace(0, 2*np.pi, 64)
    x = np.column_stack([np.sin(t + i*.003) for i in range(50)])
    groups = [[i] for i in range(50)]
    rendered = m.render_arm(x, groups, 'SEP_C', [str(i) for i in range(50)],
                            size=224, scaler=m.fit_scaler(x))
    assert all(row['changed_pixels'] > 0 and row['changed_16px_patches'] > 0
               for row in rendered['leave_one_out'])

def test_canvas_with_more_panels_than_rows_is_explicitly_unrenderable():
    x = np.ones((4, 200))
    rendered = m.render_arm(x, [[i] for i in range(200)], 'SEP_C', [str(i) for i in range(200)],
                            size=168, scaler=m.fit_scaler(x))
    assert rendered['image'] is None
    assert rendered['metadata']['status'] == 'UNRENDERABLE_PANEL_BUDGET'


def test_clipped_curve_stays_inside_its_panel_boundary():
    x = np.column_stack([np.full(12, 10.), np.zeros(12)])
    rendered = m.render_arm(x, [[0], [1]], 'OVERLAY_SIM_G', ['high', 'low'], size=224,
                            scaler={'min': [0., 0.], 'max': [1., 1.], 'constant_range_fallback': 1.})
    assert rendered['metadata']['outside_fit_viewport'] == 12
    rgb = rendered['channel_mapping'][0]['rgb']
    pixels = np.asarray(rendered['image'])
    mask = np.all(pixels == np.asarray(rgb), axis=2)
    assert mask.any() and not mask[112:, :].any()
