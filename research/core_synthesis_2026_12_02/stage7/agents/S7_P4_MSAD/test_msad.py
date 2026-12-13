import numpy as np
import torch
import run_msad as run
import msad_core as m


def test_isolation():
    rows, raw, *_ = run.synthetic()
    wins = {s:m.windows(x) for s,x in raw.items()}
    labels = {r['id']:dict.fromkeys(m.CANDIDATES, .5) for r in rows if r['fold'] != 2}
    args = (wins, m.CANDIDATES, 104, True)
    p, w, audit = run.train_fold(rows, 2, labels, *args)
    groups = {r['id']:r['group_id'] for r in rows}
    assert not set(audit['val_groups']) & {groups[s] for s in audit['fit_ids']}
    labels.update({s:{'B0':np.nan} for s in p})
    q, v, _ = run.train_fold(rows, 2, labels, *args)
    assert all(torch.equal(w[k],v[k]) for k in w)
    assert all(np.array_equal(p[s],q[s]) for s in p)


def test_ties():
    assert m.series_labels({'x':dict.fromkeys(m.CANDIDATES_PT, .4)}, ['x'], m.CANDIDATES_PT)['x'] == 0
    _, d = m.combine(np.eye(4)[[3,1]],np.ones((4,256)),256)
    assert d['vote'] == 3 and d['top3'] == [1,3,0]


def test_aggregation():
    ranks = np.arange(20).reshape(4,5)
    p = np.array([[0,0,0,1],[0,.4,.6,0]])
    a,_ = m.combine(p,ranks,5,4)
    np.testing.assert_allclose(a['Avg3'], ranks[1:].mean(0))
    np.testing.assert_allclose(a['local'], [15,9,10,11,12])


def test_channels():
    x = m.windows(np.random.default_rng(0).normal(size=(320,2)))
    model = m.ConvNet()
    p = m.series_probs(model,x,run.CPU)
    np.testing.assert_allclose(p, np.mean([m.series_probs(model,c[None],run.CPU) for c in x],0), atol=1e-6)


def test_windows():
    x = np.arange(260)
    w = m.windows(x)[0]
    assert np.all(w[0,:124] == 0)
    np.testing.assert_allclose(w[0,-4:],m.znorm(x[:4]),atol=1e-6)
    np.testing.assert_array_equal(np.bincount(m.point_window_index(260)),[4,128,128])


def test_vote_harness():
    rows, raw, y, scores, _, h = run.synthetic()
    r = rows[0]
    s = r['id']
    a = scores[s]['R2']
    ranks = np.stack([m.point_ranks(scores[s][c]) for c in m.CANDIDATES])
    vote = m.combine(np.eye(6)[[4,1,4]],ranks,len(a))[0]['Vote']
    result = run.parallel.SERIAL(records=[r], scores_by_method={'R2':{s:a},'Vote':{s:vote}},
        labels_by_id={s:y[s]},raw_x_by_id={s:raw[s]},s4_metrics=h)
    assert result['R2'][s]['VUS-PR'] == result['Vote'][s]['VUS-PR']
