import importlib.util
from pathlib import Path
import numpy as np

P=Path(__file__).parents[1]/'experiments/vlm4ts_g0/run_g0.py'
s=importlib.util.spec_from_file_location('g0',P); g=importlib.util.module_from_spec(s); s.loader.exec_module(g)

def test_nonoverlap_budget():
    starts=np.arange(0,2048,16); scores={'B1':np.arange(len(starts)), 'B2':np.arange(len(starts))[::-1]}
    got=g.select(scores,starts,16,64)
    for ps in got.values():
        assert len(ps)==16
        assert all(abs(a-b)>=64 for i,a in enumerate(ps) for b in ps[i+1:])

def test_train_mapping_is_deterministic():
    cfg={'channels':3,'ar_phi':.6,'coupling':.8,'normal_lag_per_channel':4,'window_size':64,'stride':16}
    r=g.series(400,cfg,11,'lagged'); c=g.series(300,cfg,111,'lagged'); t=g.series(500,cfg,211,'lagged')
    a,sa=g.fit_score(r,c,t,cfg,11); b,sb=g.fit_score(r,c,t,cfg,11)
    for k in sa: assert np.array_equal(sa[k],sb[k])
    ps=g.select(sa,a,16,64)
    assert all(len(v)<=16 for v in ps.values())


def test_relation_injection_preserves_event_marginal_and_roll_spectrum():
    rng=np.random.default_rng(9); x=rng.normal(size=128)
    y=g.phase_surrogate(x,np.random.default_rng(10))
    assert np.array_equal(np.sort(x),np.sort(y))
    rolled=np.roll(x,24)
    assert np.array_equal(np.sort(x),np.sort(rolled))
    assert np.allclose(abs(np.fft.rfft(x)),abs(np.fft.rfft(rolled)))


def test_event_metrics_count_interior_hits_and_false_proposals():
    events=[{'kind':'relation','start':384,'end':512},{'kind':'univariate','start':896,'end':1024},{'kind':'sham','start':1408,'end':1536}]
    metrics=g.event_metrics({'B1':[416,920,1440,2048]},events,64,16,4096)['B1']
    assert metrics['relation_recall']==1 and metrics['univariate_recall']==1
    assert metrics['sham_boundary_hits']==1
    assert metrics['candidate_precision']==.5


def test_relation_candidate_touching_splice_is_not_interior_hit():
    events=[{'kind':'relation','start':384,'end':512}]
    metric=g.event_metrics({'B1':[352]},events,64,16,4096)['B1']
    assert metric['relation_recall']==0
    assert metric['candidate_precision']==0
