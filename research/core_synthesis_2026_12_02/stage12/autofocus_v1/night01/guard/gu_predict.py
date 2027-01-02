"""Seal all decisions, including exact matched-random support, without truth."""
from pathlib import Path
import sys, time
from itertools import combinations
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gu_core import ROOT, arrays, frozen, get, index, source_hashes, store, validate


def residual(target, refs):
    mu = refs.mean(axis=0)
    basis = np.linalg.svd(refs-mu, full_matrices=False)[2][:2]
    delta = target - mu
    return np.linalg.norm(delta - (delta @ basis.T) @ basis)


def robust_z(target, refs):
    loo = np.array([residual(row, np.delete(refs,i,axis=0)) for i,row in enumerate(refs)])
    center = np.median(loo)
    return float((residual(target, refs)-center) / max(1e-12, 1.4826*np.median(abs(loo-center))))


def test(st, features, bank, donor):
    view = int(np.searchsorted(st+60, donor, side='right'))
    col = (donor-int(st[view]))//4
    assert 0 <= col < 15
    if bank is None or bank.shape != (len(st),15,8) or bank.dtype.kind not in 'iu':
        return None
    ids = bank[view,col].astype(np.int64)
    if len(set(ids)) != 8 or min(ids) < 0 or max(ids) >= len(st):
        return None
    if (np.abs(st[ids].astype(np.int64)-int(st[view])) < 60).any():
        return None
    vectors = features[np.r_[view,ids],col].astype(np.float64)
    if not np.isfinite(vectors).all() or not np.all(np.linalg.norm(vectors,axis=1)>0):
        return None
    z = robust_z(vectors[0], vectors[1:])
    return z if np.isfinite(z) else None


def decide(record, cache, info):
    n, st, _, _, pairs = record
    assert n == info['T'] and len(st) == info['views'] and np.array_equal(cache['s60'], st)
    features = cache['embed']
    assert features.shape in ((len(st),15*896), (len(st),15,896))
    features = features.reshape(len(st),15,896)
    arms = {'OLD':[[]], 'GAIN':[list(range(len(pairs)))]}
    scores = {}
    for arm, key in [('GUARD','ref4'), ('CONV','refconv')]:
        scores[arm] = [test(st,features,cache.get(key),p) for p,_ in pairs]
        arms[arm] = [[i for i,z in enumerate(scores[arm]) if z is not None and z<2.5]]
    possible = [i for i,z in enumerate(scores['GUARD']) if z is not None]
    arms['RANDOM'] = [list(s) for s in combinations(possible,len(arms['GUARD'][0]))]
    validate(record, arms)
    return dict(arms=arms, scores=scores, pairs=pairs, maps_sha=info['sha'])


def main(parent, plan_sha):
    sources = source_hashes()
    assert sources['PLAN.json'] == plan_sha
    plan, roster, inputs, outputs = index(sources)
    pins = plan['pins']
    registries = {}
    for stage, pin in pins['maps'].items():
        cert = get(parent/'out'/(stage+'_maps.json'),pin)
        assert cert['code'] == pins['maps_code']
        registries[stage] = cert['files']
    selected = {}
    for k, row in roster.items():
        v = row[3]
        stage, = [s for s,r in registries.items() if v in r]
        path = parent/'private'/stage/'maps'/(v+'.npz')
        if not path.is_file():
            raise FileNotFoundError('cache absent')
        selected[k] = path, registries[stage][v]
    freeze = store('freeze.json', dict(sources=sources, start=time.time(), numpy=np.__version__,
                   cache={k:r['sha'] for k,(_,r) in selected.items()}))
    rows = {}
    for k,(path,info) in selected.items():
        record = frozen(k,plan['allow'],inputs,outputs)
        data = arrays(path,info['sha'],plan['allow']['maps'])
        rows[k] = decide(record,data,info)
        del data
    assert rows.keys() == roster.keys() and source_hashes() == sources
    predictions = store('predictions.json',rows)
    print('GUARD01_SEAL',store('seal.json',dict(freeze=freeze,predictions=predictions,end=time.time())))


if __name__ == '__main__':
    main(Path(sys.argv[1]),sys.argv[2])
