"""Open only a complete GUARD01 seal; emit no individual metrics."""
from pathlib import Path
import sys, time
from collections import Counter
from itertools import combinations
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gu_core import ROOT, arrays, frozen, get, index, source_hashes, store, validate


def verify(row, record):
    assert row['pairs'] == [list(pair) for pair in record[-1]]
    for arm in ('GUARD','CONV'):
        z = row['scores'][arm]
        assert len(z) == len(record[-1])
        assert row['arms'][arm] == [[i for i,s in enumerate(z) if s is not None and s<2.5]]
    pool = [i for i,s in enumerate(row['scores']['GUARD']) if s is not None]
    assert row['arms']['RANDOM'] == [list(t) for t in combinations(pool,len(row['arms']['GUARD'][0]))]
    return validate(record,row['arms'])


def summarize(group, keys, rows, records, finals, truth, labels):
    counts = Counter(files=len(keys))
    totals = {a:Counter() for a in ('OLD','GAIN','GUARD','CONV','RANDOM')}
    for k in keys:
        n, _, old, _, pairs = records[k]
        y = arrays(labels/(truth[k][0]+'.npz'),truth[k][1],['y'])['y']
        assert y.shape == (n,) and np.isin(y,[0,1]).all()
        edges = np.flatnonzero(np.diff(np.r_[0,y.astype(int),0])).reshape(-1,2)
        sizes = edges[:,1]-edges[:,0]
        cats = {'short':set(np.flatnonzero(sizes<=60)), 'single':set(np.flatnonzero(sizes==1)),
                'long':set(np.flatnonzero(sizes>=61))}
        assert cats['single'] if group=='SINGLE10' else cats['short'] and cats['long']
        counts.update({cat:len(ids) for cat,ids in cats.items()})
        counts.update(pairs=len(pairs), missing4=rows[k]['scores']['GUARD'].count(None),
                      missing_conv=rows[k]['scores']['CONV'].count(None),windows=n-60)
        def hits(points):
            left, right = np.searchsorted(sorted(points),edges).T
            return set(np.flatnonzero(left < right))
        def normal(points):
            return int(np.count_nonzero(y[sorted(points)] == 0))
        orig = hits(old)
        before = normal(old)
        for arm,support in finals[k].items():
            sums = Counter()
            for pts in support:
                now = hits(pts)
                assert not (orig-now) & cats['long']
                num = normal(pts)
                sums.update(K=len(pts),moves=len(pts-old),normal=num,normal_up=int(num>before))
                for name, ids in cats.items():
                    sums[name] += len(now & ids)
                    sums['lost_'+name] += len((orig-now) & ids)
                    sums['new_'+name] += len((now-orig) & ids)
            totals[arm].update({name:val/len(support) if arm=='RANDOM' else val for name,val in sums.items()})
    for arm,tab in totals.items():
        assert tab['K'] == totals['OLD']['K'] and tab['lost_long']==0
        for cat in ('short','single','long'):
            assert abs(tab[cat]-totals['OLD'][cat]+tab['lost_'+cat]-tab['new_'+cat]) < 1e-8
    assert totals['GUARD']['moves']==totals['RANDOM']['moves']
    return dict(counts=counts,arms=totals)


def main(pin, manifest, labels):
    seal = get(ROOT/'seal.json',pin)
    freeze = get(ROOT/'freeze.json',seal['freeze'])
    plan, roster, inputs, outputs = index(freeze['sources'])
    rows = get(ROOT/'predictions.json',seal['predictions'])
    assert roster.keys()==rows.keys()==freeze['cache'].keys()
    records, finals = {}, {}
    for k,row in rows.items():
        assert row['maps_sha'] == freeze['cache'][k]
        records[k] = frozen(k,plan['allow'],inputs,outputs)
        finals[k] = verify(row, records[k])
    assert freeze['start'] <= seal['end'] <= time.time()
    opening = store('opened.json', dict(seal=pin, start=time.time()))
    groups = get('groups.json',plan['pins']['groups'])['panels']
    assert set(groups) == {'SINGLE10','MIX10-B'} and all(len(v)==10 for v in groups.values())
    assert set().union(*groups.values()) == roster.keys()
    registry = get(manifest,plan['pins']['score_manifest'])['truth']
    truth = {k:(r[1],registry[r[1]]) for k,r in roster.items()}
    result = {g:summarize(g,keys,rows,records,finals,truth,labels) for g,keys in groups.items()}
    assert source_hashes() == freeze['sources']
    proof = dict(sources=freeze['sources'],freeze=seal['freeze'],predictions=seal['predictions'],
                 seal=pin,opening=opening,summary=store('summary.json',result),verified_maps=len(rows),
                 checks=['frozen pairs','K','P0','anchor61','final61','event balances','exact random support'])
    print('GUARD01_PROOF',store('proof.json',proof))


if __name__ == '__main__':
    main(sys.argv[1],Path(sys.argv[2]),Path(sys.argv[3]))
