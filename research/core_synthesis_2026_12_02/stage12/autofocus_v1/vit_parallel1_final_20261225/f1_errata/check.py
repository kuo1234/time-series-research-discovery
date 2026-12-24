"""Public check, NumPy only. Recompute all eight panels from aggregate counts."""
import csv
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
ALPHA = ('0.1','0.01','0.001')


def rows(name):
    with (ROOT/name).open() as f:
        yield from csv.DictReader(f)


def key(r):
    return r['panel'], r['smooth'], r['right'], r['metric']


def verify():
    assert __debug__
    counts = {}
    for r in rows('counts.csv'):
        index = (r['panel'],r['smooth'],r['arm'],r['source'],r['alpha'])
        assert index not in counts
        counts[index] = r
    assert len(counts) == 2424
    external = {key(r):r for r in rows('external48.csv')}
    diff = {key(r):r for r in rows('f1_changes.csv')}
    assert len(external) == 48 and external.keys() <= diff.keys()
    panels = {k[0] for k in diff}
    assert len(panels) == 8 and len(diff) == 96
    for r in rows('paired_corrected.csv'):
        if not r['metric'].startswith('F1'):
            continue
        panel,sm,ref,m = key(r)
        change = diff.pop(key(r))
        names = sorted({s for p,t,a,s,x in counts if p==panel and t==sm and a==ref})
        n = len(names)
        assert n == int(change['sources']) and n >= 2
        suffix = '11' if m.startswith('F111') else ''
        def score(arm, name, alpha):
            c = counts[panel,sm,arm,name,alpha]
            tp,fp,fn = [int(c[k+suffix]) for k in ('tp','fp','fn')]
            return 2*tp/max(1,2*tp+fp+fn)
        def values(arm):
            grid = ALPHA if m.endswith('max') else ALPHA[:1]
            return np.array([max(score(arm,name,a) for a in grid) for name in names])
        delta = values('V6_FULL') - values(ref)
        rng = np.random.Generator(np.random.PCG64(4218402))
        draw = rng.choice(n,(10000,n))
        ci = np.percentile(delta[draw].mean(axis=1),[2.5,97.5])
        loo = (delta.sum()-delta)/(n-1)
        for t in [r,change]+([external[key(r)]] if key(r) in external else []):
            np.testing.assert_allclose([delta.mean(),*ci],[float(t[c]) for c in ('delta','lower','upper')],rtol=0,atol=1e-12)
            assert t['stable'] == str(min(delta.mean(),ci[0],min(loo)) > 0)
        np.testing.assert_allclose([min(loo),max(loo)],[float(r[k]) for k in ('loo_min','loo_max')],rtol=0,atol=1e-12)
        assert r['valid']=='10000' and r['risk']==('RISK_UNCERTAIN' if ci[0]<0 else '')
    assert not diff
    print('PASS: 96 REAL comparisons, 48 external checks, 10000 draws per panel')


if __name__ == '__main__':
    if not __debug__: raise SystemExit('assertions required')
    verify()
