"""Recheck REAL V6_FULL F1 contrasts from review/summarize.py source.csv.
Usage: python3 real_f1.py source.csv corrected.csv [interim/paired.csv]
No inference, N0 on U only, preserve a randomly drawn source's multiplicity.
"""
import csv
import sys
from collections import defaultdict

import numpy as np

ALPHA = ('0.1', '0.01', '0.001')
PANELS = ('U350', 'U279', 'New472', 'New248')
SEED = 4218402


def contrast(d, indices):
    # Identical alpha optimizations for repeated copies of each REAL source.
    return np.mean(d[indices], axis=1)


def f1(counts):
    a, b, c = counts
    return 2*a/(2*a+b+c) if 2*a+b+c else 0.


def load_source(path):
    rows = defaultdict(dict)
    with open(path, encoding='utf-8', newline='') as f:
        for r in csv.DictReader(f):
            if r['split'] != 'REAL' or r['panel'] not in PANELS or r['alpha'] not in ALPHA:
                continue
            if r['arm'] not in ('M2_P0', 'N0_P0', 'V6_FULL'):
                continue
            key = (r['panel'], r['smooth'], r['arm'], r['alpha'])
            assert r['source'] and r['source'] not in rows[key]
            rows[key][r['source']] = r
    return rows


def run(rows, old):
    for panel in PANELS:
        src = sorted(rows[panel, 'Bi', 'M2_P0', '0.1'])
        n = len(src)
        assert n == dict(U350=23, U279=21, New472=4, New248=3)[panel]
        draws = np.random.Generator(np.random.PCG64(SEED)).choice(n, (10000, n))
        for sm in ['Bi', 'CAP240']:
            def scores(arm, suffix, use_max):
                vals = []
                for alpha in ALPHA:
                    q = rows[panel, sm, arm, alpha]
                    assert sorted(q) == src
                    assert sum(int(q[s]['files']) for s in src) == int(
                        panel.removeprefix('New').removeprefix('U'))
                    vals.append([f1([int(q[s][c+suffix]) for c in ('tp','fp','fn')])
                                 for s in src])
                return np.max(vals, axis=0) if use_max else np.array(vals[0])
            refs = ['M2_P0', 'N0_P0'] if panel.startswith('U') else ['M2_P0']
            for ref in refs:
                for metric in ('F1max', 'F1fixed', 'F111max', 'F111fixed'):
                    args = ('11' if '11' in metric else '', metric.endswith('max'))
                    d = scores('V6_FULL', *args) - scores(ref, *args)
                    boot = contrast(d, draws)
                    assert np.isfinite(boot).all()
                    lo, hi = np.percentile(boot, [2.5, 97.5])
                    loo = (d.sum() - d)/(n-1)
                    if old is not None:
                        r = old[panel, sm, ref, metric]
                        expected = [float(r[j]) for j in ('delta', 'loo_min', 'loo_max')]
                        np.testing.assert_allclose([d.mean(), loo.min(), loo.max()], expected,
                                                   rtol=0, atol=1e-12)
                    yield dict(panel=panel, smooth=sm, left='V6_FULL', right=ref, metric=metric,
                               sources=n, valid=len(boot), seed=SEED, delta=d.mean(),
                               lower=lo, upper=hi, loo_min=loo.min(), loo_max=loo.max(),
                               stable=min(d.mean(), lo, loo.min()) > 0)


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Run without -O')
    np.testing.assert_allclose(contrast(np.array([1., 0., -1.]), np.array([[0,0,1],[2,1,1]])),
                               [2/3, -1/3])
    assert f1([0,0,0]) == 0 and f1([2,1,1]) == 2/3
    if sys.argv[1:] == ['--self-test']:
        print('OK: multiplicity, empty source and F1')
    elif len(sys.argv) in (3, 4):
        old = None
        if len(sys.argv) == 4:
            with open(sys.argv[3], encoding='utf-8') as fp:
                old = {(r['panel'], r['smooth'], r['right'], r['metric']): r
                       for r in csv.DictReader(fp) if r['left'] == 'V6_FULL'
                       and r['budget'] == '0.1' and r['metric'].startswith('F1')}
        result = list(run(load_source(sys.argv[1]), old))
        assert len(result) == 48
        with open(sys.argv[2], 'x', encoding='utf-8', newline='') as fp:
            w = csv.DictWriter(fp, fieldnames=result[0].keys())
            w.writeheader()
            w.writerows(result)
    else:
        raise SystemExit(__doc__)
