"""Independent post-score checks using resampled source indices and event counts."""
import sys
import numpy as np

from seal import ARMS
from base import get


def check(rows, panel):
    names = sorted(set(r['source'] for r in rows))
    n = len(names)
    assert panel['files'] == len(rows) and panel['sources'] == n
    ix = [[j for j,r in enumerate(rows) if r['source'] == name] for name in names]
    sample = np.random.default_rng(10).integers(n, size=(10000, n))
    count = np.array(list(map(len, ix)))
    sums = count[sample].sum(axis=1)
    errors = []
    for metric in ('fast250','AP','standard','point_fixed','author_fixed','author_max','one_fixed','one_max'):
        scores = {}
        for a in ARMS:
            if metric in rows[0]['rank'][a]:
                t = np.array([sum(rows[i]['rank'][a][metric] for i in group) for group in ix])
                v = t.sum()/len(rows), t[sample].sum(axis=1)/sums, (t.sum()-t)/(len(rows)-count)
            else:
                j = 0 if metric.startswith('author') else 3
                f = []
                for group in ix:
                    cnt = np.array([rows[i]['events'][a] for i in group]).sum(axis=0)
                    f1 = [2*p/(2*p+q+r) for p,q,r in cnt[:,j:j+3]]
                    f.append(f1[0] if metric.endswith('fixed') else max(f1))
                t = np.array(f)
                v = t.mean(), t[sample].mean(axis=1), (t.sum()-t)/(n-1)
            scores[a] = v
        for a, (avg, boots, loo) in scores.items():
            rec = panel['rank'][a][metric]
            errors.append(abs(rec['mean']-avg))
            for ref in ('R0','R1'):
                m, b, l = scores[ref]
                obs = rec[ref]
                expected = [avg-m, *np.percentile(boots-b, [2.5,97.5]), min(loo-l), max(loo-l)]
                errors.extend(abs(np.array([obs['delta'],*obs['ci'],*obs['loo']])-expected))
    assert np.isfinite(errors).all() and max(errors) < 1e-12
    return len(errors), max(errors)


def main(pin):
    rec = get('receipt.json', pin)
    summary = get('summary.json', rec['summary'])
    rows = list(get('rows.json', rec['rows']).values())
    for name, records in [('U350',rows), ('U279',[r for r in rows if r['outside']]),
                          ('OMIT30',[r for r in rows if not r['pilot']])]:
        print(name, *check(records, summary['panels'][name]))


if __name__ == '__main__':
    main(sys.argv[1])
