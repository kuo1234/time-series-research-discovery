"""Post-opening decomposition only. Never emits positions or a new prediction."""
from collections import Counter
import numpy as np
from score12 import open_rows,labels,N,array,get,put,file
from more import SEAL
from tables12 import totals


def capacity(points,k):
    # Earliest feasible point leaves at least as much room as any other choice.
    last = -3
    n = 0
    for p in points:
        if p-last>=3:
            n += 1
            last = p
    return min(k,len(points)),min(k,n)


def main():
    extra = get('extra.json','79de34939e720e0cf256405c88c4d04fdc5c01e580bdcaf1b4857b60ed540cf8')
    second = get('more_seal.json',extra['seal'])
    assert second['parent']==SEAL
    items,m = open_rows(SEAL)
    checks = {a:[] for a in ('group','context','single','m2')}
    sources = []
    for i,r,y in labels(items):
        if r['clean']:
            continue
        sources.append(r['source'])
        pred = items[i]
        # A singleton not covered before can be checked with three label bits.
        mask = (y==1) & ~np.r_[False,y[:-1]>0] & ~np.r_[y[1:]>0,False]
        for l,b in array(N/'blind'/f'{i}.npz',m[i])['boxes']:
            mask[l:b] = False
        l = pred['first']['peak'][0]
        mask[l:l+61] = False
        for a,vs in second['files'][i]['marks'].items():
            row = Counter()
            for (l,_),v in zip(pred['arms'][a][:5],vs,strict=True):
                assert len(v)==10 and min(np.diff(sorted(v)))>=3
                pts = np.flatnonzero(mask[l:l+61])
                row['covered'] += len(pts)
                for k in (1,3,5,10):
                    any_k,spaced = capacity(pts,k)
                    hit = len(set(pts).intersection(v[:k]))
                    assert hit<=spaced<=any_k
                    row[f'count{k}'] += any_k
                    row[f'spaced{k}'] += spaced
                    row[f'hit{k}'] += hit
            checks[a].append(row)
    assert len(sources)==350
    out = {a:totals(rows) for a,rows in checks.items()}
    for a,t in out.items():
        for k in (1,3,5,10):
            assert t[f'hit{k}']==extra['panels']['U350'][f'{a}_ink{k}']['single']
    paired = {}
    for other in ('single','m2','context'):
        by_source = Counter()
        for s,g,b in zip(sources,checks['group'],checks[other],strict=True):
            by_source[s] += g['hit5']-b['hit5']
        d = sum(by_source.values())
        paired[other] = dict(delta=d,win=sum(v>0 for v in by_source.values()),
                             loss=sum(v<0 for v in by_source.values()),
                             loo=[d-max(by_source.values()),d-min(by_source.values())])
    print('LIMITS',put('limits.json',dict(code=file(__file__),seal=extra['seal'],arms=out,paired=paired)))


if __name__ == '__main__':
    main()
