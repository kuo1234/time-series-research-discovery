"""Source-cluster paired comparisons and additive public tables."""
import sys
from collections import Counter
import numpy as np


def totals(rows):
    c = Counter()
    for row in rows:
        c.update(row)
    if 'max_lost_long' in c:
        c['max_lost_long'] = max(r['max_lost_long'] for r in rows)
    return dict(c)


def tiers(r):
    net = r['gain_short']-r['lost_short']
    return [f'T{i}' for i,(limit,minimum) in enumerate(((0,1),(1,10),(2,20),(5,50)))
            if r['lost_long'] <= limit and net >= minimum]


def stats(rows):
    names,ids = np.unique([r['source'] for r in rows],return_inverse=True)
    n = len(names)
    sample = np.random.default_rng(10).integers(n,size=(10000,n))
    w = np.zeros((len(sample),n))
    np.add.at(w,(np.arange(len(w))[:,None],sample),1)
    w = np.vstack((np.ones(n),w,1.-np.eye(n)))
    counts = w @ np.bincount(ids)

    def summary(v,base):
        d = v-base
        return dict(mean=float(v[0]),delta=float(d[0]),ci=np.quantile(d[1:10001],[.025,.975]).tolist(),
                    loo=[float(d[10001:].min()),float(d[10001:].max())])

    def sums(values):
        return np.bincount(ids,weights=values)

    ranks,alarms,reviews = {},{},{}
    for a in rows[0]['rank']:
        ranks[a] = {m:(w @ sums([r['rank'][a][m] for r in rows]))/counts for m in ('fast250','AP')}
    for a in rows[0]['alarms']:
        items = [r['alarms'][a] for r in rows]
        def by(k):
            return sums([r[k] for r in items])
        def f1(t,p,m):
            tp = by(t)
            return (w @ (2*tp/(2*tp+by(p)+by(m))))/w.sum(axis=1)
        alarms[a] = dict(author=f1('edges','empty','missed'),one=f1('tp11','fp11','fn11'),
                         point=(w @ sums([2*r['tp_points']/(r['points']+r['truth_points']) for r in items]))/counts,
                         precision=(w @ by('hit_boxes'))/(w @ by('boxes')),
                         recall=(w @ (by('short')+by('long')))/(w @ (by('truth_short')+by('truth_long'))))
    for a in rows[0]['reviews']:
        if a == 'funnel':
            continue
        reviews[a] = {m:(w @ sums([r['reviews'][a][m] for r in rows]))/counts
                      for m in ('total','short','single','long','normal','sent')}
    out = {}
    for group,table,ref in [('rank',ranks,{'fast250':'R7','AP':'R1'}),
                            ('alarm',alarms,{}),('review',reviews,{})]:
        default = 'M2' if group == 'alarm' else 'L6'
        out[group] = {a:{m:summary(v,table[ref.get(m,default)][m]) for m,v in arm.items()}
                      for a,arm in table.items()}
    return out


def panel(rows, clean=False):
    out = dict(files=len(rows))
    for label in ('alarms','reviews'):
        out[label] = {a:totals([r[label][a] for r in rows]) for a in rows[0][label]}
    funnels = [r['reviews']['funnel'] for r in rows]
    out['both_zero'] = totals([r for r in funnels if r['both_zero_active']])
    out['idle'] = totals([r for r in funnels if not r['active']])
    if not clean:
        out['sources'] = len({r['source'] for r in rows})
        out['paired'] = stats(rows)
    return out


def main(pin):
    from open11 import get,put,file
    receipt = get('receipt.json',pin)
    data = list(get('rows.json',receipt['rows']).values())
    normal = [r for r in data if r['clean']]
    real = [r for r in data if not r['clean']]
    panels = dict(U350=panel(real),U279=panel([r for r in real if r['outside']]),
                  OMIT30=panel([r for r in real if not r['pilot']]),CLEAN=panel(normal,True))
    assert [r['files'] for r in panels.values()] == [350,279,320,16]
    print('SUMMARY',put('summary.json',dict(panels=panels,cache=receipt['cache'],receipt=pin,
                                            opening=receipt['opening'],code=file(__file__))))


if __name__ == '__main__':
    main(sys.argv[1])
