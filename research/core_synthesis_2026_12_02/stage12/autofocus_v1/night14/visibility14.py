"""Post-opening diagnostics. Reuse existing P1 masks and P2 lists without changing either."""
from collections import Counter, defaultdict
from pathlib import Path
import sys
import numpy as np
from opening14 import load, cases, blind, curves, digest
from movement14 import mask, r, prior
from stats14 import paired, stats
from curves14 import threshold
import alarm13

STAGES = ('outside','edge','lock','core')


def classify(y,bands,lock):
    stage = np.zeros(len(y),int)
    for a,b,s,_,active in bands:
        stage[a:b] = 1
        prefix = np.r_[0,lock[a:b].cumsum()]
        stage[a+s:b-s] = 2+(prefix[2*s+1:]==prefix[:-2*s-1])
        assert (stage[a:b]==3).sum()==active
    return stage


def interiors(y,stage):
    """Assign each long event to its furthest stage; also count points separately."""
    groups = []
    points = np.zeros(4,int)
    for a,b in r.runs(y):
        if b-a>60:
            v = stage[a+30:b-30]
            groups.append(v.max())
            points += np.bincount(v,minlength=4)
    return np.asarray(groups,int),points


def close_pairs(y,starts,before,after):
    """Consecutive true events, both singletons and in the very same review window."""
    sets = set(before),set(after)
    out = {k:Counter(pairs=0,one=0,both=0,one_gain=0,one_lost=0,both_gain=0,both_lost=0)
           for k in ('1','2_5','6_60')}
    a,b = r.runs(y).T
    for i in np.flatnonzero((b-a==1)[:-1] & (b-a==1)[1:]):
        l,h = a[i:i+2]
        if not any(w<=l and h<w+61 for w in starts):
            continue
        row = out['1' if h-l==2 else '2_5' if h-l<=6 else '6_60']
        row['pairs'] += 1
        old,new = (len(q.intersection((l,h))) for q in sets)
        for k,n in [('one',1),('both',2)]:
            row[k] += int(new>=n)
            row[k+'_gain'] += int(old<n<=new)
            row[k+'_lost'] += int(new<n<=old)
    return out


def long_counts(t,stage,points,z):
    focus = t.group['long']
    for mode in ('Bi','CAP240'):
        span = max(1,len(t.y)//100)
        if mode=='CAP240':
            span = min(span,240)
        v = {a:r.bi(z[a],span) for a in ('M2','LOCAL','P1_CORE')}
        hit = {a:t.measure(b,b>threshold(b))['hit'][focus] for a,b in v.items()}
        for ref in ('M2','LOCAL'):
            fixed = t.measure(v['P1_CORE'],v['P1_CORE']>threshold(v[ref]))['hit'][focus]
            old,new = hit[ref],hit['P1_CORE']
            for j,group in enumerate(STAGES):
                ix = stage==j
                yield (mode,ref,group),dict(events=ix.sum(),points=points[j],old=(ix&old).sum(),
                    hit=(ix&new).sum(),gain=(ix&new&~old).sum(),lost=(ix&old&~new).sum(),
                    restored_at_ref_cut=(ix&old&~new&fixed).sum())


def run(pin):
    book = load(pin)
    long,pairs = defaultdict(Counter),defaultdict(Counter)
    deltas,sources = [],[]
    for k,p,y,m,d0,quota in cases(book):
        if p['clean']:
            continue
        core,band,lock = mask(blind(book,k),m['smooth'])
        stage = classify(y,m['smooth']['bands'],lock)
        assert np.array_equal(core,stage==3) and np.array_equal(band,stage>0)
        labels,points = interiors(y,stage)
        t = alarm13.Truth(y)
        for key,row in long_counts(t,labels,points,curves(book,k)):
            for panel in ('U350',book['rows'][k]['group']):
                long[panel,*key].update(row)
        grid = m['windows']['context']
        a,b,c = (grid['arms'][arm] for arm in ('ink_g3_r5','ink_g3_r0','ink_g2_r0'))
        assert len(a)==len(b)==len(c)==25
        for arm,ref,before,after in [('ink_g3_r0','ink_g3_r5',a,b),('ink_g2_r0','ink_g3_r0',b,c)]:
            for gap,row in close_pairs(y,grid['starts'],before,after).items():
                pairs[arm,ref,gap].update(row)
        sources.append(book['rows'][k]['source'])
        single = set(t.singles)
        deltas.append(len(single.intersection(c))-len(single.intersection(b)))
    assert len(sources)==350 and len(set(sources))==23
    base = dict(status='diagnostic',policy='a0.1',arm='P1_CORE')
    sizes = Counter(v['group'] for v in book['rows'].values() if not v['clean'])
    sizes['U350'] = 350
    out = Path('visibility_pub')
    out.mkdir(mode=0o700)
    prior.save(out/'long_visibility.csv',[dict(base,panel=p,n=sizes[p],mode=m,reference=b,stage=g,**row)
        for (p,m,b,g),row in long.items()])
    base = dict(status='diagnostic',panel='U350',mode='P2',policy='context.5',n=350)
    prior.save(out/'shared_pairs.csv',[dict(base,arm=a,reference=b,gap=g,**row) for (a,b,g),row in pairs.items()])
    c = paired(sources)
    d = np.asarray(deltas)
    ix,counts,_ = c
    omitted = np.sort((d.sum()-np.bincount(ix,weights=d))/(350-counts))
    prior.save(out/'spacing.csv',[dict(base,arm='ink_g2_r0',reference='ink_g3_r0',metric='new_single',
        seed=14,draws=10000,**stats(c,d),**{f'omit_{j}':v for j,v in enumerate(omitted,1)},
        **{f'worst_{j}':v for j,v in enumerate(sorted(d)[:10],1)})])
    print('VISIBILITY',digest(__file__),{f.name:digest(f) for f in out.iterdir()})


if __name__=='__main__':
    run(sys.argv[1])
