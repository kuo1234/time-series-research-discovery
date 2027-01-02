"""Locked whole-source resampling and separate promotion decisions for NIGHT22."""
import math,sys
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(P/'night21'),str(P/'night21_plan')]
from stats21 import interval,decision,METRICS,F1,f1,alarm_gates
import post21

PRIMARY=('R22','S22')
CONTROLS=('equal_uniform','equal_V','equal_ink','equal_early','equal_random')
CELLS=[(mode,policy) for mode in ('Bi','CAP240') for policy in ('0.1','points','boxes_points')]

def summarize(values,groups):
    x=np.asarray(values,float)
    assert x.ndim==1 and len(x) and np.isfinite(x).all()
    ix=np.concatenate(groups)
    assert ix.dtype.kind in 'iu' and np.array_equal(np.sort(ix),np.arange(len(x)))
    n=np.array([len(g) for g in groups])
    totals=np.array([math.fsum(x[g]) for g in groups])
    result=interval(n,totals)
    result.update(wins=int((x>0).sum()),ties=int((x==0).sum()),losses=int((x<0).sum()),
                  worst5=float(np.sort(x)[:math.ceil(len(x)/20)].mean()))
    rows=[dict(group=i,units=int(count),total=float(v),
               omit=float((totals.sum()-v)/(len(x)-count)) if count<len(x) else None)
          for i,(count,v) in enumerate(zip(n,totals))]
    assert abs(result['mean']-x.mean())<1e-12
    return result,rows

def holm(p):
    assert p.keys()<=set(PRIMARY) and all(0<=v<=1 for v in p.values())
    family={a:p.get(a,1.) for a in PRIMARY}
    first=2*min(family.values())
    return {a:min(1.,max(first,v)) for a,v in family.items()}

def contrasts(x):
    if not {'R22','S22','R22_TAIL','S22_TAIL'}<=x.keys():
        return {}
    distance=x['S22']-x['R22']
    tail=x['S22_TAIL']-x['R22_TAIL']
    return dict(signed_distance=distance,signed_tail=tail,energy_readout=x['R22']-x['R22_TAIL'],
                signed_readout=x['S22']-x['S22_TAIL'],interaction=distance-tail)

def opportunity(base,new,changed):
    r=post21.opportunity(base,new,changed)
    return dict(r,possible70=int(r['ceiling']>.70),unchanged=len(base)-r['h'])

def rank_gates(arm,rows,stress):
    def row(panel='Full822',ref='J14',metric='VUS-PR'):
        return rows[panel,arm,ref,metric]
    r=row()
    inc=dict(delta=r['mean']>=.003,wrong=row(ref=arm+'_WRONG')['mean']>0)
    inc.update({p:row(panel=p)['mean']>0 for p in ('New472','New248','NoYAHOO','NoUCR')})
    stable=dict(inc,lower=r['lo']>0,holm=r['holm2']<.05,leave=r['leave_min']>0,U350=row('U350')['mean']>=0)
    stable.update({f:row(metric=f)['mean']>=0 for f in METRICS[1:]})
    stable.update({g:stress[arm,g]>=0 for g in ('pure_short','pure_long','mixed')})
    return dict(increment=inc,stable=stable)

def macro(counts,metric):
    return np.array([f1(*(r[k] for k in F1[metric])) for r in counts])

def macro_delta(a,b):
    assert a.ndim==1 and a.shape==b.shape
    return interval(np.ones(len(a),int),a-b)

def check_boxes(y,row,proof):
    # Rebuild counts from disjoint intervals without the alarm engine's overlap table.
    runs=np.flatnonzero(np.diff(np.r_[False,y.astype(bool),False])).reshape(-1,2)
    boxes=np.asarray(proof['boxes'],dtype=np.int64).reshape(-1,2)
    assert boxes.tolist()==proof['boxes']
    l,r=boxes.T
    assert (l>=0).all() and (r<=len(y)).all() and (r>l).all() and (l[1:]>r[:-1]).all()
    edges=empty=0
    covered=np.zeros(len(runs),int)
    i=0
    for start,end in boxes:
        while i<len(runs) and runs[i,1]<=start:
            i+=1
        j=i
        while j<len(runs) and runs[j,0]<end:
            covered[j]+=min(end,runs[j,1])-max(start,runs[j,0])
            j+=1
        edges+=j-i
        empty+=int(j==i)
    hit=np.flatnonzero(covered).tolist()
    assert proof['covered']==covered.tolist() and proof['hit']==hit
    for key in ('raw','exact'):
        assert proof[key]==sorted(set(proof[key])) and set(proof[key])<=set(hit)
    assert (row['edges'],row['boxes'],row['empty'],row['missed'])==(edges,len(boxes),empty,len(runs)-len(hit))
    assert row['points']==sum(r-l)==row['tp_points']+row['normal'] and row['tp_points']==covered.sum()

def location_gates(paid,net,unsafe):
    z=paid['LC1']['single']
    assert z-paid['O']['single']==sum(net)
    gates=dict(net=sum(net)>=10,sources=sum(v>0 for v in net)>=3,leave=sum(net)>max(net),safe=unsafe==0)
    gates.update({a:z>paid[a]['single'] for a in ('L0',*CONTROLS)})
    return gates

def alarm_decision(means,changes,counts,reference):
    dense=changes['dense']
    tests=alarm_gates(means,changes['gain_loss'],changes['parent_edges'],dense,counts,reference)
    for field in ('contact','peak','raw'):
        for gap in ('gap1','gap2_4','gap5_59','gap60_239'):
            tag=field+'_'+gap+'_lost'
            tests[tag]=dense[tag]==0
    return tests
