"""CPU: exact single-event TSB-AD opt PR integration on covered points."""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score
from TSB_AD.utils.slidingWindows import find_length_rank


def vus(y,s,w):
    a,b=np.flatnonzero(y)[[0,-1]]
    pos=y.sum()
    assert b-a+1==pos
    thresholds=np.sort(s)[::-1][np.linspace(0,len(s)-1,250).astype(int)]
    count=len(s)-np.searchsorted(np.sort(s),thresholds)
    ids=np.arange(max(0,a-w//2),min(len(y),b+w//2+1))
    dist=np.maximum(0,np.maximum(a-ids,ids-b))
    pred=(s[ids,None]>=thresholds).astype(float)
    widths=np.arange(w+1)[:,None]
    weights=np.sqrt(np.maximum(0,1-dist/np.maximum(1,widths)))*(dist<=widths//2)
    tp=weights@pred
    recall=np.minimum(1,tp/(pos+(tp-pred[dist==0].sum(0))/2))
    return float((np.diff(recall,axis=1,prepend=0)*tp/count).sum(1).mean())


def measure(s,y,starts,release,threshold):
    window=np.array([s[i:i+240].mean() for i in starts])
    order=np.lexsort((starts,-window))
    picked=[]
    for i in order:
        if all(abs(starts[i]-starts[j])>=120 for j in picked):
            picked.append(i)
        if len(picked)==int(np.ceil(len(order)/100)):
            break
    alarms=starts[picked]
    m=dict(alerts=alarms.tolist(),fp=None if threshold is None else int(((s>threshold)&~y).sum()),
           threshold=threshold)
    if not y.any():
        return m
    a,b=np.flatnonzero(y)[[0,-1]]
    hits=alarms[(alarms<=b)&(alarms+240>a)]
    cand=order[(starts[order]<=b)&(starts[order]+240>a)]
    peak=s[y].max()
    m.update(AP=float(average_precision_score(y,s)),hit=int(len(hits)>0),
             delay=int(release[hits.min()+239]-a) if len(hits) else None,
             peak_pct=float((s<peak).mean()),peak=float(peak),
             rank=int(np.flatnonzero(order==cand[0])[0]+1) if len(cand) else None,
             pooled=float(window[cand[0]]) if len(cand) else None,
             nms_by=[int(starts[j]) for j in picked if len(cand) and
                     j!=cand[0] and abs(starts[j]-starts[cand[0]])<120])
    return m


def support(d,m):
    valid=np.logical_and.reduce([np.isfinite(d[k]) for k in m['arms']])
    valid[:m['r']]=False
    a,b=np.flatnonzero(valid)[[0,-1]]
    return max(m['cut'],int(d['e'][a])),int(d['e'][b+1])


def run(path):
    from TSB_AD.evaluation.basic_metrics import generate_curve
    m=json.loads(path.with_suffix('.json').read_text())
    d=dict(np.load(path))
    name=path.stem
    e=d['e']
    cut=m['cut']
    lo,hi=support(d,m)
    if name[:3].isdigit():
        other=path.parent/(name[:3]+('_shift' if len(name)==3 else ''))
        a,b=support(dict(np.load(other.with_suffix('.npz'))),json.loads(other.with_suffix('.json').read_text()))
        lo,hi=max(lo,a),min(hi,b)
    starts=np.arange(cut,hi-239,60)
    starts=starts[starts>=lo]-lo
    y=d['y'][lo:hi].astype(bool)
    assert y.sum()==d['y'][cut:].sum() and len(starts)
    idx=np.searchsorted(e,np.arange(lo,hi),side='right')-1
    w=int(find_length_rank(d['x'][cut:,None],rank=1))
    res={}
    for arm in m['arms']:
        v=d[arm]
        ref=v[:m['r']]
        threshold=float(np.nanmax(ref)) if np.isfinite(ref).any() else None
        s=v[idx].astype(float)
        assert np.isfinite(s).all()
        z=measure(s,y,starts,e[idx+1]-1-lo,threshold)
        if y.any():
            z['VUS']=vus(y,s,w)
            if name=='alternate_0' and arm=='C3':
                assert np.isclose(z['VUS'],generate_curve(y.astype(int),s,w,'opt',250)[7])
        z['coverage']=float(np.diff(e)[np.isfinite(v)&(e[1:]>cut)].sum()-
            max(0,cut-e[m['r']])*int(np.isfinite(v[m['r']])))/(len(d['y'])-cut)
        res[arm]=z
    if y.any():
        for val in res.values():
            val['delta_hit']=val['hit']-res['C0']['hit']
    root=Path('artifacts')
    root.mkdir(exist_ok=True)
    m.update(metrics=res,lo=lo,hi=hi,T=len(d['y']),window=w,candidates=len(starts),
             event=(np.flatnonzero(y)[[0,-1]]+lo).tolist() if y.any() else None,
             unavailable=sorted({'C3','L3','C3x5','L5'}-res.keys()))
    (root/f'{name}.json').write_text(json.dumps(m,allow_nan=False))
    # Lossless run-length point scores; cycle i maps to [e[i],e[i+1]).
    np.savez_compressed(root/f'{name}.npz',e=e,coverage=np.arange(lo,hi,dtype=int)[[0,-1]],
                        **{a:d[a] for a in res})
    print(name,lo,hi)


if __name__=='__main__':
    for path in sorted(Path('scores').glob('*.npz')):
        if path.name[:3].isdigit()==(sys.argv[1]=='real'):
            run(path)
