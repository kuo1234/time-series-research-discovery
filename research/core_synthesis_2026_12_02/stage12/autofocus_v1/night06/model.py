import numpy as np
from geom import midrank,peaks

def zscore(v,mask):
    med=np.median(v[mask]);s=1.4826*np.median(abs(v[mask]-med))
    return (v-med)/s if s>1e-8 else np.zeros_like(v)

def extract(x):
    d,f,l=[x[k] for k in ('d','fine','local')];n=len(d);t=np.arange(n)
    assert d.shape==f.shape==l.shape==(n,) and all(np.isfinite(y).all() for y in x.values())
    ok=(t>=2)&(t<n-2)&(t%60>=2)&(t%60<=57);mask=np.ones(n,bool)
    for a,b in x['boxes']:ok[max(0,a-2):b+2]=False;mask[a:b]=False
    st=x['starts'];i=np.searchsorted(st+60,t,side='right');j=t-st[i];dual=x['dual'].astype(float)
    assert dual.shape==(len(st),60) and j.min()>=0 and j.max()<60 and ok.any()
    ink=dual[i,j];v=np.empty(n)
    for c in range(60):
        rows=np.flatnonzero(j==c);dist=abs(np.arange(60)-c);flank=np.flatnonzero((dist>=3)&(dist<=8))
        v[rows]=ink[rows]-np.median(dual[i[rows,None],flank],axis=1)
    pos=np.maximum(v,0.);ag=np.minimum(midrank(f),midrank(l));peaks_all=np.unique(np.concatenate([peaks(y) for y in (d,f,l)]));q=peaks_all[ok[peaks_all]]
    def top(values,points,count):
        order=points[np.argsort(-values,kind='stable')]
        return order[np.sort(np.unique(order//60,return_index=True)[1])[:count]]
    seeds=np.union1d(top(d[q],q,12),top(ag[q],q,12));assert len(seeds)
    def maxima(signal):return np.pad(np.lib.stride_tricks.sliding_window_view(signal,5).max(axis=1),2)
    ranked=top(midrank(ag[seeds])+midrank(maxima(pos)[seeds]),seeds,4)
    def center(p):return min(range(p-2,p+3),key=lambda c:(-pos[c],abs(c-p),c))
    stroke=maxima(zscore(v,mask));strength=maxima(np.median([zscore(y.astype(float),mask) for y in (d,f,l)],axis=0));raw=np.minimum(stroke,strength)
    nc=(n+59)//60
    cells=np.full(nc,-np.inf);np.maximum.at(cells,t[ok]//60,raw[ok]);ref=cells[np.isfinite(cells)]
    med,hi=np.quantile(ref,[.5,.9]);decoys=[]
    pad=np.full(nc*60,-np.inf);pad[t[ok]]=stroke[ok]
    for shift in np.linspace(1,nc-1,min(nc-1,63),dtype=int):
        mx=np.minimum(np.roll(pad,60*shift)[t[ok]],strength[ok]).max()
        if np.isfinite(mx):decoys.append(mx)
    rows=[]
    for k,u in enumerate(ranked):
        p=int(u);r=float(raw[p]);cal=float((r-med)/(hi-med)) if hi-med>1e-8 else 0.
        rank=float(((ref<r).sum()+.5*(ref==r).sum())/len(ref));allow=bool(len(decoys)>=19 and 20*sum(a<r for a in decoys)>=19*len(decoys))
        rows.append(dict(pair=[p,center(p)],RAW=r,CAL=cal,RANK=rank,gate=allow,index=k))
    return rows

MODES=('RAW','CAL','RANK','SPREAD','G_RAW','G_CAL','TRUNC')
def choose(keys,records,limit):
    candidates=[(k,t) for k in keys for t in records[k][2:]]
    out={}
    for mode in MODES:
        if mode=='TRUNC':out[mode]=out['CAL'][:len(out['G_CAL'])];continue
        def order(item):
            k,t=item;channel='RAW' if mode=='SPREAD' else mode.removeprefix('G_')
            return (t['index'] if mode=='SPREAD' else 0,-t[channel],-t['RAW'] if mode=='RANK' else 0,t['index'],k)
        out[mode]=[(k,t['index']) for k,t in sorted(candidates,key=order) if not mode.startswith('G_') or t['gate']][:limit]
    return out
