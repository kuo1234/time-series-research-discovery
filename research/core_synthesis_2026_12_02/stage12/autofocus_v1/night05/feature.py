import numpy as np
from geometry import midrank
def candidates(x,e,m):
    n=len(x['d']);t=np.arange(n);ok=(t>=2)&(t<n-2)&(t%60>=2)&(t%60<=57);outside=np.ones(n,bool)
    for a,b in x['boxes']:ok[max(0,a-2):b+2]=False;outside[a:b]=False
    st=x['starts'];idx=np.searchsorted(st+60,t,side='right');j=t-st[idx];dual=x['dual'].astype(float);ink=dual[idx,j];vals=np.empty(n)
    for col in range(60):
        local=np.flatnonzero(j==col);neighbors=abs(np.arange(60)-col);flank=np.flatnonzero((neighbors>=3)&(neighbors<=8));vals[local]=ink[local]-np.median(dual[idx[local,None],flank],axis=1)
    def scale(v):
        md=np.median(v[outside]);mad=1.4826*np.median(abs(v[outside]-md));return (v-md)/mad if np.isfinite(mad) and mad>1e-8 else np.zeros_like(v)
    signed=scale(vals);strength=np.median([scale(x[k].astype(float)) for k in ('d','fine','local')],axis=0);ag=np.minimum(midrank(x['fine']),midrank(x['local']));refs=np.sort(np.maximum(0.,vals[ok]));both=set(p//60 for p,c in e)&set(p//60 for p,c in m)
    r=[]
    for p,c in dict.fromkeys(e+m):
        assert ok[p] and abs(p-c)<=2
        peak=max(0.,vals[c]);w=(np.searchsorted(refs,peak,'left')+np.searchsorted(refs,peak,'right'))/(2.*len(refs))
        r.append(dict(p=p,c=c,GEO=float(np.sqrt(ag[p]*w)),BRUSH=float(w),ROBUST=float(min(signed[p-2:p+3].max(),strength[p-2:p+3].max())),VOTE=float((p//60 in both)+.5*(ag[p]+w))))
    return r
