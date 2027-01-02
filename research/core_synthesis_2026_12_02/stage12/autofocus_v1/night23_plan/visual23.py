"""NIGHT23 reference kernels. Small CPU fixtures and parity reference only.
No file access, learned parameters, label or source inputs. Production should batch.
"""
import numpy as np

def require(ok):
    if not ok:
        raise ValueError('invalid NIGHT23 input')

def ranks(x):
    v=np.asarray(x,dtype=float)
    require(v.size and np.isfinite(v).all())
    a=np.sort(v.ravel())
    return (np.searchsorted(a,v)+np.searchsorted(a,v,side='right'))/(2*v.size)

def descriptors(x):
    """Three columns, replicated edge. Input is one grid in time order."""
    v=np.asarray(x,dtype=float)
    require(v.ndim==3 and v.shape[1:]==(15,30) and len(v)>0 and np.isfinite(v).all())
    return np.concatenate([v, v[:,np.maximum(np.arange(15)-1,0)]/np.sqrt(2),
                           v[:,np.minimum(np.arange(15)+1,14)]/np.sqrt(2)],axis=2)

def eligible(t,i,w,cap):
    require(cap in (None,64))
    keep=np.flatnonzero(np.abs(t-t[i])>=w)
    if cap and len(keep)>cap:
        keep=keep[np.linspace(0,len(keep)-1,cap,dtype=int)]
    return keep

def cross(x,t,w,cap=None,mode='free'):
    """Exact reference. Each different frame casts one vote. Return raw, counts, indices.
    modes: same, free across all columns, shifted-same negative control.
    """
    t=np.asarray(t)
    z=descriptors(x)
    require(w in (60,240,960) and t.dtype==np.int64 and t.shape==(len(z),)
            and t[0]>=0 and np.all(t[1:]>t[:-1]) and mode in ('free','same','shift'))
    cnt=np.zeros(len(t),dtype=int)
    score=np.full((len(t),15),np.nan)
    witness=np.full((len(t),15,3,2),-1,dtype=int)
    for i in range(len(t)):
        ids=eligible(t,i,w,cap)
        cnt[i]=len(ids)
        if len(ids)<3:
            continue
        for c in range(15):
            cols=np.arange(15) if mode=='free' else np.array([(c+(mode=='shift'))%15])
            dist=np.sum((z[ids[:,None],cols]-z[i,c])**2,axis=-1)
            best=dist.argmin(1)
            cost=dist[np.arange(len(ids)),best]
            pick=np.argsort(cost,kind='stable')[:3]
            score[i,c]=np.sqrt(cost[pick[-1]]/60.)
            witness[i,c,:,0]=ids[pick]
            witness[i,c,:,1]=cols[best[pick]]
    return score,cnt,witness

def project(n,w,t,raw,cnt):
    """Paint only after grid-wise calibration. Invalid coordinates are NaN."""
    t=np.asarray(t)
    raw=np.asarray(raw)
    cnt=np.asarray(cnt)
    require(type(n) is int and w in (60,240,960) and n>=w and len(t)
            and t.dtype==np.int64 and np.all(np.diff(t)>0) and t[0]>=0 and t[-1]+w<=n
            and raw.shape==(len(t),15) and cnt.shape==(len(t),) and (cnt>=0).all())
    good=cnt>=3
    v=np.full(raw.shape,np.nan)
    if good.any():
        v[good]=ranks(raw[good])
    pts=np.arange(n)
    frame=np.searchsorted((t[1:]+t[:-1]+w-1)//2,pts)
    u=pts-t[frame]
    keep=(u>=0)&(u<w)&good[frame]
    out=np.full(n,np.nan)
    out[keep]=v[frame[keep],np.minimum(14,240*u[keep]//(w-1)//16)]
    return out

def rank23(j,views,short,route='X'):
    """views[w] is [2,n] of percentiles or NaN. short is frozen R22 W60 max rank,
    unsupported = NaN. Never replace the original J14 or M2 files.
    """
    j,short=map(lambda x:np.asarray(x,dtype=float),(j,short))
    require(j.ndim==1 and j.size and np.isfinite(j).all() and j.shape==short.shape
            and route in ('X','B') and set(views)=={240,960})
    q=[]
    for a in [short,*[np.asarray(views[w],dtype=float) for w in (240,960)]]:
        require(not np.isinf(a).any() and np.all((a[np.isfinite(a)]>=0)&(a[np.isfinite(a)]<=1)))
    for w in (240,960):
        v=np.asarray(views[w],dtype=float)
        require(v.shape==(2,len(j)))
        # Agreement: smaller absolute excursion, neutral on conflict or missing view.
        low,high=v.min(0),v.max(0)
        q.append(np.where(low>.5,2*low-1,np.where(high<.5,2*high-1,0.)))
    a,b=q
    if route=='X':
        evidence=(a+b)/2
    else:
        # Sustained evidence from the interior of a 241-point interval.
        # Half-width 120, omit incomplete intervals. Only lift jointly supported regions.
        u=np.maximum(0,np.minimum(a,b))
        cs=np.r_[0.,u.cumsum()]
        evidence=np.zeros_like(j)
        if len(j)>=241:
            evidence[120:-120]=(cs[241:]-cs[:-241])/241.
        evidence[u<=0]=0.
    evidence=np.where((evidence<0)&(~np.isfinite(short)|(short>=.9)),0.,evidence)
    if np.ptp(j)==0:
        return j.copy()
    return j+.10*np.ptp(j)*evidence

def offers23(legal,f,a,z15,z30):
    """Full geometry first. Two proposals per window, no early min(z15,z30) veto.
    Capture pool before thresholding. Return offers and eligible-to-pay subset.
    Use legal.choose(f, approved_by_window) only after processing all five windows.
    """
    u,v=map(lambda x:np.asarray(x,dtype=float),(z15,z30))
    require(u.shape==v.shape==(61,) and np.isfinite(u).all() and np.isfinite(v).all())
    r,s=ranks(u),ranks(v)
    pairs={}
    for e,bad,_ in legal.trace(f,a,u.tolist()):
        if bad or e.r is None:
            continue
        i=e.d-a
        pairs.setdefault(e.p,[]).append((max(r[i],s[i]),r[i]+s[i],e.d,e))
    chosen=[]
    for key in (r,s):
        options=[p for p in pairs if all(abs(p-e.p)>=3 for e in chosen)]
        if not options:
            break
        p=min(options,key=lambda j:(-key[j-a],j))
        chosen.append(min(pairs[p])[-1])
    def ok(e):
        i,j=e.p-a,e.d-a
        return max(r[i],s[i])>=.95 and min(r[i],s[i])>=.75 and max(r[j],s[j])<=.50
    return chosen,[e for e in chosen if ok(e)]
