"""Independent W60 proposal masks and an in-cell refinement. No label access."""
import numpy as np
from field29 import vec
from boundary29 import peaks


def cells(q,key,u,mode='either'):
    """Return a disjoint elementary cell [l,r), proposal t and evidence per cell."""
    x=vec(u)
    q,k=np.asarray(q),np.asarray(key)
    if (mode not in ('either','both','u') or q.shape!=(2,len(x)) or k.shape!=q.shape
            or k.dtype.kind!='i' or q.dtype.kind not in 'iuf' or np.isinf(q).any()
            or np.any((q<0)|(q>1)) or np.any(k< -1) or not np.array_equal(k>=0,np.isfinite(q))
            or np.any((x<0)|(x>1))):
        raise ValueError('geometry or percentile')
    ok=np.zeros_like(k,bool)
    for j in range(2):
        same=k[j,1:]==k[j,:-1]
        if np.any(same&(k[j,1:]>=0)&(q[j,1:]!=q[j,:-1])):
            raise ValueError('within column variation')
        starts=np.r_[0,np.flatnonzero(~same)+1]
        ids=k[j,starts]
        if np.unique(ids[ids>=0]).size!=(ids>=0).sum():
            raise ValueError('disconnected key')
        if np.any((np.diff(np.r_[starts,len(x)])>4)&(ids>=0)):
            raise ValueError('invalid W60 support')
        z=np.zeros(len(starts),bool)
        z[peaks(q[j,starts],.5)]=True
        ok[j]=np.repeat(z,np.diff(np.r_[starts,len(x)]))
    edges=np.r_[0,np.flatnonzero((k[:,1:]!=k[:,:-1]).any(axis=0))+1,len(x)]
    if mode=='u':
        live=np.zeros(len(x),bool)
        live[peaks(x,.5)]=True
        active=np.logical_or.reduceat(live,edges[:-1]) & (k[:,edges[:-1]]>=0).any(axis=0)
    else:
        active=(ok.any(axis=0) if mode=='either' else ok.all(axis=0))[edges[:-1]]
    out=[]
    for j in np.flatnonzero(active):
        a,b=int(edges[j]),int(edges[j+1])
        if mode=='u':
            indices=a+np.flatnonzero(live[a:b])
            t=int(indices[np.argmax(x[indices])])
        else:
            t=a+int(np.argmax(x[a:b]))
        out.append((a,b,t,float(x[t])))
    return sorted(out,key=lambda z:(-z[3],z[2]))


def micro(base,proposals):
    """Move the best free in-cell score to the proposed point by a single swap."""
    x=vec(base)
    top=x.max()
    y=x.copy()
    used=np.zeros(len(x),bool)
    swaps=[]
    for a,b,t,_ in proposals:
        if not 0<=a<=t<b<=len(x) or used[a:b].any() or b-a>4:
            raise ValueError('invalid cells')
        used[a:b]=True
        if x[t]==top:
            continue
        pool=np.arange(a,b)
        pool=pool[x[pool]<top]
        j=int(pool[np.argmax(x[pool])])
        if x[j]>x[t]:
            y[t],y[j]=x[j],x[t]
            swaps.append((t,j))
    return y,swaps
