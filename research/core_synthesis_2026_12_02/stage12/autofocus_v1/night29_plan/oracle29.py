"""Isolated P29 only. Do not import this module in the blind host."""
import numpy as np
from field29 import vec


def cohort(y,anchors,left,right,c,one=False,keep_false=False):
    label=np.asarray(y)
    if label.ndim!=1 or not label.size or not np.isin(label,[0,1]).all():
        raise ValueError('binary labels')
    n=len(label)
    truth=np.flatnonzero(np.diff(np.r_[False,label.astype(bool),False])).reshape(-1,2)
    owner=np.full(n,-1,dtype=int)
    for i,(a,b) in enumerate(truth):
        owner[a:b]=i
    t,l,r,v=map(np.asarray,(anchors,left,right,c))
    if (any(z.ndim!=1 or z.dtype.kind not in 'iu' or z.shape!=t.shape for z in (t,l,r))
            or v.shape!=t.shape or v.dtype.kind not in 'iuf' or not np.isfinite(v).all() or np.any((v<0)|(v>1))
            or np.any((l<0)|(l>t)|(t>=r)|(r>n)) or len(np.unique(t))!=len(t)):
        raise ValueError('objects')
    out=[]
    used=set()
    for j in np.lexsort((t,-v.astype(float))):
        p=int(t[j])
        i=owner[p]
        if i<0:
            if keep_false:
                out.append((l[j],r[j],l[j],r[j],v[j],-1))
        elif not one or i not in used:
            a,b=truth[i]
            start=min(n-(b-a),max(0,p-(b-a-1)//2))
            out.append((start,start+b-a,a,b,v[j],int(i)))
            used.add(i)
    return out


def paint(u,records,arm):
    """A=centered on anchor with true length; B=actual boundaries."""
    out=.5*vec(u)
    cover=np.zeros(len(out)+1,dtype=np.int64)
    for a,b,l,r,c,_ in records:
        start,stop={'00':(a,b),'10':(max(a,l),min(b,r)),'01':(min(a,l),max(b,r)),
                    '11':(l,r),'left':(l,b),'right':(a,r)}[arm]
        if not 0<=start<stop<=len(out):
            raise ValueError('geometry')
        np.maximum(out[start:stop],c,out=out[start:stop])
        cover[start]+=1
        cover[stop]-=1
    return out,cover.cumsum()[:-1]


def attribution(y00,y10,y01,y11):
    a,b,c,d=np.broadcast_arrays(*[np.asarray(z,float) for z in (y00,y10,y01,y11)])
    if not np.isfinite([a,b,c,d]).all():
        raise ValueError('incomplete factorial')
    return (b-a+d-c)/2,(c-a+d-b)/2,d-b-c+a
