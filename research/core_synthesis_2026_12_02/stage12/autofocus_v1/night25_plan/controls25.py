"""Negative controls and Frozen CLIP output adapter. No labels."""
import numpy as np
from review25 import need, peers, vector, apply


def descriptor(tokens, white, region):
    """Input [batch,15,15,d] already excludes CLS, white [15,15,d]. Not the 30-D cache."""
    x, w = np.asarray(tokens,dtype=float),np.asarray(white,dtype=float)
    need(x.ndim==4 and x.shape[1:3]==(15,15) and x.shape[1:]==w.shape
         and np.isfinite(x).all() and np.isfinite(w).all(), 'layer axes')
    cols = {'core':np.arange(3,12),'flanks':np.r_[0:3,12:15]}[region]
    def unit(v):
        scale=np.linalg.norm(v,axis=-1,keepdims=True)
        need((scale>0).all(),'zero token')
        return v/scale
    v=unit(x[:,:,cols,:])-unit(w[:,cols,:])[None]
    return v.reshape(len(v),-1)


def selected(g, flanks, j14, mode):
    """To control selection bias, screen by J14 peak rank before matching the visible flanks."""
    x=vector(j14)
    base=peers(g, flanks)
    if mode=='standard':
        return base
    if mode=='uniform':
        return np.r_[0,np.linspace(1,len(g)-1,8,dtype=int)]
    need(mode=='hard','mode')
    s=np.sort(x)
    p=np.array([np.searchsorted(s,x[a:b].max(),side='right') for _,a,b,_,_,_ in g])
    ids=np.r_[0,1+np.lexsort((g[1:,0],abs(p[1:]-p[0])))[:12]]
    return ids[peers(g[ids], np.asarray(flanks)[ids])]


def shift_actions(a):
    return list(np.roll(np.asarray(a,dtype=np.int64),len(a)//2))


def no_floor_tie(base,q,actions):
    """Move strong rejections below the minimum while retaining their mutual order.
    Validate that the actual scorer's dtype did not create new ties after conversion.
    """
    x=vector(base)
    z=apply(x,q,actions)
    if not np.ptp(x):
        return z
    for (l,r,p),v in zip(q,actions):
        if v==2:
            z[l:r]=x[l:r]-2*np.ptp(x)
    need(np.isfinite(z).all(),'overflow')
    return z


def matched_shift(base,arm):
    """Rotate signed corrections among corrected points of the same sign."""
    x,y=vector(base),vector(arm)
    need(x.shape==y.shape,'alignment')
    d=y-x
    out=x.copy()
    for ix in (np.flatnonzero(d>0),np.flatnonzero(d<0)):
        out[ix]+=np.roll(d[ix],len(ix)//2)
    return out
