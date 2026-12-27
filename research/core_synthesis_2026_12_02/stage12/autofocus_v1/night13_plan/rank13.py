"""NIGHT13 proposal only. In-memory CPU function for NIGHT10 protected.py map names.
No fitting, identifiers, annotation, source, official window or cross-file state.
"""
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from scipy.ndimage import maximum_filter1d


def midrank(x):
    return (rankdata(x, method='average')-.5)/len(x)


def runs(mask):
    return np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2)


def bi(x,span):
    def avg(z):
        return pd.Series(z,dtype=float).ewm(span=span,adjust=True).mean().to_numpy()
    return .5*(avg(x)+avg(x[::-1])[::-1])


def eligible(long_rank):
    # A return below the threshold is a hard barrier. No interpolation across it.
    mask=np.zeros(len(long_rank),bool)
    for a,b in runs(long_rank>=.70):
        if b-a>=61:
            mask[a:b]=True
    return mask


def local_reorder(raw,support,locked):
    # Freeze excluded sites and all original amplitudes in each accepted interval.
    # A locked point still supplies context. Excluded intervals never supply context.
    lifted=raw.copy()
    perm=raw.copy()
    for a,b in runs(support):
        sig=raw[a:b]
        span=min(max(1,len(raw)//100),240,max(1,(b-a)//3))
        near=bi(sig,span)
        ids=np.flatnonzero(~locked[a:b])
        proposal=.5*(sig[ids]+near[ids])
        lifted[a+ids]=proposal
        order=np.argsort(proposal,kind='stable')
        perm[a+ids[order]]=np.sort(sig[ids],kind='stable')
    return lifted,perm


def predict(maps):
    names=('d','w2','c','c2','deep','fine','local')
    ar={k:np.asarray(maps[k],dtype=np.float64) for k in names}
    w=ar['w2']
    if w.ndim!=1 or not w.size or not all(x.shape==w.shape and np.isfinite(x).all() for x in ar.values()):
        raise ValueError('Expected aligned finite 1-D score maps for one file.')
    s=min(240,max(1,len(w)//100))
    cap=bi(w,s)
    m=ar['d']
    h=bi(m,max(1,len(w)//100))
    from scipy.special import ndtri
    B=int((h>h.mean()+ndtri(.9)*h.std()).sum())
    top=np.zeros(len(m),bool)
    top[np.argsort(-m,kind='stable')[:B]]=True
    segments=len(runs(top))
    gate=bool(segments and B>=90*segments)
    # Use exactly the long maps of NIGHT10, without the central 61-point dilation.
    support_rank=np.minimum.reduce([midrank(ar[k]) for k in ('c','c2','deep')])
    support=eligible(support_rank)
    peak=np.minimum(midrank(ar['fine']),midrank(ar['local']))
    locked=(peak>=.975)&(peak==maximum_filter1d(peak,size=9,mode='nearest'))
    direct,perm=local_reorder(w,support,locked)
    _,unlocked=local_reorder(w,support,np.zeros_like(locked))
    # Same mask sizes pre-clipping. Edge wrap can split a run. Recheck length.
    shifted=eligible(np.roll(support_rank,len(w)//2))
    _,control=local_reorder(w,shifted,locked)
    out=dict(M2=m.copy(),W2=w.copy(),CAP240=cap,FILE90=(cap if gate else w).copy(),
             LOCAL=direct,PERM=perm,NO_LOCK=unlocked,SHIFT=control)
    assert np.array_equal(perm[~support|locked],w[~support|locked])
    assert np.array_equal(np.sort(perm),np.sort(w))
    return out,dict(B=B,segments=segments,file90=gate,eligible=int(support.sum()),
                    bands=len(runs(support)),locked_in_bands=int((locked&support).sum()),
                    changed=int(np.count_nonzero(w!=perm)),shift_eligible=int(shifted.sum()))
