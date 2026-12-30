"""Offline metric sensitivity for a single already-scored file. Never use for prediction.
Test with python -IB quadrature.py under TSB_AD 1.5, NumPy 1.26.4.
curve(s, y, w, parts=True) returns 5 scores (125,250,500,1000,all),
then the 5 area bands under 250 and all at identical per-file endpoints.
Use the same score precision and the same rank-1 window w in both arms.
"""
import numpy as np


def curve(s,y,w,counts=(125,250,500,1000),parts=False):
    s=np.asarray(s,dtype=np.float64)
    y=np.asarray(y)
    if not (s.ndim==1 and y.shape==s.shape and np.isfinite(s).all()
            and np.isin(y,[0,1]).all() and 0<y.sum()<len(y)
            and isinstance(w,(int,np.integer)) and w>=0):
        raise ValueError('Invalid scored series or window')
    if parts and tuple(counts)!=(125,250,500,1000):
        raise ValueError('Use the standard 250 grid to align bands')
    _,inv,count=np.unique(-s,return_inverse=True,return_counts=True)
    n=len(s);pred=np.cumsum(count)
    cut=[np.searchsorted(pred,np.linspace(0,n-1,q).astype(int),side='right') for q in counts]
    k=np.flatnonzero(y)
    a=k[np.r_[True,np.diff(k)>1]]
    b=k[np.r_[np.diff(k)>1,True]]
    ds=np.arange(1,w//2+1)
    edges=np.r_[a[:,None]-ds,b[:,None]+ds].ravel()
    dist=np.tile(ds,2*len(a))
    ok=(edges>=0)&(edges<n)
    edges,dist=edges[ok],dist[ok]
    keep=y[edges]==0
    edges,dist=edges[keep],dist[keep]
    # Only ranks adding true or extended support can change recall.
    use=np.unique(np.concatenate([inv[k],inv[edges],*cut]))
    idx=np.searchsorted(use,inv)
    cut=[np.searchsorted(use,i) for i in cut]
    real=np.bincount(idx[k],minlength=len(use)).cumsum()
    tot=np.zeros(len(cut)+1)
    band=np.zeros((2,5))
    found=np.minimum.reduceat(idx[k],np.searchsorted(k,a))
    for r in range(w//2+1):
        if r:
            found=np.minimum(found,np.minimum(idx[np.maximum(0,a-r)],idx[np.minimum(n-1,b+r)]))
        seqparts=np.r_[0,1+np.flatnonzero(b[:-1]+r<a[1:]-r)]
        starts=np.minimum.reduceat(found,seqparts)
        ex=np.bincount(starts,minlength=len(use)).cumsum()/len(seqparts)
        good=dist<=r
        coords,ci=np.unique(edges[good],return_inverse=True)
        d=dist[good]
        for z in range(2*r,min(2*r+2,w+1)):
            if r:
                wt=np.minimum(1,np.bincount(ci,weights=np.sqrt(1-d/z)))
                soft=np.bincount(idx[coords],weights=wt,minlength=len(use)).cumsum()
            else:soft=0
            tp=real+soft
            rec=ex*np.minimum(1,tp/(len(k)+.5*soft))
            pr=tp/pred[use]
            for j,u in enumerate(cut):
                tot[j]+=np.diff(rec[u],prepend=0)@pr[u]
            tot[-1]+=np.diff(rec,prepend=0)@pr
            if parts:
                u=cut[1]
                assert len(u)==250
                exact=np.cumsum(np.diff(rec,prepend=0)*pr)[u]
                approx=np.cumsum(np.diff(rec[u],prepend=0)*pr[u])
                band+=np.diff(np.stack((approx,exact))[:,[0,1,2,24,249]],axis=1,prepend=0)
    if parts:
        assert np.allclose(band.sum(1),tot[[1,-1]])
        return np.r_[tot,band.ravel()]/(w+1)
    return tot/(w+1)


def test():
    from TSB_AD.evaluation.basic_metrics import basic_metricor
    m=basic_metricor()
    for i in range(12):
        rng=np.random.default_rng(500+i)
        s=rng.integers(0,15,40)
        y=rng.integers(0,2,40)
        if i==10:
            s[:]=0
        if i==11:
            s=np.arange(40)
            y[:]=0
            y[[0,3,7,39]]=1
        w=i+1
        oracle=[m.RangeAUC_volume_opt(y,s,w,j)[-1] for j in [11,40,60,250]]
        np.testing.assert_allclose(curve(s,y,w,[11,40,60,250]),oracle+oracle[1:2],
                                   atol=1e-12,rtol=0)
        a=curve(s,y,w,parts=True)
        np.testing.assert_allclose([a[1],a[4],a[5:10].sum(),a[10:].sum()],
                                   [oracle[3],oracle[1]]*2,atol=1e-12,rtol=0)
    print('12 synthetic inputs, native 11/40/60/250 plus exhaustive ties and band sums passed')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Run without -O')
    test()
