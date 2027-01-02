"""Isolated source-cluster arithmetic. Inputs are paired file differences."""
import numpy as np


def paired(delta, source):
    delta=np.asarray(delta,dtype=np.float64)
    source=np.asarray(source)
    if not (delta.ndim==1 and delta.size and np.isfinite(delta).all()
            and source.shape==delta.shape and source.dtype.kind in 'iu'):
        raise ValueError('file differences and integer source ids')
    _,idx=np.unique(source,return_inverse=True)
    size=np.bincount(idx)
    n=len(size)
    if n<2:
        raise ValueError('need at least two groups')
    total=np.bincount(idx,weights=delta)
    mean=total/size
    draws=np.random.Generator(np.random.PCG64(16)).multinomial(n,np.ones(n)/n,size=10000)
    def measure(center,samples):
        lo,hi=np.quantile(samples,[.025,.975])
        p=(1+int((np.abs(samples-center)>=abs(center)).sum()))/10001
        return dict(value=float(center),lo=float(lo),hi=float(hi),p=p)
    return dict(files=len(delta),sources=n,
                file=measure(total.sum()/len(delta), (draws@total)/(draws@size)),
                equal=measure(mean.mean(),draws@mean/n),
                positive=int((total>0).sum()),drop_top=float(total.sum()-total.max()),
                drop_two=float(total.sum()-np.sort(total)[-2:].sum()))


def holm(values):
    p=np.asarray(values,dtype=float)
    if p.ndim!=1 or not np.all((p>=0)&(p<=1)):
        raise ValueError('probabilities')
    order=np.argsort(p,kind='stable')
    adjusted=np.empty_like(p)
    adjusted[order]=np.minimum(1,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
    return adjusted
