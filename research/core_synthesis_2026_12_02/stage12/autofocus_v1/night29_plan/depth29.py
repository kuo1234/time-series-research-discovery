"""G29 exploratory CPU reader of the host's frozen GPU output. No model imports."""
import numpy as np
from field29 import pct

LAYERS=(4,8,12)


def read_layers(grids,blank):
    """Matching [batch,15,15,896] raw residual grids. Rows first, no CLS."""
    if set(grids)!=set(LAYERS) or set(blank)!=set(LAYERS):
        raise ValueError('layer keys')

    def unit(x):
        v=np.asarray(x,dtype=np.float64)
        if not np.isfinite(v).all() or v.ndim!=4 or v.shape[1:]!=(15,15,896):
            raise ValueError('bad grid')
        norm=np.linalg.norm(v,axis=-1,keepdims=True)
        if (norm==0).any():
            raise ValueError('zero token')
        return v/norm

    out={}
    last=None
    for j in LAYERS:
        if np.shape(blank[j])!=(15,15,896):
            raise ValueError('one blank per layer')
        now=unit(grids[j])-unit(np.asarray(blank[j])[None])
        length=np.linalg.norm(now,axis=-1)
        out['energy'+str(j)]=np.sqrt(np.mean(length**2,axis=1))
        if last is not None:
            if now.shape!=last.shape:
                raise ValueError('frame count')
            denom=length+np.linalg.norm(last,axis=-1)
            diff=np.linalg.norm(now-last,axis=-1)
            change=np.divide(diff,denom,out=np.zeros_like(diff),where=denom>0)
            out['turn'+str(j)]=np.sqrt(np.mean(change**2,axis=1))
        last=now
    return out


def calibrated(values):
    """One full same-width, same-phase column bank, rank down time at each column."""
    a=np.asarray(values)
    if a.ndim!=2 or a.shape[1]!=15 or not np.isfinite(a).all() or len(a)<4:
        raise ValueError('need four valid regular images')
    return np.column_stack([pct(col) for col in a.T])
