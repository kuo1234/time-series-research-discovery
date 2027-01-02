"""Fixed 35-file trace. No ground truth, model or global score fitting."""
import numpy as np
from common34 import check, vector, check_views, digest
from multiscale import mixture
from experts33 import proposals, decode, upper_tail


def geometry(x):
    n = x.size
    vector(x,n)
    count = np.zeros(n,np.uint8)
    avg,peak = np.zeros(n),np.zeros(n)
    for h in (0,120):
        g = max(0,(n-h)//240)
        sl = slice(h,h+240*g)
        if g:
            col = x[sl].astype(float).reshape(-1,16)
            avg[sl] += np.repeat(col.mean(1),16)
            peak[sl] += np.repeat(col.max(1),16)
            count[sl] += 1
    return dict(GEO=avg/np.maximum(1,count), GEO_MAX=peak/np.maximum(1,count),
                coverage=count, parent=np.array(digest({'res':x})))

# NIGHT21 space21.depth, unchanged. Only called on the specified regular grid.
def depth(x):
    """Mean negative log two-sided empirical tail over fixed, non-fitted directions."""
    check(x.ndim==3 and x.shape[1:]==(15,30) and np.isfinite(x).all() and len(x),'profiles')
    z = x.reshape(-1,30).astype(np.float64)
    rng = np.random.Generator(np.random.PCG64(2101))
    directions = 2*rng.integers(0,2,size=(24,30))-1
    directions = np.vstack((np.repeat(np.eye(2),15,axis=1),directions))
    out = np.zeros(len(z),np.float64)
    for d in directions:
        value = np.round(np.einsum('ij,j->i',z,d,optimize=False),6)
        order = np.argsort(value,kind='stable')
        v = value[order]
        split = np.r_[0,np.flatnonzero(v[1:]!=v[:-1])+1,len(v)]
        q = (split[:-1]+split[1:])/(2.*len(v))
        out[order] += np.repeat(-np.log(2*np.minimum(q,1-q)),np.diff(split))
    return (out/len(directions)).reshape(x.shape[:2])



def turn(x):
    v = np.zeros(len(x))
    v[1:-1] = np.maximum(0,((x[1:-1]-x[:-2])*(x[1:-1]-x[2:])).sum(axis=1))
    return v


def trace(data):
    n = check_views(data)
    count = np.zeros(n,np.uint8)
    scores = {}
    for phase in (0,1):
        frames = data[f'phase{phase}'].astype(float)
        g = frames.shape[1]
        if not g:
            continue
        sl = slice(120*phase,120*phase+240*g)
        count[sl]+=1
        def add(key,v):
            if key not in scores:
                scores[key] = np.zeros(n)
            scores[key][sl] += np.repeat(v.ravel(),16)
        for layer,x in zip((4,8,12),frames):
            add(f'ENERGY{layer}',np.sqrt(np.mean(x[:,:,:15]**2,axis=2)))
            add(f'DEPTH{layer}',depth(x))
        x=frames[0]
        z=x-np.median(x,axis=0) if g>1 else x-np.median(x,axis=1,keepdims=True)
        z=z.reshape(-1,30)
        norm = np.linalg.norm(z,axis=1,keepdims=True)
        u=z/(norm+max(np.median(norm),1e-12))
        add('RAW_TURN',turn(x.reshape(-1,30)))
        add('CENTER_TURN',turn(z))
        v=turn(u)
        add('UNIT_TURN',v)
        tail=upper_tail(v)
        add('RANK_TURN',np.where(v>1e-12,1-tail,0))
        add('L4_PULSE',np.where((v>1e-12)&(tail<1),1/(1+48*tail**2),0))
        keep = v.copy()
        keep[np.isin(np.arange(15*g)%15,[0,14])] = 0.
        add('INTERIOR_TURN',keep)
        edges = mixture([proposals(layer) for layer in frames])
        states = [e for e in edges if e[0]==1]
        for arm in ('FREE','MAX','JOINT'):
            add('STATE_'+arm,decode(15*g,states,arm)[1])
    check(bool(scores),'no regular W240 frame')
    return dict(parent=np.array(digest(data)), coverage=count,
                **{k:v/np.maximum(count,1) for k,v in scores.items()})
