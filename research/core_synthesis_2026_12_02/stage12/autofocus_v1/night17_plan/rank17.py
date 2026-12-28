"""NIGHT17 blind rank candidates and an independent readout protection test."""
import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.special import ndtri
from scipy.stats import rankdata
import pandas as pd

NEW = ("R17", "R17_SHORT", "R17_LONG", "R17_SHIFT", "T17", "RT17", "A17")


def need(ok,msg):
    if not ok:
        raise ValueError(msg)


def mid(v):
    return (rankdata(v,method="average")-.5)/len(v)


def contrast(v,h):
    """Center width 2h+1, two equal flanks separated by h. Ignore incomplete sites."""
    n = len(v)
    w = 2*h+1
    start = np.arange(n)-h
    keep = (start>=w+h)&(start+2*w+h<=n)
    left = start[keep]
    s = np.r_[0.,np.cumsum(v,dtype=float)]
    def avg(z):
        return (s[z+w]-s[z])/w
    d = np.zeros(n)
    d[keep] = avg(left)-np.maximum(avg(left-w-h),avg(left+w+h))
    return d


def transport(j, proposal, lock):
    """Stable score permutation. Preserve every locked value, and the exact file histogram."""
    free = np.flatnonzero(~lock)
    out = j.copy()
    order = np.lexsort((free,j[free],proposal[free]))
    out[free[order]] = np.sort(j[free],kind="stable")
    need(np.array_equal(out[lock],j[lock]) and np.array_equal(np.sort(out),np.sort(j)),"transport")
    return out


def context(x, curves):
    j = curves["J14"]
    s = mid(j)
    fine = np.minimum(mid(x["fine"]),mid(x["local"]))
    coarse = np.minimum.reduce([mid(x[k]) for k in ("c","c2","deep")])
    short = np.maximum.reduce([contrast(fine,h) for h in (0,2,7)]).clip(0,1)
    long = np.maximum.reduce([contrast(coarse,h) for h in (30,120,480)]).clip(0,1)
    # Positive center-surround support and absolute evidence must agree.
    a = short*fine
    b = long*coarse
    signal = np.maximum(a,b)
    lock = (s>=.995) | ((fine>=.975)&(fine==maximum_filter1d(fine,9,mode="nearest")))
    free = np.flatnonzero(~lock)
    shifted = signal.copy()
    shifted[free] = np.roll(signal[free],len(free)//2)
    t = mid(curves["R_TAPER"])
    # Limit influence of the high-variance auxiliary ranking.
    base = s+.5*np.clip(t-s,-.06,.06)
    fields = dict(R17=s+.15*signal, R17_SHORT=s+.15*a, R17_LONG=s+.15*b,
                  R17_SHIFT=s+.15*shifted, T17=base, RT17=base+.15*signal)
    out = {k:transport(j,v,lock) for k,v in fields.items()}
    return out,dict(locked=int(lock.sum()),short=int((a>0).sum()),long=int((b>0).sum()),
                    duplicate=bool(np.array_equal(x["c"],x["c2"])),
                    moved={k:int(np.count_nonzero(v!=j)) for k,v in out.items()})


def runs(mask):
    return np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2)


def smooth(v,cap):
    span = max(1,len(v)//100)
    span = min(span,240) if cap else span
    def avg(z):
        return pd.Series(z,dtype=float).ewm(span=span,adjust=True).mean().to_numpy()
    return (avg(v)+avg(v[::-1])[::-1])*.5


def views(v,cap,k=None):
    z = smooth(v,cap)
    if k is None:
        mask = z > z.mean()+ndtri(.9)*z.std()
    else:
        mask = np.zeros(len(v),bool)
        mask[np.argsort(-z,kind="stable")[:k]]=True
    intervals = runs(mask)
    def peaks(values):
        keep = np.zeros(len(mask),bool)
        for left,right in intervals:
            keep[left+values[left:right].argmax()]=True
        return keep
    return mask,peaks(z),peaks(v)


def covers(old,new):
    """New touches every interval of length >=61 touched by old."""
    return not any(b-a>=61 and old[a:b].any() for a,b in runs(~new))


def safeguard(m2, proposed):
    refs = {cap:views(m2,cap) for cap in (False,True)}
    reasons = []
    for w in (1.,.5,.25,.125,.0625,0.):
        v = proposed if w==1 else m2 if not w else m2+w*(proposed-m2)
        bad = []
        for cap,ref in refs.items():
            k = int(ref[0].sum())
            for budget in (None,k):
                nxt = views(v,cap,budget)
                name = ("CAP240" if cap else "Bi")+("_fixed" if budget is None else "_points")
                if nxt[0].sum()>k:
                    bad.append(name+"_count")
                for field,a,b in zip(("contact","smooth","raw"),ref,nxt):
                    if not covers(a,b):
                        bad.append(name+"_"+field)
        reasons.append(dict(w=w,failed=bad))
        if not bad:
            return v.copy(),reasons
    raise ValueError("M2 self-check failed")


def predict(x,curves):
    n = len(x["d"])
    need(n>0 and all(v.shape==(n,) and np.issubdtype(v.dtype,np.floating) and np.isfinite(v).all()
                     for v in [x[k] for k in ("d","fine","local","c","c2","deep")]+
                     [curves[k] for k in ("M2","J14","R_TAPER")]),"visual arrays")
    need(all(curves[k].dtype==np.float64 for k in ("M2","J14","R_TAPER")), "curve dtype")
    need(np.array_equal(x["d"],curves["M2"]),"M2 alignment")
    out,meta = context(x,curves)
    out["A17"],meta["guard"]=safeguard(curves["M2"],out["R17"])
    need(tuple(out)==NEW,"rank roster")
    return out,meta
