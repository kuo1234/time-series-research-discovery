"""P27/E27 enclave only. Never import in proposal jobs. Inputs are private."""
from math import comb
import numpy as np
from core27 import score, mask, runs, ids

BANDS = ("1","2-15","16-60","61-240","241-960","961+")


def binary(y):
    v = np.asarray(y)
    if v.ndim!=1 or not len(v) or not np.isin(v,[0,1]).all():
        raise ValueError("truth axis")
    return v.astype(bool)


def causes(values):
    """16 rows in bitmask order, columns VUS-PR/AP/Standard-F1. One file, one bin."""
    v = np.asarray(values,float)
    if v.shape!=(16,3) or not np.isfinite(v).all():
        raise ValueError("incomplete game")
    phi = np.zeros((4,3))
    for j in range(4):
        for s in range(16):
            if not (s>>j)&1:
                phi[j] += (v[s|(1<<j)]-v[s])/(4*comb(3,s.bit_count()))
    if not np.allclose(phi.sum(0),v[-1]-v[0],atol=1e-10,rtol=0):
        raise RuntimeError("attribution")
    return phi, v[[1,2,4,8]]-v[0], v[-1]-v[[14,13,11,7]]


def ledger(y,before,after):
    """Charge every position and track exact gross losses; use for all six lists."""
    z = binary(y)
    a,b = mask(before,len(z)),mask(after,len(z))
    if a.sum()!=b.sum():
        raise ValueError("unequal per-file payment")
    events = runs(z)
    length = events[:,1]-events[:,0]
    def counts(m):
        c = np.r_[0,np.cumsum(m)]
        return c[events[:,1]] - c[events[:,0]]
    old,new = counts(a),counts(b)
    hit0,hit = old>0,new>0
    dense = (length[:-1]<=60)&(length[1:]<=60)&(events[1:,0]-events[:-1,1]<240)
    d0 = dense & hit0[:-1] & hit0[1:]
    d1 = dense & hit[:-1] & hit[1:]
    res = dict(k=int(a.sum()),paid=int(b.sum()),distinct=int(hit.sum()),
               normal=int((b&~z).sum()),normal_runs=len(runs(b&~z)),
               duplicate=int(np.maximum(new-1,0).sum()),
               dense_gain=int((d1&~d0).sum()),dense_lost=int((d0&~d1).sum()),
               decline=int(((new<old)&(length>=61)).sum()))
    band = np.searchsorted([1,15,60,240,960],length)
    for j,s in enumerate(BANDS):
        m = band==j
        res[s] = dict(total=int(m.sum()),old=int(hit0[m].sum()),hit=int(hit[m].sum()),
                      gain=int((hit&~hit0&m).sum()),lost=int((hit0&~hit&m).sum()),
                      kept=int((hit&hit0&m).sum()))
    if res["normal"]+res["distinct"]+res["duplicate"]!=res["k"]:
        raise RuntimeError("ledger")
    return res


def best_bands(y,x):
    z = binary(y)
    v = score(x,len(z))
    t = np.arange(len(z))
    pos = np.empty_like(t)
    pos[np.lexsort((t,-v))] = t+1
    for a,b in runs(z):
        best = int(pos[a:b].min())
        # Integer comparison makes floor cutoffs exact even on ties.
        bucket = np.searchsorted(np.array([1,2,5,10])*len(z),100*best)
        yield (BANDS[np.searchsorted([1,15,60,240,960],b-a)],int(bucket),best)


def trace_singles(y, stages):
    """Only after S2. Historical G26 offers must all be outside the frozen four-list pool."""
    z = binary(y)
    unique = z & ~np.r_[False,z[:-1]] & ~np.r_[z[1:],False]
    ids([i for i,_ in stages],len(z))
    out = dict(locked=0,no_donor=0,exhausted=0,trimmed=0,paid=0)
    for i,s in stages:
        if s not in out:
            raise ValueError("inconsistent historical pool")
        if unique[i]:
            out[s] += 1
    return out


def paired(sums,sizes):
    """Per-source sums AFTER subtracting matched files. No pseudo-replication by event."""
    a = score(sums)
    n = score(sizes,len(a))
    m = len(a)
    if m<2 or (n<=0).any() or (n!=np.floor(n)).any():
        raise ValueError("need at least two groups with positive integral counts")
    w = np.random.default_rng(16).multinomial(m,[1/m]*m,10000)
    mu = a.sum()/n.sum()
    boot = (w@a)/(w@n)
    e = w@(a/n)/m
    i,j = np.triu_indices(m,1)
    return dict(delta=mu,lo_hi=np.quantile(boot,[.025,.975]),equal=(a/n).mean(),
                equal_lo_hi=np.quantile(e,[.025,.975]),
                drop1=((a.sum()-a)/(n.sum()-n)).min(),
                drop2=((a.sum()-a[i]-a[j])/(n.sum()-n[i]-n[j])).min() if m>2 else None,
                p=(1+np.count_nonzero(np.abs(boot-mu)>=abs(mu)))/10001)


def holm(p):
    if set(p)!={"A27","B27","R27"} or any(not 0<=v<=1 for v in p.values()):
        raise ValueError("predeclared family only; explicitly assign missing arms p=1")
    result,bound = {},0.
    for mult,k in zip((3,2,1),sorted(p,key=p.get)):
        bound = min(1.,max(bound,mult*p[k]))
        result[k] = bound
    return result


def action_subsets(base,fixed,parents,entries):
    """Isolation only. Exhaustive subsets of the frozen A27 entries, fixed priority.
    Yields the subset code, resulting scores and actual transactions. This alone
    does not filter for safety or establish a bound across different proposal rules.
    """
    from swap27 import score_swaps
    x = score(base)
    z = ids(entries,len(x))
    if len(z)>4:
        raise ValueError("NIGHT27 four-entry limit")
    for bits in range(1<<len(z)):
        selected = [i for j,i in enumerate(z) if bits & (1<<j)]
        curve, paid = score_swaps(x,fixed,parents,selected)
        yield bits,curve,paid
