"""Blind interval exchange reference. Only frozen curves, candidate permission and geometry."""
import numpy as np
from review25 import need, runs, vector


def positions(x):
    x = vector(x)
    z = np.sort(x)
    return (np.searchsorted(z,x)+np.searchsorted(z,x,side='right'))/(2*len(z))


def rescue(j14, cap60, wide, j_mask, m_mask, locked, donor):
    """Single M2 interval relocation. Return original when tests fail. For evaluation only.
    donor is the *reviewed J14* box (l,r,p), not a truth interval.
    locked includes all old paid outputs and their required support.
    """
    x,h = vector(j14),vector(cap60)
    n = len(x)
    j,m,k = map(np.asarray,(j_mask,m_mask,locked))
    need(all(a.shape == (n,) and a.dtype == np.bool_ for a in [j,m,k]), 'mask')
    w = np.asarray(wide,dtype=float)
    need(w.shape == (2,n) and len(h) == n and not np.isinf(w).any(), 'axes')
    valid = w[np.isfinite(w)]
    need(((valid>=0)&(valid<=1)).all(), 'percentile')
    if donor is None:
        return m.copy(), None
    u,v,p = donor
    need(0<=u<=p<v<=n and j[u:v].all() and (not u or not j[u-1])
         and (v==n or not j[v]) and x[p]==max(x[u:v]), 'donor')
    overlaps = [(int(l),int(r)) for l,r in runs(m) if u<r and v>l]
    if len(overlaps)!=1:
        return m.copy(), None
    l,r = overlaps[0]
    size = r-l
    if size<61 or l<u or r>v or k[l:r].any():
        return m.copy(), None
    start = np.arange(n-size+1)
    def total(a, left, right):
        c = np.r_[0,np.cumsum(a)]
        return c[right]-c[left]
    blocked = j|m|k
    ok = total(blocked,np.maximum(0,start-1),np.minimum(n,start+size+1))==0
    raw, fine = positions(x),positions(h)
    z = np.min(w,axis=0)
    y = np.where(np.isfinite(z),z,0.)
    ok &= total(~np.isfinite(z),start,start+size)==0
    # At least one raw peak in the interval, and persistent support in all thirds.
    ok &= total(raw>=.95,start,start+size)>0
    vals = []
    for i in range(3):
        a,b = start+i*size//3,start+(i+1)*size//3
        vals.append(total((fine>=.75)&(y>.5),a,b)/(b-a))
    value = np.min(vals,axis=0)
    ok &= value >= .25
    if not ok.any():
        return m.copy(), None
    dst = int(np.argmax(np.where(ok,value,-1.)))
    q = m.copy()
    q[l:r] = False
    q[dst:dst+size] = True
    need(q.sum()==m.sum() and len(runs(q))==len(runs(m))
         and np.array_equal(m[k],q[k]), 'budget')
    return q, (l,r,dst,dst+size)
