"""Blind 61-point shared reviews. Coordinates are half-open; no batch dependencies."""
import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.spatial import cKDTree

KEYS = ('d','w2','fine','local','ink')
WIDTH = 61


def strength(x):
    z = x-np.median(x)
    scale = 1.4826*np.median(np.abs(z))
    return np.clip(z/max(scale or z.max()/12,1e-12),0,12)


def outside(n,boxes,first):
    """Each accepted interval can block at most two disjoint 61-point tiles."""
    free = np.ones(n,bool)
    for l,r in boxes:
        free[l:r] = False
    if first is not None:
        free[first:first+WIDTH] = False
    bounds = np.flatnonzero(np.diff(free,prepend=False,append=False))
    cap = int((((bounds[1::2]-bounds[::2])//WIDTH+1)//2).sum())
    pref = np.r_[0,np.cumsum(free)]
    return np.flatnonzero(pref[WIDTH:]-pref[:-WIDTH] == WIDTH),cap


def context(a):
    """Predict a four-sample visual response from flank-matched distant regions.

    Fixed, within-file reference grid, no target bin in the query signature.
    The three neighboring bins around the target are excluded from the flanks.
    """
    cells = np.maximum.reduceat(a,np.arange(0,len(a),4))
    n = len(cells)
    if n < 48:
        return a.copy()
    pad = np.pad(cells,8,mode='edge')
    v = np.lib.stride_tricks.sliding_window_view(pad,17)
    features = np.stack([v[:,i:j].mean(1) for i,j in [(0,4),(4,7),(10,13),(13,17)]],axis=1)
    ref = np.unique(np.linspace(8,n-9,min(n-16,1024),dtype=int))
    tree = cKDTree(features[ref])
    expected = np.zeros(n)
    for i in range(8,n-8,8192):
        q = np.arange(i,min(i+8192,n-8))
        near = ref[tree.query(features[q],k=min(42,len(ref)),workers=1)[1]]
        ok = np.abs(near-q[:,None]) >= 17
        keep = ok & (ok.cumsum(1) <= 8)
        expected[q] = np.sum(cells[near]*keep,axis=1)/np.maximum(keep.sum(1),1)
        expected[q[keep.sum(1)<8]] = 0
    return np.maximum(0,a-expected.repeat(4)[:len(a)])


def shared_score(a):
    """One bounded vote per 9-point local maximum, at least five points apart."""
    peaks = (a == maximum_filter1d(a,9)) & (a >= 2.)
    for lag in range(1,5):
        peaks[lag:] &= a[lag:] > a[:-lag]
    # Integer sums avoid tie changes from cumulative floating-point cancellation.
    weight = np.where(peaks,np.rint(100*np.minimum(a-1,4)),0).astype(np.int64)
    def slide(x):
        p = np.r_[0,x.cumsum()]
        return p[WIDTH:]-p[:-WIDTH]
    return slide(weight),slide(peaks & (a >= 3))


def select(a,legal,limit,mass=None):
    if not limit:
        return []
    # A window may move away from the peak to include a neighbor. Tie-break
    # by the central response, then by earlier start; record one anchor.
    center = a[legal+30]
    order = np.argsort(-center,kind='stable')
    if mass is not None:
        order = order[np.argsort(-mass[legal[order]],kind='stable')]
    free = np.ones(len(a)-60,bool)
    out = []
    for l in legal[order]:
        if free[l]:
            i = int(l)
            out.append([i,i+int(a[i:i+WIDTH].argmax())])
            free[max(0,i-60):i+WIDTH] = False
            if len(out) == limit:
                break
    assert len(out) == limit
    return out


def predict(x,boxes):
    if set(x) != set(KEYS):
        raise ValueError('visual inputs only')
    d = x['d']
    n = len(d)
    if n < WIDTH or any(v.shape != (n,) or not np.isfinite(v).all() for v in x.values()):
        raise ValueError('need aligned finite maps with at least 61 points')
    if not len(boxes) or any(not 0 <= l < r <= n for l,r in boxes):
        raise ValueError('need valid frozen boxes')
    peaks = [int(l+d[l:r].argmax()) for l,r in boxes]
    i = int(d[peaks].argmax())
    def window(p):
        return [max(0,min(n-WIDTH,p-30)),p]
    first = dict(peak=window(peaks[i]),mid=window(int(sum(boxes[i])-1)//2),
                 width=window(peaks[int(np.argmax([r-l for l,r in boxes]))]))
    legal,cap = outside(n,boxes,first['peak'][0])
    scaled = min(cap,n//1220)
    limit = min(cap,max(10,scaled))
    f,l,ink = (strength(x[k]) for k in ('fine','local','ink'))
    ink = np.where(x['ink'] > 0,ink,0.)
    short = .5*(f+l)
    a = .65*short+.35*ink
    residual = context(a)
    mass,count = shared_score(a)
    arms = {k:select(v,legal,limit) for k,v in [('m2',d),('w2',x['w2']),('single',a)]}
    for k,v in [('group',a),('fine',short),('ink',ink),('context',residual),
                ('shift',np.roll(residual,n//2))]:
        arms[k] = select(v,legal,limit,mass if k=='group' else shared_score(v)[0])
    # Deterministic permutation of available windows, independent of map values.
    arms['random'] = select(np.random.default_rng(12).random(n),legal,limit)
    for start,_ in arms['random']:
        assert start+WIDTH <= n
    gate = 0
    for start,_ in arms['group']:
        if count[start] < 2:
            break
        gate += 1
    return dict(first=first,arms=arms,limit=limit,scaled=scaled,gate=gate)
