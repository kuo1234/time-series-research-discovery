"""Blind independent PULSE nominations and same-file matched controls."""
import numpy as np
from common34 import check, digest, masks, runs, check_views

DRAWS = 32
SHORT = ('DOT','MAG','ROLL','PULSE','RES')


def peaks(score, mask):
    return [a+int(np.argmax(score[a:b])) for a,b in runs(mask)]


def strata(n, anchors):
    """Midpoint bins for dyadic distance to an old peak and W240 seam."""
    if not len(anchors):
        return np.zeros(n, dtype=np.int64)
    anchor = np.sort(anchors)
    ix = np.arange(n)
    near = np.searchsorted(anchor,ix)
    dist = np.minimum(abs(ix-anchor[np.maximum(0,near-1)]),
                      abs(ix-anchor[np.minimum(len(anchor)-1,near)]))
    return 2*np.floor(np.log2(1+dist)).astype(np.int64) + ((ix+8)%120<16)


def nominate(base):
    res,j,p = masks(base)
    old = res|j
    spans = runs(p & ~old)
    n = len(old)
    strata_id = strata(n,peaks(base['res'],res)+peaks(base['j14'],j))
    pref = np.r_[0,np.cumsum(old)]
    used = np.zeros((DRAWS,n),bool)
    rng = np.random.Generator(np.random.PCG64(3401))
    # Longest first. An original run is retained in ALL draws or in none.
    pairs,controls = [],[]
    for size in sorted(set(spans[:,1]-spans[:,0]), reverse=True):
        start = np.flatnonzero(pref[size:] == pref[:-size])
        half = (size-1)//2
        group = 8*strata_id[start+half]+start%8
        order = np.argsort(group,kind='stable')
        group,start = group[order],start[order]
        for a,b in spans[spans[:,1]-spans[:,0]==size]:
            key = 8*strata_id[a+half]+a%8
            pool = start[np.searchsorted(group,key):np.searchsorted(group,key+1)]
            draw=[]
            for trial in range(DRAWS):
                # Random order without replacement, stop at the first legal run.
                # Sparse Fisher-Yates avoids shuffling the entire file per draw.
                swaps={}
                for remaining in range(len(pool),0,-1):
                    i = int(rng.integers(remaining))
                    z = int(pool[swaps.get(i,i)])
                    swaps[i] = swaps.get(remaining-1,remaining-1)
                    if z!=a and not used[trial,max(0,z-1):z+size+1].any():
                        draw.append(z)
                        break
                if len(draw) <= trial:
                    break
            if len(draw)!=DRAWS:
                continue
            pairs.append((a,b))
            controls.append(draw)
            for trial,z in enumerate(draw):
                used[trial,z:z+size] = True
    return dict(parent=np.array(digest(base)), raw=spans,
                matched=np.asarray(pairs,np.int64).reshape(-1,2),
                controls=np.asarray(controls,np.int64).reshape(-1,DRAWS))


def choose(ix, score):
    out=[]
    for j in np.argsort(-score, kind='stable'):
        i = int(ix[j])
        if all(abs(i-old)>=64 for old in out):
            out.append(i)
            if len(out)==4:
                break
    return np.asarray(out,np.int64)


def separate(base, data):
    """Short side channel only. No original score, alarm or lock is writable."""
    res,j,p = masks(base)
    n = check_views(data)
    check(n==len(p),'axis mismatch')
    starts = np.arange(n//8)*8
    ok = np.all((p & ~(res|j))[:8*len(starts)].reshape(-1,8),axis=1)
    for h in (0,120):
        u = starts-h
        col = u%240//16
        ok &= (u>=0)&(u//240 < (n-h)//240)&(col>0)&(col<14)
    starts = starts[ok]
    turns = []
    for h in (0,1):
        q = starts-120*h
        frame, col = q//240,q%240//16
        x = data[f'phase{h}']
        def get(k):
            return x[:,frame,col+k,:].astype(np.float64)
        turns.append(get(0)-.5*(get(-1)+get(1)))
    a,b = turns
    rolled = np.roll(b.reshape(3,len(starts),2,15),7,axis=3).reshape(b.shape)
    grid = starts[:,None]+np.arange(8)
    scores = {
        'DOT':(a*b).sum(axis=2).mean(axis=0),
        'MAG':(np.linalg.norm(a,axis=2)*np.linalg.norm(b,axis=2)).mean(axis=0),
        'ROLL':(a*rolled).sum(axis=2).mean(axis=0),
        'PULSE':base['pulse'][grid].mean(axis=1),
        'RES':base['res'][grid].max(axis=1)}
    seats = {arm:choose(starts,v) for arm,v in scores.items()}
    k=min(map(len,seats.values()))
    return dict(parent=np.array(digest(base)), views=np.array(digest(data)),
                n=np.int64(n),pool=starts,natural=np.array([len(seats[k]) for k in SHORT]),
                **{arm:seat[:k] for arm,seat in seats.items()})
