"""NIGHT28 blind CPU reference. No labels, images, filenames or decision budgets."""
from dataclasses import dataclass, asdict
import numpy as np

WIDTHS = (60, 240, 960)
LO, HI = .70, .90
PRIMARY = ('R28_MAP', 'R28_LIFT', 'R28_LOCAL')


def vector(v, n=None):
    x = np.asarray(v)
    if x.ndim != 1 or not x.size or x.dtype.kind not in 'iuf' or not np.isfinite(x).all():
        raise ValueError('finite score vector required')
    if n is not None and len(x) != n:
        raise ValueError('original axis mismatch')
    return x.astype(float, copy=False)


def runs(mask):
    a = np.asarray(mask)
    if a.dtype.kind != 'b' or a.ndim != 1:
        raise ValueError('boolean mask')
    return np.flatnonzero(np.diff(np.r_[False, a, False])).reshape(-1, 2)


def pct(x):
    v = vector(x)
    _, inv, counts = np.unique(v, return_inverse=True, return_counts=True)
    return ((counts.cumsum() - .5*counts)/len(v))[inv.ravel()]


def point_view(rx, rms, morph):
    n = len(vector(rx))
    return np.median([pct(vector(x,n)) for x in (rx,rms,morph)],axis=0)


def estimate(pitch, spans):
    """Paired observed widths. A resolution check, not an identified physical PSF."""
    h = vector(pitch)
    z = np.asarray(spans, dtype=float)
    if (z.shape != (len(h),2) or len(h)<2 or np.any(h<=0) or np.any(np.diff(h)<=0)
            or not np.isfinite(z).all() or (z<1).any()):
        raise ValueError('at least two ordered pitches, positive paired spans')
    y = z.mean(1)
    i,j = np.triu_indices(len(h),1)
    beta = float(np.median((y[j]-y[i])/(h[j]-h[i])))
    intercept = float(np.median(y-beta*h))
    resid = float(np.max(np.abs(y-intercept-beta*h)/h))
    phase = float(np.max(np.abs(z[:,0]-z[:,1])/h))
    ok = bool(len(h)>=3 and 0<=beta<=2 and intercept>=1-h[0] and resid<=1 and phase<=2)
    return dict(beta=beta, intercept=intercept, raw_length=max(1,int(np.floor(intercept+.5))),
                residual=resid, phase=phase, reliable=ok)


@dataclass(frozen=True)
class Object28:
    anchor: int
    left: int
    right: int
    confidence: float
    kind: str
    widths: tuple
    length: int
    votes: int


class Phase:
    def __init__(self, q):
        self.where = np.full(len(q),-1,dtype=np.int64)
        self.bounds = runs(q>=LO)
        self.clean = []
        for i,(a,b) in enumerate(self.bounds):
            self.where[a:b] = i
            self.clean.append(bool(a>0 and b<len(q) and np.isfinite(q[a-1]) and np.isfinite(q[b])))

    def interval(self, t):
        k = int(self.where[t])
        if k<0:
            return None
        a,b = self.bounds[k]
        return int(a), int(b), self.clean[k]


def check_q(raw,n):
    z = np.asarray(raw)
    if (z.shape != (2,n) or z.dtype.kind not in 'iuf' or np.isinf(z).any()
            or np.any((z<0)|(z>1))):
        raise ValueError('aligned phase percentiles; only geometric gaps may be NaN')
    return z.astype(float,copy=False)


def scan(q, fine):
    """One seed per connected high core per width. Same anchor gets one record."""
    u = vector(fine)
    if set(q)!=set(WIDTHS) or np.any((u<0)|(u>1)):
        raise ValueError('views or point evidence')
    pairs = {w:check_q(q[w],len(u)) for w in WIDTHS}
    phases = {w:[Phase(v) for v in pairs[w]] for w in WIDTHS}
    strength = {w:pairs[w].min(0) for w in WIDTHS}
    seeds = {}
    for w,v in strength.items():
        for a,b in runs(v>=HI):
            t = int(a+np.argmax(u[a:b]))
            seeds.setdefault(t,[]).append(w)
    rows = []
    for t,origin in sorted(seeds.items()):
        supports = {}
        for w in WIDTHS:
            if strength[w][t]>=LO:
                supports[w] = tuple(phase.interval(t) for phase in phases[w])
        clean = [w for w,pair in supports.items() if all(v[2] for v in pair)]
        fit = None
        if len(clean)>=2:
            fit = estimate([w//15 for w in clean],[[b-a for a,b,_ in supports[w]] for w in clean])
        lo = max(p[0] for p in supports[min(supports)])
        hi = min(p[1] for p in supports[min(supports)])
        c = float(np.median([strength[w][t] for w in supports]))
        rows.append(dict(anchor=t, origin=origin, spans=supports, fit=fit,
                         bounds=(lo,hi), confidence=c, fine=float(u[t])))
    return rows,strength


def centered(a,b,t,k):
    """Center on the finest support midpoint and retain t. Never grow across its edge."""
    if not (0<=a<=t<b and k>=1):
        raise ValueError('span')
    width = min(k,b-a)
    left = min(t,max(t-width+1,(a+b-width)//2))
    return left,left+width


def objects(rows, mode='fit'):
    """Consolidate repeated proposals, do not transitively merge adjacent supports."""
    if mode not in ('fit','observed','point'):
        raise ValueError('size control')
    groups = {}
    for r in rows:
        if len(r['spans'])>=2:
            key = (min(r['spans']),*r['bounds'])
            groups.setdefault(key,[]).append(r)
    winners = []
    for group in groups.values():
        r = min(group,key=lambda z:(-z['confidence'],-z['fine'],z['anchor']))
        t = r['anchor']
        a,b = r['bounds']
        fit = r['fit']
        ok = fit is not None and fit['reliable']
        k = fit['raw_length'] if ok else 1
        if mode=='observed':
            k = b-a
        if mode=='point':
            k = 1
        left,right = centered(a,b,t,k)
        size = right-left
        kind = ('uncertain' if not ok else 'unresolved' if size<=min(r['spans'])//15
                else 'short' if size<=60 else 'long')
        # Under-resolution is evidence for a proposal, not permission to fill a patch.
        if mode=='fit' and kind=='unresolved':
            left,right = t,t+1
        winners.append(Object28(t,left,right,r['confidence'],kind,tuple(r['spans']),size,len(group)))
    return sorted(winners,key=lambda o:o.anchor)


def fields(objs, strength, n, flat=False):
    """Membership and confidence compose by max, never by counting overlapping votes."""
    f = np.zeros(n)
    short,long = f.copy(),f.copy()
    owner = np.full(n,-1,dtype=int)
    for j,o in enumerate(objs):
        if not (0<=o.left<=o.anchor<o.right<=n and 0<=o.confidence<=1):
            raise ValueError('object')
        s = slice(o.left,o.right)
        vals = np.array([strength[w][s] for w in o.widths])
        # All valid votes count, including contrary evidence. Gaps alone do not vote.
        valid = np.isfinite(vals)
        value = np.divide(np.where(valid,vals,0.).sum(0),valid.sum(0),
                          out=np.zeros(vals.shape[1]),where=valid.sum(0)>=2)
        if flat:
            value[valid.sum(0)>=2] = 1.
        value[o.anchor-o.left] = 1.
        g = o.confidence*value
        owner[s][g>f[s]] = j
        f[s] = np.maximum(f[s],g)
        dest = long if o.kind=='long' else short if o.kind in ('short','unresolved') else None
        if dest is not None:
            dest[s] = np.maximum(dest[s],g)
    return f,short,long,owner


def promote(x,bid,lock=True):
    """Only move forward in priority if supported. Protect the original maximum tie set."""
    x = vector(x)
    v = vector(bid,len(x))
    if np.any((v<0)|(v>1)):
        raise ValueError('percentile')
    r = (1-pct(x))*len(x)+.5
    q = (1-v)*len(x)+.5
    key = np.maximum(r/2,np.sqrt(r*np.minimum(q,r)))
    free = x<x.max() if lock else np.ones(len(x),bool)
    idx = np.flatnonzero(free)
    dest = idx[np.lexsort((idx,-x[idx],key[idx]))]
    y = x.copy()
    y[dest] = np.sort(x[idx])[::-1]
    if lock and not np.array_equal(y==y.max(),x==x.max()):
        raise RuntimeError('summit')
    return y


def rebuild(x, u, s, wide, fields28):
    x = vector(x)
    n = len(x)
    f,small,big,_ = fields28
    u,s,wide = (vector(v,n) for v in (u,s,wide))
    sr,wr = pct(s),pct(wide)
    local = np.where((small>0)&(big==0),sr,np.where((big>0)&(small==0),wr,0.))
    return {'R28_MAP':np.maximum(.5*u,f),'R28_LIFT':promote(x,f),
            'R28_LOCAL':promote(x,local)}


def visual_map(q,rx,rms,morph):
    """Pure reconstruction. No old W_RX or auxiliary S/WIDE_RX inputs."""
    u = point_view(rx,rms,morph)
    rows,v = scan(q,u)
    objs = objects(rows)
    maps = fields(objs,v,len(u))
    return np.maximum(.5*u,maps[0]), (u,rows,v,objs,maps)


def size_controls(u, objs, v, f, x, ranking):
    """Truncate evidence BEFORE score reconstruction, or match old histogram."""
    n = len(u)
    ids = np.flatnonzero(f>0)
    keep = ids[np.argsort(-f[ids],kind='stable')[:n//100]]
    limited = np.zeros(n)
    limited[keep] = f[keep]
    top = sorted(objs,key=lambda o:(-o.confidence,o.anchor))[:4]
    hist = np.empty(n)
    hist[np.argsort(-ranking,kind='stable')] = np.sort(x)[::-1]
    return {'MAP_K':np.maximum(.5*u,limited),
            'MAP_FOUR':np.maximum(.5*u,fields(top,v,n)[0]),'HIST':hist}


def infer(q,x,s,wide,rx,rms,morph):
    """Protocol outputs and a private replay receipt; x=W_RX, wide=WIDE_RX."""
    n = len(vector(x))
    ranking,(u,rows,v,objs,maps) = visual_map(q,rx,rms,morph)
    vector(u,n)
    out = rebuild(x,u,s,wide,maps)
    if not np.array_equal(ranking,out['R28_MAP']):
        raise RuntimeError('MAP dependency')
    out.update(size_controls(u,objs,v,maps[0],x,ranking))
    out['U_ONLY'],out['OBJECT_ONLY'] = u,maps[0]
    for name,group,flat in [('POINT',objects(rows,'point'),False),
                            ('OBS',objects(rows,'observed'),False),('FLAT',objs,True)]:
        field = fields(group,v,n,flat)[0]
        out[name] = np.maximum(.5*u,field)
        if name!='FLAT':
            out['LIFT_'+name] = promote(x,field)
    split = split_control(rows,u)
    out['SPLIT'] = np.maximum(.5*u,fields(split,v,n)[0])
    out['SHIFT'] = np.maximum(.5*u,np.roll(maps[0],n//2))
    out['LIFT_SHIFT'] = promote(x,np.roll(maps[0],n//2))
    shifted = tuple(np.roll(z,n//2) for z in maps)
    out['LOCAL_SHIFT'] = rebuild(x,u,s,wide,shifted)['R28_LOCAL']
    return out, dict(seeds=rows,objects=[asdict(o) for o in objs],
                    split=[asdict(o) for o in split])


def split_control(rows, fine):
    """Exploratory dense-pair control: at most one extra anchor per finest component."""
    u = vector(fine)
    lookup = {r['anchor']:r for r in rows}
    groups = {}
    for r in rows:
        if len(r['spans'])>=2:
            groups.setdefault((min(r['spans']),*r['bounds']),[]).append(r)
    out = []
    for o in objects(rows):
        r = lookup[o.anchor]
        key = (min(o.widths),*r['bounds'])
        eligible = []
        for other in groups[key]:
            l,h = sorted([o.anchor,other['anchor']])
            if h-l>=2 and min(u[l],u[h])>=.90 and np.min(u[l+1:h])<.50:
                eligible.append(other)
        if not eligible:
            out.append(o)
            continue
        second = min(eligible,key=lambda z:(-z['confidence'],-z['fine'],z['anchor']))
        other = objects([second])[0]
        first,last = sorted((o,other),key=lambda e:e.anchor)
        valley = first.anchor+1+int(np.argmin(u[first.anchor+1:last.anchor]))
        for cand,l,h in [(first,first.left,min(first.right,valley)),
                         (last,max(last.left,valley+1),last.right)]:
            out.append(Object28(cand.anchor,l,h,cand.confidence,cand.kind,cand.widths,
                                cand.length,cand.votes))
    return sorted(out,key=lambda e:e.anchor)


def balanced_four(proposals,order=(960,480,120)):
    """Q28 historical V27 audit only. Input (left,length,within-length percentile)."""
    if sorted(order)!=[120,480,960]:
        raise ValueError('lengths')
    items = []
    for a,w,s in proposals:
        if not (int(a)==a and a>=0 and w in order and 0<=s<=1):
            raise ValueError('proposal')
        if s>=.95:
            items.append((int(a),int(w),float(s)))
    items.sort(key=lambda x:(-x[2],x[1],x[0]))
    chosen = []
    for width in (*order,None,None,None,None):
        if len(chosen)==4:
            break
        for a,w,s in items:
            if width is not None and width!=w:
                continue
            if all(a+w<=b or b+k<=a for b,k,_ in chosen):
                chosen.append((a,w,s))
                break
    return chosen
