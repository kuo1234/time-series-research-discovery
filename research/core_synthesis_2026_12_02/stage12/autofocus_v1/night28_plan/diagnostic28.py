"""P28/E28 isolated evaluator. Never import from a blind runner."""
import numpy as np
from vision28 import runs, vector


def truth(y):
    z = np.asarray(y)
    if z.ndim!=1 or not len(z) or not np.isin(z,[0,1]).all():
        raise ValueError('invalid labels')
    return z.astype(bool)


def target(y):
    v = truth(y)
    return [(int(a),int(b)) for a,b in runs(v)]


def quota(x,k):
    z = vector(x)
    if int(k)!=k or not 0<=k<=len(z):
        raise ValueError('quota')
    idx = np.argsort(-z,kind='stable')[:int(k)]
    m = np.zeros(len(z),bool)
    m[idx] = True
    return m


def p01(x,y):
    """Counts alone change the operating mask, never the original ranking."""
    v = truth(y)
    z = vector(x,len(v))
    return quota(z,len(z)//100),quota(z,v.sum())


def recenter(n,t,length):
    if not (1<=length<=n and 0<=t<n):
        raise ValueError('event')
    l = min(n-length,max(0,t-(length-1)//2))
    return l,l+length


def diagnostic_map(u,objects,y,mode,seed=2803):
    """No test labels in mode 0. Keep the same center, confidence and flat readout.
    2: count only, 3: unordered truth sizes, 4: exact-center gate, 5: edges.
    4L additionally centers the correct size at each true-positive anchor.
    """
    v = truth(y)
    a = vector(u,len(v))
    if mode not in ('0','2','3','3shuffle','4','4L','5'):
        raise ValueError('mode')
    events = target(v)
    centers = np.full(len(v),-1,int)
    for j,(l,r) in enumerate(events):
        centers[l:r] = j
    obj = sorted(objects,key=lambda o:(-o.confidence,o.anchor))
    lengths = sorted([r-l for l,r in events],reverse=True)
    if mode=='3shuffle':
        lengths = np.random.default_rng(seed).permutation(lengths)
    if mode in ('2','3','3shuffle'):
        obj = obj[:len(events)]
    out = .5*a.copy()
    for j,o in enumerate(obj):
        l,r = o.left,o.right
        t = o.anchor
        if not 0<=l<=t<r<=len(v):
            raise ValueError('bounds')
        if mode in ('3','3shuffle'):
            l,r = recenter(len(a),t,int(lengths[j]))
        if mode in ('4','4L','5'):
            if centers[t]<0:
                continue
            x,b = events[centers[t]]
            if mode=='5':
                l,r = x,b
            elif mode=='4L':
                l,r = recenter(len(a),t,b-x)
        out[l:r] = np.maximum(out[l:r],o.confidence)
    return out


def receipt(y,before,after):
    v = truth(y)
    m,n = np.asarray(before),np.asarray(after)
    if any(z.shape!=v.shape or z.dtype.kind!='b' for z in (m,n)):
        raise ValueError('aligned masks')
    left,right = runs(v).T
    def coverage(k):
        c = np.r_[0,np.cumsum(k)]
        return c[right]-c[left]
    old,new = coverage(m),coverage(n)
    length = right-left
    h0,h1 = old>0,new>0
    pair = (length[1:]<=60)&(length[:-1]<=60)&(left[1:]-right[:-1]<240)
    dense = lambda h: pair&h[1:]&h[:-1]
    result = dict(k=int(n.sum()),entered=int((n&~m).sum()),removed=int((m&~n).sum()),
                  normal=int((n&~v).sum()),normal_runs=len(runs(n&~v)),
                  decline=int(((new<old)&(length>=61)).sum()),
                  distinct=int(h1.sum()),duplicate=int(np.maximum(new-1,0).sum()),
                  dense_lost=int((dense(h0)&~dense(h1)).sum()))
    for label,group in [('single',length==1),('short',(length>1)&(length<=60)),('long',length>=61)]:
        result[label] = dict(total=int(group.sum()),old=int((group&h0).sum()),
                             gain=int((group&~h0&h1).sum()),lost=int((group&h0&~h1).sum()))
    return result


def errors(y,objects):
    """Point-anchored errors. Report unmatched truth and false anchors separately."""
    pos = {}
    for o in sorted(objects,key=lambda z:(-z.confidence,z.anchor)):
        pos.setdefault(o.anchor,o)
    keys = np.array(sorted(pos),int)
    for a,b in target(y):
        lo,hi = np.searchsorted(keys,[a,b])
        matched = [pos[t] for t in keys[lo:hi]]
        o = min(matched,key=lambda z:(-z.confidence,z.anchor),default=None)
        if o is None:
            yield b-a,0,None,None,None
        else:
            overlap = min(o.right,b)-max(o.left,a)
            union = max(o.right,b)-min(o.left,a)
            yield b-a,len(matched),o.length,float(np.log2(o.length/(b-a))),overlap/union


def ledger_upper(scores,valid):
    """Exact only for the supplied, complete file-by-arm table and per-file constraints."""
    s,z = np.asarray(scores),np.asarray(valid)
    if (s.ndim!=2 or not s.size or s.shape!=z.shape or z.dtype.kind!='b'
            or not np.isfinite(s).all() or np.any((s<0)|(s>1))):
        raise ValueError('sealed file-by-arm table')
    ok = z.any(1)
    best = np.where(z,s,-np.inf).max(1)
    return int((~ok).sum()),float(best.mean()) if ok.all() else None


def paired(sums,sizes):
    """Pass absolute sums and paired differences separately. p is for differences only."""
    a = vector(sums)
    n = vector(sizes,len(a))
    m = len(n)
    if m<2 or (n<=0).any() or (n!=np.floor(n)).any():
        raise ValueError('sources')
    w = np.random.Generator(np.random.PCG64(16)).multinomial(m,[1/m]*m,10000)
    mean = a.sum()/n.sum()
    b = (w@a)/(w@n)
    equal = (w@(a/n))/m
    exceed = int((np.abs(b-mean)>=abs(mean)).sum())
    return dict(mean=float(mean),ci=np.quantile(b,[.025,.975]).tolist(),
                equal=float((a/n).mean()),equal_ci=np.quantile(equal,[.025,.975]).tolist(),
                exceed=exceed,p=(exceed+1)/10001)
