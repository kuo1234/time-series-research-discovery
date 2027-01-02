"""A27/B27 common retrieval. One series at a time. Aligned regular CLIP columns only."""
from dataclasses import dataclass
import numpy as np
from core27 import score, mid, four, locked, reorder, top
from swap27 import score_swaps

WIDTHS = {120:(60,240),480:(240,960),960:(240,960)}


@dataclass(frozen=True)
class Segment:
    start: int
    width: int
    strength: float
    excess: tuple  # four calibrated quarter scores, 0 means no support


class Grid:
    """One grid phase. Rows are white-relative L4 magnitudes [frame,column,row].
    Assumes canonical complete nonoverlapping regular frames. No synthetic tail.
    """
    def __init__(self,n,width,starts,rows):
        z = np.asarray(rows,dtype=float)
        s = np.asarray(starts)
        if (width not in (60,240,960) or s.ndim!=1 or (s.size and s.dtype.kind not in "iu")
                or z.shape!=(len(s),15,15) or not np.isfinite(z).all() or (z<0).any()
                or (s.size and (s[0]<0 or s[-1]+width>n or np.any(np.diff(s.astype(int))!=width)))):
            raise ValueError("check original frame geometry, coverage and white-relative cache")
        self.n,self.width,self.m = n,width,len(s)
        self.start = int(s[0]) if len(s) else 0
        self.end = self.start+self.m*width
        if self.m>=8:
            self.y = (z-np.median(z,axis=0)).reshape(-1,15)
            self.cum = np.vstack((np.zeros(15),np.cumsum(self.y,axis=0)))

    def describe(self,starts,length):
        """Return descriptors plus full physical image footprints, not crop centers."""
        n = len(starts)
        if self.m<8:
            return np.zeros(n,bool),np.zeros((n,4,15)),np.zeros(n,int),np.zeros(n,int)
        ok = (starts>=self.start)&(starts+length<=self.end)
        # A position in the last column maps to the last real column.
        edge = starts[:,None]+np.arange(5)*(length//4)
        q,r = np.divmod(np.clip(edge-self.start,0,self.end-self.start),self.width//15)
        integ = self.cum[q]*(self.width//15) + r[...,None]*self.y[np.minimum(q,len(self.y)-1)]
        feat = np.diff(integ,axis=1)/(length//4)
        size = np.linalg.norm(feat,axis=(1,2))
        ok &= size>0
        feat[ok] /= size[ok,None,None]
        a = self.start+((starts-self.start)//self.width)*self.width
        b = self.start+((starts+length-1-self.start)//self.width+1)*self.width
        return ok,feat,a,b


def neighbors(lo,hi):
    """Streaming legal offsets per query. lo and hi must be nondecreasing."""
    if (np.any(lo>=hi) or (np.diff(lo)<0).any() or (np.diff(hi)<0).any()):
        raise ValueError("nonmonotone footprints")
    end = np.searchsorted(hi,lo,side="right")
    begin = np.searchsorted(lo,hi,side="left")
    result = np.full((len(lo),96),-1,int)
    for i,(u,v) in enumerate(zip(end,begin)):
        n = u+len(lo)-v
        if n>=8:
            m = min(n,96)
            pos = np.arange(m)*(n-1)//(m-1)
            result[i,:m] = np.where(pos<u,pos,pos-u+v)
    return result


def _triple(cost,ref,lo,hi,other=None):
    chosen = []
    for k in np.lexsort((ref,cost)):
        if all(all(hi[r[k]]<=lo[r[j]] or hi[r[j]]<=lo[r[k]] for j in chosen)
               for r in ([ref] if other is None else [ref,other])):
            chosen.append(int(k))
            if len(chosen)==3:
                return chosen
    return []


def scan(grids,length,modes=("joint","short","wide","separate","shuffle")):
    """Exact within the pre-fixed 96 sampled references. Memory O(Q*96), not O(Q^2).
    Returns lists of all scorable queries plus geometric counts. Use pick() afterwards.
    """
    widths = WIDTHS[length]
    if not modes or not set(modes)<=set(("joint","short","wide","separate","shuffle")):
        raise ValueError("mode")
    views = [grids[w,p] for w in widths for p in (0,1)]
    n = views[0].n
    if any(g.n!=n or g.width!=w for g,w in zip(views,np.repeat(widths,2))):
        raise ValueError("mixed axes or widths")
    starts = np.arange(0,n-length+1,length//4)
    desc = [g.describe(starts,length) for g in views]
    good = np.logical_and.reduce([v[0] for v in desc])
    lo = np.maximum(0,np.minimum.reduce([v[2] for v in desc])[good])
    hi = np.maximum.reduce([v[3] for v in desc])[good]
    times = starts[good]
    nbr = neighbors(lo,hi)
    qi,c = np.nonzero(nbr>=0)
    ri = nbr[qi,c]
    meta = dict(possible=len(starts), complete=len(times), paired=int((nbr[:,0]>=0).sum()),
                sampled=len(qi))
    result = {m:[] for m in modes}
    if not len(qi):
        return result,meta
    # Calibrate against all directed query/reference pairs at this length.
    # Quarter differences use the same normalized 60-vector as the global cosine.
    ranks,quarters = [],[]
    for u in range(2):
        distances = np.zeros((len(qi),4))
        for phase in range(2):
            v = desc[2*u+phase][1][good]
            for k in range(0,len(qi),4096):
                sl = slice(k,k+4096)
                dif = v[qi[sl]]-v[ri[sl]]
                distances[sl] += np.einsum("ijk,ijk->ij",dif,dif)*.25
        ranks.append(mid(distances.sum(1)))
        quarters.append([np.sort(col) for col in distances.T])
        # Keep per-pair raw values until three references are selected.
        if u==0:
            raw = [distances]
        else:
            raw.append(distances)
    offsets = np.r_[0,np.cumsum((nbr>=0).sum(1))]
    records = {m:[] for m in modes}
    for i,t in enumerate(times):
        l,r = offsets[i:i+2]
        if l==r:
            continue
        loc = np.arange(l,r)
        ref = ri[loc]
        one = [_triple(v[loc],ref,lo,hi) for v in ranks]
        for mode in modes:
            use = [0,1]
            picks = {}
            if mode in ("short","wide","separate"):
                if mode!="separate":
                    use = [int(mode=="wide")]
                if any(not one[j] for j in use):
                    continue
                for j in use:
                    picks[j] = loc[one[j]]
                val = max(ranks[j][picks[j][-1]] for j in use)
            else:
                alt = np.roll(loc,len(loc)//2) if mode=="shuffle" else loc
                costs = np.maximum(ranks[0][loc],ranks[1][alt])
                hit = _triple(costs,ref,lo,hi,ri[alt] if mode=="shuffle" else None)
                if not hit:
                    continue
                picks = {0:loc[hit],1:alt[hit]}
                val = costs[hit[-1]]
            ds = {j:raw[j][picks[j]].mean(axis=0) for j in use}
            records[mode].append((int(t),float(val),ds))
    for mode,rows in records.items():
        if not rows:
            continue
        strengths = mid([z[1] for z in rows])
        excess = np.zeros((len(rows),4))
        for j in rows[0][2]:
            avg = np.array([z[2][j] for z in rows])
            for u,dist in enumerate(quarters[j]):
                q75 = np.quantile(dist,.75)
                pct = (np.searchsorted(dist,avg[:,u],"left")+
                       np.searchsorted(dist,avg[:,u],"right"))/(2*len(dist))
                evidence = np.where(avg[:,u]>q75,np.maximum(0.,pct-.75),0.)
                excess[:,u] = np.maximum(excess[:,u],evidence)
        result[mode] = [Segment(z[0],length,float(s),tuple(h))
                        for z,s,h in zip(rows,strengths,excess)]
    return result,meta


def pick(queries):
    """Global cap before contact classification. No duplicate region at another scale."""
    result = []
    for q in sorted(queries,key=lambda s:(-s.strength,s.width,s.start)):
        if q.strength<.95:
            break
        if all(q.start+q.width<=s.start or s.start+s.width<=q.start for s in result):
            result.append(q)
            if len(result)==4:
                break
    return result


def match(queries, selected, base, mode):
    """Length- and contact-matched random or base-rank regions. No forced replacement."""
    if mode not in ("random","baseline"):
        raise ValueError("control")
    b = score(base)
    m = top(b)
    rng = np.random.default_rng(2701)
    out = []
    for s in selected:
        target = m[s.start:s.start+s.width].any()
        pool = [q for q in queries if q.width==s.width
                and m[q.start:q.start+q.width].any()==target
                and all(q.start+q.width<=r.start or r.start+r.width<=q.start for r in out)]
        if not pool:
            return [],False
        if mode=="random":
            chosen = pool[int(rng.integers(len(pool)))]
        else:
            chosen = max(pool,key=lambda r:(b[r.start:r.start+r.width].max(),-r.start))
        out.append(chosen)
    return out,True


def evidence(regions,n):
    if len(regions)>4:
        raise ValueError("at most four regions")
    e = np.zeros(n)
    for s in regions:
        z = score(s.excess,4)
        if (s.width not in WIDTHS or s.start<0 or s.start+s.width>n or np.any(z<0)):
            raise ValueError("bad segment")
        sl = slice(s.start,s.start+s.width)
        e[sl] = np.maximum(e[sl],np.repeat(z,s.width//4))
    return e


def discover(base,short_scores,fixed,parents,regions):
    """A27. Even if multiple points qualify, at most one proposal per outside region."""
    x = score(base)
    s = score(short_scores,len(x))
    e = evidence(regions,len(x))
    m = top(x)
    proposals = []
    for q in regions:
        t = np.arange(q.start,q.start+q.width)
        if m[t].any() or not e[t].max():
            continue
        p = int(t[np.lexsort((t,-s[t],-e[t]))[0]])
        proposals.append(p)
    return score_swaps(x,fixed,parents,proposals)


def interior(base,regions,mode="quarters",caps=None,external_only=False):
    """B27. Private receipt contains nominations before any mandatory rollback."""
    if mode not in ("quarters","whole","peak"):
        raise ValueError("control")
    x = score(base)
    lists = four(x)
    touched = [q for q in regions if lists[0,q.start:q.start+q.width].any()]
    e = evidence(touched,len(x))
    if mode=="whole":
        for q in touched:
            e[q.start:q.start+q.width] = max(q.excess)
    if mode=="peak":
        for q in touched:
            t = np.arange(q.start,q.start+q.width)
            p = t[np.lexsort((t,-x[t],-e[t]))[0]]
            keep = e[p]
            e[t] = 0
            e[p] = keep
    if caps is not None and (len(caps)!=2 or any(not isinstance(i,(int,np.integer))
                                                 or i<0 for i in caps)):
        raise ValueError("matched nomination caps")
    out = x.copy()
    log = []
    for j,m in enumerate((lists.all(0),~lists.any(0))):
        available = m & (x<x.max())
        k = int(m.sum())//100
        if j==0 and external_only:
            k = 0
        if caps is not None:
            k = min(k,caps[j])
        cand = np.flatnonzero(available & (e>0))
        lead = cand[np.lexsort((cand,-x[cand],-e[cand]))][:k]
        log.append(lead)
        if len(lead):
            available[lead] = False
            rest = np.flatnonzero(available)
            rest = rest[np.lexsort((rest,-x[rest]))]
            out = reorder(out,np.r_[lead,rest])
    fallback = not locked(x,out)
    return (x.copy() if fallback else out),log,fallback
