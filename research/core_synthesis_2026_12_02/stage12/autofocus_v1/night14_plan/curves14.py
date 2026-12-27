"""Per-file, zero-based blind predictions. No I/O, no fitting."""
import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.special import ndtri
from deps14 import rank as r, old

BASE = ("M2","W2","R7","PERM","LOCAL","CAP240","C_LONG","C_SHORT","C_JOINT")
LONG = ("P1_CORE","P1_ALL","P1_CAP","P1_RANDOM","P1_TAPER")
FUSED = ("J_STRONG","J_WEAK","J14","J_SHIFT")
RANK = BASE+LONG+FUSED


def smooth14(x, curves, f):
    """Same LOCAL bands, span and lock. A mask can be active at unchanged values."""
    w = curves["W2"]
    n = len(w)
    q = np.minimum.reduce([r.midrank(x[k]) for k in ("c","c2","deep")])
    support = r.eligible(q)
    lock = (f>=.975) & (f==maximum_filter1d(f,9,mode="nearest"))
    out = {k:curves["LOCAL"].copy() for k in LONG}
    core = np.zeros(n,bool)
    random_sites = np.zeros(n,bool)
    expected = w.copy()
    rng = np.random.default_rng(14)
    bands = []
    for a,b in r.runs(support):
        length = int(b-a)
        span = max(1,min(n//100,240,length//3))
        near = r.bi(w[a:b],span)
        free = np.flatnonzero(~lock[a:b])
        expected[a+free] = .5*(w[a+free]+near[free])
        # At least span samples on both sides, no lock within the closed neighborhood.
        dist = np.minimum(free,length-1-free)
        busy = maximum_filter1d(lock[a:b].astype(np.uint8),2*span+1,mode="constant")
        ids = free[(dist>=span)&(busy[free]==0)]
        random = rng.permutation(free)[:len(ids)]
        core[a+ids] = True
        random_sites[a+random] = True
        out["P1_CORE"][a+ids] = near[ids]
        out["P1_RANDOM"][a+random] = near[random]
        out["P1_CAP"][a+ids] = curves["CAP240"][a+ids]
        out["P1_ALL"][a+free] = near[free]
        # A softer alternative if a single locked point excludes a large neighborhood.
        guard = maximum_filter1d(lock[a:b].astype(np.uint8),9,mode="constant")
        weight = np.minimum(1.,dist/span)*(guard[free]==0)
        out["P1_TAPER"][a+free] += .5*weight*(near[free]-w[a+free])
        bands.append([int(a),int(b),span,len(free),len(ids)])
    if not np.array_equal(expected,curves["LOCAL"]) or core.sum()!=random_sites.sum():
        raise ValueError("LOCAL mismatch or placebo budget drift")
    for name,values in out.items():
        if not np.array_equal(values[~support|lock],w[~support|lock]):
            raise ValueError(name+" boundary/lock")
    return out,dict(bands=bands,core=int(core.sum()),locked=int(lock.sum()),
                    eligible=int(support.sum()),changed={k:int((v!=expected).sum()) for k,v in out.items()})


def priority(values, legal):
    idx = np.flatnonzero(legal)
    return idx[np.argsort(-values[idx],kind="stable")]


def merge_orders(first,second):
    """Alternate proposals; already used positions never consume a new mark."""
    from itertools import zip_longest
    for pair in zip_longest(first,second):
        for p in pair:
            if p is not None:
                yield p


def greedy(order,gap,limit=None):
    if gap<1 or (limit is not None and limit<0):
        raise ValueError("invalid budget")
    out,blocked = [],set()
    for index in order:
        if limit is not None and len(out)>=limit:
            break
        p = int(index)
        if p not in blocked:
            out.append(p)
            blocked.update(range(p-gap+1,p+gap))
    return out


def weak(ink):
    """Independent view: no input from fine/local/W2 or the original short score."""
    a = np.pad(ink,8,mode="edge")
    flank = np.stack([a[8+i:8+i+len(ink)] for i in (-8,-6,-4,-3,3,4,6,8)])
    residual = np.maximum(ink-np.median(flank,axis=0),0.)
    score = (2*r.midrank(residual)+r.midrank(ink))/3
    valid = (ink>0)&(residual>0)&(score==maximum_filter1d(score,3,mode="nearest"))
    return score,valid


def by_window(v, starts, gap, reserve):
    """Reserve 5, 0 or 2 per window. Enforce the same time-axis distance everywhere."""
    if gap not in (2,3) or reserve not in (0,2,5):
        raise ValueError("window policy")
    starts = np.asarray(starts,dtype=int)
    if (np.any(starts<0) or np.any(starts+61>len(v)) or
            (np.diff(np.sort(starts))<61).any()):
        raise ValueError("window geometry")
    idx = (starts[:,None]+np.arange(61)).ravel()
    owner = np.repeat(np.arange(len(starts)),61)
    order = np.lexsort((idx,-v[idx]))
    taken = np.zeros(len(starts),int)
    out,blocked = [],set()
    for cap in (reserve,5*len(starts)):
        for j in order:
            p = int(idx[j])
            if len(out)==5*len(starts):
                break
            if p in blocked or taken[owner[j]]>=cap:
                continue
            taken[owner[j]] += 1
            out.append(p)
            blocked.update(range(p-gap+1,p+gap))
        if np.any(taken<reserve) and cap==reserve:
            raise ValueError("reserved quota infeasible")
    if len(out)!=5*len(starts):
        raise ValueError("window marks")
    return out


def window_grid(x, meta, s, u):
    rows = {}
    for kind in ("context","group","single","m2"):
        saved = meta["review"]["windows"][kind]
        starts = saved["starts"]
        arms = {f"{sig}_g{gap}_r{reserve}":by_window(v,starts,gap,reserve)
                for sig,v in (("ink",x["ink"]),("S",s),("U",u))
                for gap in (2,3) for reserve in (5,0,2)}
        if arms["S_g2_r0"]!=saved["marks"]["pool"]:
            raise ValueError("pool regression")
        arms["old_ink3"] = saved["marks"]["ink3"]
        rows[kind] = dict(starts=starts,arms=arms)
    return rows


def candidates(x, meta, s, active, f):
    """Full-file candidates and *separate* outside-only lists for supplemental review."""
    ink = x["ink"]
    u,valid = weak(ink)
    reverse,neg = weak(-ink)
    n = len(u)
    allowed = np.ones(n,bool)
    for a,b in x["boxes"]:
        allowed[a:b] = False
    first = meta["review"]["first"][0]
    allowed[first:first+61] = False
    strong = priority(s,active)
    broad = priority(u,valid)
    low = priority(u,valid&(f<.90))
    # Separate quota-free detection proposal from the 25-dot inspection budget.
    gated = valid & (u>=.995) & (old.s.strength(ink)>=3.)
    ranked = dict(strong=greedy(strong,2,25),weak=greedy(broad,2,25),
                  mix=greedy(merge_orders(strong,low),2,25))
    if ranked["strong"]!=meta["targets"]["short"]:
        raise ValueError("short path drift")
    mix = ranked["mix"]
    low_ids = set(int(j) for j in low)
    # Scores on the two routes have different scales. No refitting or max over labels.
    h = np.zeros(n)
    h[mix] = [u[p] if p in low_ids else s[p] for p in mix]
    hw = np.zeros(n)
    hw[ranked["weak"]] = u[ranked["weak"]]
    mask = np.zeros(n,bool)
    mask[ranked["strong"]] = True
    peak = (f==maximum_filter1d(f,3,mode="nearest"))
    outside = dict(S=greedy(priority(s,active&allowed),2,25),
                   U=greedy(priority(u,valid&allowed),2,25),
                   U_low=greedy(priority(u,valid&allowed&(f<.90)),2,25),
                   U_neg=greedy(priority(reverse,neg&allowed),2,25),
                   ink=greedy(priority(ink,allowed),2,25),
                   fine=greedy(priority(f,peak&allowed),2,25),
                   mix=greedy(merge_orders(priority(s,active&allowed),
                                          priority(u,valid&allowed&(f<.90))),2,25))
    # Rank by visual evidence, then backfill with the same score only for batch cost controls.
    ledger = greedy(merge_orders(priority(s,active&allowed),priority(u,valid&allowed&(f<.90))),2)
    supply = len(ledger)
    used = np.zeros(n,bool)
    used[ledger] = True
    legal = allowed & ~maximum_filter1d(used.astype(np.uint8),3,mode="constant").astype(bool)
    filler = greedy(priority(u,legal),2,8750)
    prefix = (ledger[:8750]+filler)[:8750]
    # A single-file dynamic policy. No batch normalization, cap or pseudo-label.
    dynamic = greedy(priority(u,gated & allowed),2)
    detail = dict(first=first,n=n,ranked=ranked,outside=outside,dynamic=dynamic,
                  dynamic_n=len(dynamic),supply=supply,batch_prefix=prefix,
                  low_mix=[p for p in mix if p in low_ids],eligible=int(valid.sum()),
                  strong_n=int(active.sum()),low_n=len(low),protected_zone_strong=int(mask[~allowed].sum()))
    return h,hw,detail,window_grid(x,meta,s,u),gated


def predict(x, previous=None):
    if set(x)!=old.INPUTS:
        raise ValueError("blind fields only")
    z,meta = old.predict(x) if previous is None else previous
    curves = {key:np.asarray(z[key],dtype=float) for key in BASE}
    if any(not np.array_equal(x[k],curves[a]) for k,a in (("d","M2"),("w2","W2"),("R7","R7"))):
        raise ValueError("old origin")
    s,active,f = old.singleton(x)
    longs,diag = smooth14(x,curves,f)
    curves.update(longs)
    h,hw,detail,windows,gated = candidates(x,meta,s,active,f)
    scale = .05*float(np.ptp(curves["W2"]))
    h *= scale
    hw *= scale
    core = curves["P1_CORE"]
    old_h = curves["C_JOINT"]-curves["C_LONG"]
    curves.update(J_STRONG=core+old_h, J_WEAK=core+hw, J14=core+h,
                  J_SHIFT=core+np.roll(h,len(h)//2))
    if tuple(curves)!=RANK or any(v.shape!=h.shape or not np.isfinite(v).all() for v in curves.values()):
        raise ValueError("rank schema")
    guard = {}
    # Separate mask-only ablation: never edit original M2 or a ranking vector.
    q = np.minimum.reduce([r.midrank(x[k]) for k in ("c","c2","deep")])
    for mode in ("Bi","CAP240"):
        guard[mode] = vetoes(alarm_views(curves,mode),q,f,active,gated)
    return curves,dict(smooth=diag,short=detail,windows=windows,veto=guard,boxes=x["boxes"].tolist(),
                       gpu=dict(short=detail["ranked"]["mix"],long=meta["targets"]["long"]))


def alarm_views(curves, mode):
    """Final readout scores, never pass these through a second alarm smoother."""
    n = len(curves["M2"])
    if mode not in ("Bi","CAP240"):
        raise ValueError("mode")
    span = max(1,n//100)
    span = min(span,240) if mode=="CAP240" else span
    def avg(v):
        return r.bi(v,span)
    out = {k:avg(v) for k,v in curves.items()}
    for base,joint,name in [("C_LONG","C_JOINT","P0"),("P1_CORE","J14","J14")]:
        h = curves[joint]-curves[base]
        if not np.allclose(out[base]+avg(h),out[joint],atol=1e-10,rtol=1e-12):
            raise ValueError("EWM identity")
        out[name+"_KEEP"] = out[base]+h
        out[name+"_ROLL"] = out[base]+np.roll(h,n//2)
    return out


def threshold(values,alpha=.1):
    return values.mean()+ndtri(1.-alpha)*values.std()


def vetoes(views,q,f,active,gated):
    """Propose whole-box drops as half-open intervals. No label-dependent decisions."""
    b = views["M2"]
    mask = b>threshold(b)
    loose = b.mean()+1.6*b.std()
    other = views["J14"]>threshold(views["J14"])
    protected = (q>=.7)|(f>=.975)|active|gated
    short,shallow,refused = [],[],[]
    for l,h in r.runs(mask):
        if h-l>60:
            continue
        row = [int(l),int(h)]
        short.append(row)
        if b[l:h].max()>=loose:
            continue
        shallow.append(row)
        if not np.any(other[l:h]|protected[l:h]):
            refused.append(row)
    # Match only box count; explicitly report any difference in point cost.
    by_width = sorted(short,key=lambda x:(x[1]-x[0],x[0]))
    by_height = sorted(shallow,key=lambda x:(b[x[0]:x[1]].max(),x[0]))
    n = len(refused)
    return dict(P0_VETO=refused,P0_WIDTH=by_width[:n],P0_HEIGHT=by_height[:n])
