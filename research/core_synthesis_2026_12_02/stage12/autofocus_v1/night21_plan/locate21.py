"""NIGHT21 blind shadow proposals. Half-open sample geometry. No event labels."""
from operator import index
import numpy as np


def require(test,msg):
    if not test:
        raise ValueError(msg)


def ids(values):
    out = []
    for v in values:
        require(not isinstance(v,(bool,np.bool_)),'boolean index')
        out.append(index(v))
    return out


def vector(x,n=None):
    v = np.asarray(x)
    require(v.ndim==1 and v.dtype.kind=='f' and np.isfinite(v).all() and len(v)>0
            and n in (None,len(v)),'point axis')
    return v


def spaced(xs,gap=3):
    v = sorted(xs)
    return all(j-i>=gap for i,j in zip(v,v[1:]))


def ctx_windows(n,old,starts):
    o,s = sorted(ids(old)),sorted(ids(starts))
    require(len(s)==5 and spaced(s,61) and 0<=s[0] and s[-1]+61<=n,'CTX geometry')
    part = {a:[p for p in o if a<=p<a+61] for a in s}
    require(len(o)==25 and spaced(o) and sum(part.values(),[])==o,'CTX budget')
    return part


def zoom_start(a,n):
    require(0<=a<=n-61 and n>=120,'zoom extent')
    return min(n-120,max(0,a-30))


def offers(v,a):
    """Two hypotheses only. A plateau can contribute at most one local peak."""
    x = vector(v,61)
    peaks = np.flatnonzero((x>np.r_[-np.inf,x[:-1]]) & (x>=np.r_[x[1:],-np.inf]))
    ans = []
    for j in peaks[np.lexsort((peaks,-x[peaks]))]:
        if x[j]>np.quantile(x,.95,method='higher') and all(abs(int(j)-p)>=3 for p in ans):
            ans.append(int(j))
            if len(ans)==2:
                break
    return [a+j for j in ans]


def covered(d,after,p0,n):
    # Is every length-61 interval containing d still hit by a same-window mark or P0?
    s = set(after)|set(p0)
    return all(any(a<=p<a+61 for p in s) for a in range(max(0,d-60),min(d,n-61)+1))


def replace(n,starts,old,p0,track):
    """One optional edit per window. Preserve the exact original allocation, even zeros."""
    part = ctx_windows(n,old,starts)
    o = sorted(ids(old))
    p0 = ids(p0)
    require(all(0<=p<n for p in p0) and set(track)==set(part),'anchors or missing track')
    swaps, proposals, trial = [],{},[]
    for a,marks in part.items():
        v = vector(track[a],61)
        proposals[a] = offers(v,a)
        opts = []
        for order,p in enumerate(proposals[a]):
            if p in o or min(abs(p-t) for t in o)<3:
                continue
            for d in marks:
                after = sorted(set(marks)-{d}|{p})
                if (d not in p0 and v[p-a]>v[d-a] and spaced((set(o)-{d})|{p})
                        and covered(d,after,p0,n)):
                    opts.append((order,float(v[d-a]),d,p,after))
        if opts:
            _,_,d,p,after = min(opts)
            swaps.append((a,d,p))
            trial.extend(after)
        else:
            trial.extend(marks)
    fallback = not spaced(trial)
    result = o if fallback else trial
    final = ctx_windows(n,result,starts)
    require(all(len(part[a])==len(final[a]) and len(set(final[a])-set(part[a]))<=1 for a in part),
            'changed quota')
    return dict(offers=proposals,attempts=swaps,fallback=fallback,marks=result)


def supply(score,boxes,first,ctx):
    """Explore up to four disjoint 61-point windows outside ALL old CTX candidates."""
    v = vector(score)
    n = len(v)
    windows = ids(ctx)
    require(len(windows)<=10 and spaced(windows,61),'CTX pool')
    block = np.zeros(n,bool)
    for l,r in boxes:
        l,r = ids((l,r))
        require(0<=l<r<=n,'M2 span')
        block[l:r] = True
    for a in ids([first])+windows:
        require(0<=a<=n-61,'exclusion')
        block[a:a+61] = True
    pref = np.r_[0,np.cumsum(block,dtype=np.int64)]
    valid = np.flatnonzero(pref[61:]==pref[:-61])
    peaks = np.flatnonzero((v>np.r_[-np.inf,v[:-1]]) & (v>=np.r_[v[1:],-np.inf]) & ~block)
    result = []
    for p in peaks[np.lexsort((peaks,-v[peaks]))]:
        lo,hi = np.searchsorted(valid,[p-60,p+1])
        if hi==lo:
            continue
        options = (int(a) for a in valid[lo:hi] if all(abs(a-b)>=61 for b in result))
        start = min(options,key=lambda x:(abs(x+30-p),x),default=None)
        if start is not None:
            result.append(start)
            if len(result)==4:
                break
    return result


def secondary(case,score):
    """Exactly the historical H18 supplemental payment. Does not spend a CTX mark."""
    x = vector(score,case['n'])
    require(case['k']==int(bool(case['options'])),'H18 eligibility')
    if not case['k']:
        return None
    first = case['options'][0]
    lo,hi,stay = ids((first['lo'],first['hi'],first['stay']))
    require(0<=lo<=stay<hi<=len(x),'H18 bounds')
    ok = np.ones(hi-lo,bool)
    for p in ids(case['keep']):
        if lo-2<=p<hi+2:
            ok[max(0,p-2-lo):min(hi-lo,p+3-lo)] = False
    require(ok[stay-lo],'H18 stay')
    legal = np.flatnonzero(ok)+lo
    best = int(legal[np.argmax(x[legal])])
    return best if x[best]>x[stay] else stay


def tracks(n,starts,zoom):
    """zoom is keyed by the absolute start of a 120-point crop. Values are 120 scores."""
    result = {}
    for a in ids(starts):
        s = zoom_start(a,n)
        v = vector(zoom[s],120)
        result[a] = v[a-s:a-s+61].copy()
    return result


def window_trial(n,starts,old,extra,score,tracks_by_window):
    """Exploratory only. Transfer the actual fifth quota, never reallocate the other four."""
    v = vector(score,n)
    part = ctx_windows(n,old,starts)
    base = ids(starts)
    fifth = base[4]  # CTX priority, not chronological order
    add = ids(extra)
    require(len(add)<=4 and spaced(base+add,61) and all(0<=a<=n-61 for a in add),'extra pool')
    keep = [p for a in base[:4] for p in part[a]]
    k = len(part[fifth])
    best = fifth
    def strength(a):
        return max((float(v[p]) for p in offers(tracks_by_window[a],a)),default=-np.inf)
    if k:
        best = max([fifth]+add,key=strength)
    if best==fifth:
        return dict(starts=base,marks=sorted(ids(old)),changed=False,quota=k,reason='stay')
    track = vector(tracks_by_window[best],61)
    marks = list(keep)
    for i in np.argsort(-track,kind='stable'):
        p = best+int(i)
        if all(abs(p-q)>=3 for q in marks):
            marks.append(p)
            if len(marks)==25:
                break
    if len(marks)<25:
        return dict(starts=base,marks=sorted(ids(old)),changed=False,quota=k,reason='quota')
    ws = base[:4]+[best]
    ctx_windows(n,marks,ws)
    return dict(starts=ws,marks=sorted(marks),changed=True,quota=k,reason='transfer')
