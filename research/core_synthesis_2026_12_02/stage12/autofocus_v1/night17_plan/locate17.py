"""Fixed CTX marks and a separate synthetic-only plateau rule. No label inputs."""
from itertools import combinations
import numpy as np
from scipy.stats import rankdata
from rank17 import mid, need


def swap(x, starts, baseline, policy):
    """One optional internal replacement. First and last marks of each window stay fixed."""
    n=len(x["ink"])
    need(n>0 and all(x[t].shape==(n,) and np.isfinite(x[t]).all() for t in ("ink","fine","local")),"maps")
    before = sorted(map(int,baseline))
    need(len(before)==5*len(starts) and all(b-a>=3 for a,b in zip(before,before[1:])),"payment")
    need(all(b-a>=61 for a,b in zip(sorted(starts),sorted(starts)[1:])),"window spacing")
    pool = set()
    owned = []
    for l in starts:
        need(0<=l<=len(x["ink"])-61,"window")
        pool.update(range(l,l+61))
        group = [p for p in before if l<=p<l+61]
        owned.append((l,group))
    need(set(before)<=pool,"foreign mark")
    if not before:
        return [],None
    fine = np.minimum(mid(x["fine"]),mid(x["local"]))
    ink = mid(x["ink"])
    if policy=="shift":
        fine = np.roll(fine,len(fine)//2)
    need(policy in ("dual","shift","token"),"policy")
    best = None
    for start,group in owned:
        if len(group)<3:
            continue
        for drop in group[1:-1]:
            if fine[drop]>=.75:
                continue
            for p in range(start,start+61):
                if p in before or fine[p]<.95:
                    continue
                if policy!="token" and (ink[p]<.90 or ink[p]+.05<ink[drop]):
                    continue
                if any(abs(p-a)<3 for a in before if a!=drop):
                    continue
                score = fine[p]-fine[drop]+(0. if policy=="token" else ink[p]-ink[drop])
                candidate=(float(score),-p,-drop)
                if best is None or candidate>best:
                    best=candidate
    if best is None:
        return list(baseline),None
    delta,p,d=best
    add,drop=int(-p),int(-d)
    after=[add if t==drop else t for t in baseline]
    for start,group in owned:
        current=[p for p in after if start<=p<start+61]
        need(len(current)==len(group) and (not group or
             group[0] in current and group[-1] in current),"lost anchors")
    need(all(b-a>=3 for a,b in zip(sorted(after),sorted(after)[1:])),"spacing")
    return after,dict(add=add,drop=drop,delta=delta)


def review(x,meta):
    base=meta["outside"]
    output={}
    for k in (1,3,5):
        key="CTX/"+str(k)
        need(key in base["output"] or not base["output"] and not len(x["boxes"]),"missing CTX")
        ref=base["output"].get(key,dict(starts=[],marks=[]))
        starts=ref["starts"]
        need(len(starts)<=k and all(all(a+61<=l or r<=a for l,r in x["boxes"])
             and abs(a-base["first"])>=61 for a in starts),"blocked window")
        for arm,policy in (("C17","dual"),("C17_SHIFT","shift"),("C17_TOKEN","token")):
            pts,step=swap(x,starts,ref["marks"],policy)
            output[arm+"/"+str(k)]=dict(starts=starts,marks=pts,step=step)
    return output


def plateau(raw, start, count, rule="pair"):
    """Synthetic only. Return original coordinates. start is the sealed G16 window."""
    need(count in (1,2) and rule in ("early","mean","pair","isolated"),"configuration")
    a = raw[0,:,0]
    need(a.ndim==2 and len(a)==4 and np.isfinite(a).all(),"phase map")
    v=rankdata(a,axis=-1)/a.shape[-1]
    med,avg=np.median(v,axis=0),v.mean(axis=0)
    lo=int(start)-3
    need(0<=lo and lo+61<=len(med),"grid")
    legal=np.arange(lo,lo+61)
    top=legal[med[legal]==med[legal].max()]
    def first(ids,method):
        s=ids[med[ids]==med[ids].max()]
        return int(s[avg[s].argmax()] if method=="mean" else s[0])
    anchor=first(legal,"early")
    if rule=="pair" and count==2:
        # Exact two-mark search, including both ends of a tied plateau when feasible.
        # Only pairs that keep one global maximum qualify.
        def merit(t):
            i,j=t
            return (min(med[i],med[j]),avg[i]+avg[j],-i,-j)
        i,j=max(((i,j) for i,j in combinations(legal,2) if j-i>=3 and
                 max(med[i],med[j])==med[anchor]),key=merit)
        return [int(t+3) for t in sorted((i,j),key=lambda t:(-med[t],-avg[t],t))]
    isolated=top[-1]-top[0]<=2 and len(top)==top[-1]-top[0]+1
    method="mean" if rule=="mean" or rule in ("pair","isolated") and isolated else "early"
    i=first(legal,method)
    ans=[i+3]
    if count==2:
        ans.append(first(legal[np.abs(legal-i)>=3],method)+3)
    return ans
