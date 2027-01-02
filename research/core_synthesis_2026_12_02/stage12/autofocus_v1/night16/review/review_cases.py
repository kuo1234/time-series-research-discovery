"""Post-seal event ledger. All coordinates and IDs stay in memory."""
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import sys
import warnings
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"night16_plan"))
from base16 import old, shared, require
import capacity16
import evidence16
import local16
import supply16
from outside15 import supplement

K = supply16.KSET
BASE = ("CTX","B16")
LOCAL = ("blend","distance","ridge","blend_safe","distance_safe","C16")
MAIN = (*supply16.POOLS, *(a+"_"+b for a in BASE for b in LOCAL))
X0 = ("B_CONTEXT","B_FIFTH","B_NOINK","MATCH_RANDOM","CTRL_RANDOM","MATCH_SHIFT","CTRL_SHIFT")
SOLVES = ("none","long","all")


def single_thread(*args, options, **kwargs):
    # SciPy passes the HiGHS-specific option through with a warning.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options detected.*threads.*")
        return capacity16_milp(*args, options=dict(options,threads=1), **kwargs)


from scipy.optimize import milp as capacity16_milp
capacity16.milp = single_thread


def positions(starts):
    return [p for l in starts for p in range(l,l+61)]


def limits(y, boxes, first, pool, ref, ink):
    k = len(ref["starts"])
    z = dict(slots=k, subsets=0, window_max=0, visible_max=0, gap_max=0, ink_max=0)
    if k:
        e = Events(y,boxes,first,[])
        for subset in combinations(pool,k):
            hits = sorted(e.targets.intersection(positions(subset)))
            last, count = -3, 0
            for p in hits:
                if p-last >= 3:
                    last, count = p,count+1
            marks = supply16.marks(ink, subset)
            z["subsets"] += 1
            z["window_max"] = max(z["window_max"],sum(any(l<=p<l+61 for p in hits) for l in subset))
            z["visible_max"] = max(z["visible_max"],len(hits))
            z["gap_max"] = max(z["gap_max"],min(5*k,count))
            z["ink_max"] = max(z["ink_max"],len(e.targets.intersection(marks)))
    for keep in SOLVES:
        ans = (capacity16.upper(y,boxes,first,pool,ref,keep) if k
               else dict(status="NO_SERVICE"))
        state = ans["status"]
        if state=="UNRESOLVED" and ans["solver_status"]==1:
            state = "TIME_LIMIT"
        z[keep+"_status"] = state
        z[keep] = ans.get("exact")
        if z[keep] is not None:
            require(z[keep]<=z["gap_max"],"MILP exceeds relaxation")
    if z["none"] is not None:
        require(z["none"]>=z["ink_max"],"MILP below ink")
    for a,b in combinations(SOLVES,2):
        if z[b] is not None:
            require(z[a+"_status"]!="INFEASIBLE" and (z[a] is None or z[a]>=z[b]),"nested bounds")
    return z


class Events:
    def __init__(self,y,boxes,first,d0):
        require(y.dtype==bool and y.ndim==1,"binary labels")
        self.y = y
        self.ids = y*np.cumsum(np.diff(y.astype(int),prepend=0)>0)
        self.size = np.bincount(self.ids,minlength=1)
        self.block = np.zeros(len(y),bool)
        for l,r in boxes:
            self.block[l:r] = True
        if first is not None:
            require(0<=first<=len(y)-61,"PEAK geometry")
            self.block[first:first+61] = True
        self.seen = self.hit(self.block)
        self.initial = self.hit(d0)
        self.single = np.flatnonzero(y & (self.size[self.ids]==1))
        self.targets = set(self.single[~self.block[self.single]])
        self.groups = {}
        for kind in ("alarm13","connected"):
            adjacent = np.diff(self.single)<=60
            if kind=="alarm13":
                adjacent &= np.diff(self.ids[self.single])==1
            self.groups[kind] = [self.single[l:r+1] for l,r in old.runs(adjacent)]

    def hit(self,points):
        return set(self.ids[points])-{0}

    def types(self,ids,prefix=""):
        sizes = self.size[list(ids)]
        return {prefix+k:int(v) for k,v in dict(single=(sizes==1).sum(),short2=((sizes>1)&(sizes<=60)).sum(),
                    short=(sizes<=60).sum(),long=(sizes>60).sum()).items()}

    def measure(self,spec):
        ls,pts = spec["starts"],spec["marks"]
        ix = positions(ls)
        require(len(pts)==5*len(ls) and len(set(ix))==len(ix) and set(pts)<=set(ix)
                and all(0<=l<=len(self.y)-61 for l in ls) and not self.block[ix].any()
                and all(b-a>=3 for a,b in zip(sorted(pts),sorted(pts)[1:])),"outside geometry")
        hit = self.hit(pts)
        new = hit-self.seen
        normal = len(pts)-int(self.y[pts].sum())
        seen = sum(t in self.seen for t in self.ids[pts])
        return dict(windows=len(ls),paid=len(pts),normal=normal,new=len(new),
                    repeat_global=len(pts)-normal-len(new),repeated=len(pts)-normal-len(hit),
                    seen_marks=seen,seen_ids=len(hit&self.seen),new_repeats=len(pts)-normal-seen-len(new),
                    normal_window=len(ix)-int(self.y[ix].sum()),empty=sum(not self.y[l:l+61].any() for l in ls),
                    **self.types(new),**self.types(self.hit(ix)-self.seen,"visible_"),
                    **self.types(self.initial|hit,"d0_union_"))

    def dense(self,kind,spec):
        pts = spec["marks"]
        hit = self.initial|self.hit(pts)
        visible = self.seen|self.hit(positions(spec["starts"]))
        z = Counter(groups=0,full=0,one=0,any_hit=0,full_visible=0,gap_normal=0,
                    impossible_pairs=0,missing_groups=0,missing_full=0)
        for group in self.groups[kind]:
            ids = set(self.ids[group])
            missing = ids-self.seen
            z.update(groups=1,full=int(ids<=hit),one=int(len(ids&hit)==1),any_hit=int(bool(ids&hit)),
                     full_visible=int(ids<=visible),gap_normal=sum(group[0]<p<group[-1] and not self.y[p] for p in pts),
                     impossible_pairs=int((np.diff(group)<3).sum()),missing_groups=int(bool(missing)),
                     missing_full=int(bool(missing) and missing<=hit))
        return z


def novel_starts(x,plan):
    legal,_ = shared.outside(len(x["d"]),x["boxes"],plan["first"])
    avail = np.ones(len(x["d"])-60,bool)
    for s in plan["pools"]["CTX"]:
        avail[max(0,s-60):s+61] = False
    novel = legal[avail[legal]]
    require(len(legal)==plan["legal"] and len(novel)==plan["novel"],"supply count")
    return novel


def funnel(e,ctx,bpool,spec,novel,solo,ink):
    def mask(starts):
        v = np.zeros(len(e.y)+1,int)
        v[starts] += 1
        v[np.asarray(starts,int)+61] -= 1
        return v.cumsum()[:-1]>0
    legal = mask(novel)
    votes = mask(np.union1d(supply16.tops(solo,novel,True),supply16.tops(solo,novel,False)))
    old_pool = set(positions(ctx))
    supplied = set(positions(bpool))
    front = set(positions(spec["starts"]))
    pts = spec["marks"]
    reasons = "unreachable no_vote not_pooled not_front gap budget exact".split()
    rows = defaultdict(lambda:Counter(dict.fromkeys(["targets",*reasons],0)))
    for i,p in enumerate(e.single):
        if p not in e.targets:
            continue
        inside = p in old_pool
        if not inside and not legal[p]:
            reason = "unreachable"
        elif not inside and not votes[p]:
            reason = "no_vote"
        elif p not in supplied:
            reason = "not_pooled"
        elif p not in front:
            reason = "not_front"
        elif p in pts:
            reason = "exact"
        elif pts and (-ink[p],p)<(-ink[pts[-1]],pts[-1]):
            require(any(abs(q-p)<3 and (-ink[q],q)<(-ink[p],p) for q in pts),"ink blocking")
            reason = "gap"
        else:
            reason = "budget"
        dist = min((abs(p-e.single[j]) for j in (i-1,i+1) if 0<=j<len(e.single)),default=61)
        near = ("2","3-5","6-15","16-60",">60")[np.searchsorted([2,5,15,60],dist)]
        edge = next(("edge" if min(p-l,l+60-p)<=2 else "interior" for l in (ctx if inside else bpool)
                     if l<=p<l+61),"unplaced")
        for group in ("all","near:"+near,"window:"+edge):
            z = rows["inside" if inside else "outside",group]
            z["targets"] += 1
            z[reason] += 1
    return rows


def ridge_pairs(e,starts,token,ink,before,after):
    """Compare adjacent raw ink maxima with hard separation and soft-penalty reach."""
    out = Counter()
    for l in starts:
        peaks = [p for p in range(l,l+61) if ink[p]>0 and (p==l or ink[p]>ink[p-1])
                 and (p==l+60 or ink[p]>=ink[p+1]) and e.ids[p]]
        for a,b in zip(peaks,peaks[1:]):
            if not 3<=b-a<=12:
                continue
            same = e.ids[a]==e.ids[b]
            high = token[a:b+1].min()>=.8
            kind = ("same" if same else "distinct")+("_high" if high else "_valley")
            out[kind] += 1
            out[kind+"_before"] += int(a in before and b in before)
            out[kind+"_after"] += int(a in after and b in after)
            out[kind+"_split"] += int(a in before and b in before and not (a in after and b in after))
    return out


def score(y,x,plan,extra,d0,meta,history,extras=True):
    first = plan["first"]
    e = Events(y,x["boxes"],first,d0)
    check = evidence16.score_outside(y,x,plan,d0,meta,supplement)
    arms = MAIN+X0 if extras else MAIN
    pools = dict(plan["pools"])
    output = dict(plan["output"])
    novel = np.array([],int)
    solo = token = np.zeros(len(y))
    if first is None:
        require(not output and not pools and not extra.get("output") and not len(x["boxes"]),"no parent")
        pools = dict.fromkeys(arms,[])
        output = {f"{a}/{k}":dict(starts=[],marks=[]) for a in arms for k in K}
    else:
        replay = shared.predict({k:x[k] for k in shared.KEYS},x["boxes"])
        require(first==replay["first"]["peak"][0] and pools["CTX"]==
                [w[0] for w in replay["arms"]["context"][:10]],"historical pool")
        novel = novel_starts(x,plan)
        solo,token = supply16.signals(x)
        for k in K:
            record = (meta["windows"] if k==5 else history["prefix"][str(k)])["context"]
            ref = output[f"CTX/{k}"]
            require(record["starts"]==ref["starts"] and record["arms"]["ink_g3_r0"]==ref["marks"],"CTX")
        if extras:
            require(set(extra["pools"])==set(X0) and set(extra["output"])=={f"{a}/{k}" for a in X0 for k in K},
                    "controls incomplete")
            pools.update(extra["pools"])
            output.update(extra["output"])
        require(set(output)=={f"{a}/{k}" for a in arms for k in K},"arm coverage")
        for arm,pool in pools.items():
            require(len(pool)==len(pools["CTX"]) and len(set(positions(pool)))==61*len(pool)
                    and set(pool)-set(pools["CTX"])<=set(novel),"pool geometry")
        if extras:
            for name in ("RANDOM","SHIFT"):
                left,right = pools["MATCH_"+name],pools["CTRL_"+name]
                indices = lambda p:[i for i,s in enumerate(p) if s not in pools["CTX"]]
                slots = indices(left)
                require(slots==indices(right)==indices(pools["B16"])[:len(indices(pools["B_"+name]))]
                        and all(left[i]==pools["B16"][i] and right[i]==pools["B_"+name][i] for i in slots),
                        "matched controls")
    ctx = pools["CTX"]
    old_pos = set(positions(ctx))
    result = dict(outside={},dense={},capacity={},comparison={},ridge={},
                  funnel=funnel(e,ctx,pools["B16"],output["B16/5"],novel,solo,x["ink"]))
    for k in K:
        ref = output[f"CTX/{k}"]
        events = {}
        for arm in arms:
            name = f"{arm}/{k}"
            spec = output[name]
            ls,pts = spec["starts"],spec["marks"]
            base = arm.split("_")[0] if arm.startswith(("CTX_","B16_")) else arm
            pool = pools[base]
            require(ls==pool[:k],"prefix")
            z = e.measure(spec)
            hit = e.hit(pts)-e.seen
            visible = e.hit(positions(ls))-e.seen
            events[arm] = hit,visible
            if first is not None and arm in MAIN:
                rec = check["rows"][name]
                require(set(rec["event_ids"])==hit and set(rec["visible_ids"])==visible and
                        all(rec[t]==z[t] for t in ("new","normal","repeat_global","repeated","empty")),"ledger")
            before = output[f"{base}/{k}"]["marks"]
            if arm==base:
                require(pts==supply16.marks(token if arm=="B_NOINK" else x["ink"],ls),"selector")
            swaps = len(set(pts)-set(before))
            guarded = arm.endswith(("_safe","_C16"))
            full = False
            if guarded:
                raw = arm.replace("_C16","_ridge").replace("_safe","")
                proposal = output[f"{raw}/{k}"]["marks"]
                full = local16.preserves(before,proposal,len(y))
                require(pts==local16.cautious(before,proposal,len(y)) and
                        not e.types(e.hit(before)-hit-e.seen)["long"],"guard drift")
            def near(r):
                return len(e.targets.intersection(p+i for p in pts for i in range(-r,r+1)))
            def column(p):
                start = min(p//60*60,len(y)-60)
                return start,start+4*((p-start)//4)
            columns = {column(p) for p in pts}
            z.update(targets=len(e.targets),outside_ten=len(e.targets-old_pos),
                     pool_single=len(e.targets.intersection(positions(pool))),
                     pool_escape=len((e.targets-old_pos).intersection(positions(pool))),
                     escape_visible=len((e.targets-old_pos).intersection(positions(ls))),
                     escape_exact=len((e.targets-old_pos).intersection(pts)),
                     inserted=len(set(ls)-set(ctx)),pool_inserted=len(set(pool)-set(ctx)),
                     legal=plan.get("legal",0),novel=len(novel) if base!="CTX" else 0,
                     changed=int(bool(swaps)),swaps=swaps,unchanged=int(not swaps),
                     full=int(full),partial=int(guarded and not full and bool(swaps)),
                     blocked=int(guarded and not full and not swaps),within1=near(1),within2=near(2),
                     same_column=sum(column(p) in columns for p in e.targets),
                     dense_full=check["rows"][name]["dense_full"] if name in check["rows"] else
                     sum(len(s)>1 and s<=set(pts) for s in (e.targets.intersection(range(l,l+61)) for l in ls)))
            result["outside"][arm,k] = z
            for kind in e.groups:
                result["dense"][arm,k,kind] = e.dense(kind,spec)
            if arm.endswith("_C16"):
                result["ridge"][arm,k] = ridge_pairs(e,ls,token,x["ink"],before,pts)
        for arm,(hit,vis) in events.items():
            for base in (BASE if arm.startswith("B16_") else ("CTX",)):
                was,old_vis = events[base]
                result["comparison"][arm,k,base] = dict(**e.types(hit-was,"gain_"),**e.types(was-hit,"lost_"),
                    **e.types(vis-old_vis,"visible_gain_"),**e.types(old_vis-vis,"visible_lost_"))
        for arm in BASE:
            z = limits(y,x["boxes"],first,pools[arm],ref,x["ink"])
            if first is not None:
                require([z[t] for t in ("window_max","visible_max","gap_max")]==
                        check["capacity"][arm][str(k)],"relaxation")
            require(z["ink_max"]>=result["outside"][arm,k]["single"],"ink enumeration")
            result["capacity"][arm,k] = z
    return result
