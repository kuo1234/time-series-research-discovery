"""In-memory scoring of frozen NIGHT15 decisions. No file or identity joins."""
from collections import Counter
from itertools import combinations
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/d) for d in ("night15_plan", "night13")]
import score15
import boxes15 as b
import rank15 as r
import alarm13
import shared12

B1 = ("PEAK", "SCORE", *b.ARMS)
B2 = ("CTX", "SCORE", "CROSS", "SAME", "RANDOM", "MISPAIR")
B3 = ("M2", "VETO", "LOW", "NARROW")
REASONS = ("long_band", "dense", "no_embed", "no_two_sides", "too_few",
           "zero_flank", "phase_or_quality", "zero_center", "matched")


def require(value, message):
    if not value:
        raise ValueError(message)


def starts(n):
    return np.unique(np.r_[np.arange(0,n-59,60),n-60])


class Events:
    def __init__(self, y):
        require(y.dtype == bool and y.ndim == 1 and len(y) >= 61, "label geometry")
        self.y = y
        self.ids = np.cumsum(np.diff(y.astype(int), prepend=0)>0)*y
        self.size = np.bincount(self.ids, minlength=1)
        edges = r.runs(y)
        self.singles = set(np.flatnonzero(self.size[1:] == 1)+1)
        self.single_at = {int(edges[i-1,0]) for i in self.singles}
        # Consecutive singleton events, no intervening event, gap in starts <=60.
        adjacent = (self.size[1:-1]==1) & (self.size[2:]==1) & (np.diff(edges[:,0])<=60)
        self.groups = [set(range(i+1,j+2)) for i,j in r.runs(adjacent)]
        self.st = starts(len(y))

    def hit(self, ix):
        return set(self.ids[ix])-{0}

    def bins(self, ids, prefix=""):
        sizes = self.size[list(ids)]
        return {prefix+k: int(n) for k,n in (
            ("events",len(ids)), ("single",(sizes==1).sum()), ("short2",((sizes>1)&(sizes<=60)).sum()),
            ("short",(sizes<=60).sum()), ("long",(sizes>=61).sum()))}

    def compare(self, ids, old, prefix=""):
        return {**self.bins(ids,prefix), **self.bins(ids-old,"gain_"+prefix),
                **self.bins(old-ids,"lost_"+prefix)}

    def tolerance(self, pts, targets):
        close, column, near = set(), set(), set()
        for p in pts:
            a = int(self.st[np.searchsorted(self.st+60,p,side="right")])
            l = a+4*((p-a)//4)
            close.update(range(p-1,p+2))
            column.update(range(max(l,p//60*60),l+4))
            near.update(range(p-30,p+31))
        return dict(within1=len(targets & close), same_column=len(targets & column),
                    within30=len(targets & near))

    def dense(self, visible, exact, costs, old_visible, old_exact):
        out = dict(groups=len(self.groups), **costs)
        for name, now, old in (("visible",visible,old_visible),("exact",exact,old_exact)):
            out["any_"+name] = sum(bool(g & now) for g in self.groups)
            out["all_"+name] = sum(g <= now for g in self.groups)
            out["gain_all_"+name] = sum(g <= now and not g <= old for g in self.groups)
            out["lost_all_"+name] = sum(g <= old and not g <= now for g in self.groups)
        return out


def priority(e, plan, x):
    check = score15.reviews(e.y,plan,x)
    rows, orders = plan["rows"], plan["orders"]
    base = orders["PEAK"]
    require(all(w["height"]==x["d"][w["p"]] for w in rows), "P0 height")
    movable = [j for j in base if rows[j]["reason"]=="matched"]
    legal = movable if base and base[0] in movable else base[:1]
    wins = [set(range(w["start"],w["start"]+61)) for w in rows]
    hits = [e.hit(list(win)) for win in wins]
    box = [e.hit(slice(w["a"],w["b"])) for w in rows]
    inside = [e.hit(slice(max(w["start"],w["a"]),min(w["start"]+61,w["b"]))) for w in rows]
    anchors = [e.hit([w["p"]]) for w in rows]
    old = hits[base[0]] if base else set()
    keep = {i for i in old if e.size[i]>=61}
    out = dict(priority={},priority_upper={},dense={})
    for name, pool in (("all",base),("movable",legal),("protected",[j for j in legal if keep<=hits[j]])):
        out["priority_upper"][name,"ORACLE"] = dict(
            choices=len(pool), can_hit=int(any(hits[j] for j in pool)),
            rescue=int(not old and any(hits[j] for j in pool)),
            at_risk=int(bool(old) and any(not hits[j] for j in pool)),
            can_inside=int(any(inside[j] for j in pool)), can_box=int(any(box[j] for j in pool)),
            can_anchor=int(any(anchors[j] for j in pool)),
            max_events=max((len(hits[j]) for j in pool),default=0),
            max_single=max((len(hits[j]&e.singles) for j in pool),default=0),
            min_normal=min((61-int(e.y[list(wins[j])].sum()) for j in pool),default=0))
    def union(values, ids):
        return set().union(*(values[j] for j in ids))
    def cost(ids):
        return len(union(wins,ids))
    for arm in B1:
        order = orders[arm]
        cap = min(3,len(order))
        equal = max(k for k in range(cap+1) if cost(order[:k])==cost(base[:k]))
        for policy,k in (("first",1),("three",cap),("equal",equal)):
            ids, ref = order[:k], base[:k]
            points = union(wins,ids)
            ref_points = union(wins,ref)
            hit, prior = union(hits,ids), union(hits,ref)
            bx, within, pts = (union(v,ids) for v in (box,inside,anchors))
            delays = [next(i for i,j in enumerate(order) if eid in hits[j]) for eid in keep-hit]
            z = dict(sent=len(ids), delivered=int(bool(ids)), changed=int(ids!=ref),
                     points=len(points), ref_points=len(ref_points), repeat_points=61*len(ids)-len(points),
                     normal=len(points)-int(e.y[list(points)].sum()), equal_cost=int(len(points)==len(ref_points)),
                     ref_normal=len(ref_points)-int(e.y[list(ref_points)].sum()), ref_window=int(bool(prior)),
                     ref_point=int(bool(union(anchors,ref))),ref_inside=int(bool(union(inside,ref))),
                     ref_box=int(bool(union(box,ref))),reduced=int(policy=="equal" and k<cap),
                     **e.bins(prior,"ref_"),
                     window=int(bool(hit)), box=int(bool(bx)), inside=int(bool(within)), point=int(bool(pts)),
                     outside_only=int(bool(hit and not within)), empty=int(bool(ids) and not hit),
                     correct_swap=int(bool(hit and not prior)), wrong_swap=int(bool(prior and not hit)),
                     both_hit=int(bool(hit and prior)), both_miss=int(not hit and not prior),
                     changed_hit=int(ids!=ref and bool(hit and prior)),
                     changed_miss=int(ids!=ref and not hit and not prior),
                     repeat_events=sum(len(hits[j]) for j in ids)-len(hit),
                     delay_sum=sum(delays), delay_max=max(delays,default=0),
                     delayed_long=len(delays), after_three=sum(t>=3 for t in delays),
                     **e.compare(hit,prior), **e.compare(pts,union(anchors,ref),"anchor_"),
                     **e.compare(bx,union(box,ref),"box_"), **e.bins(within,"inside_"),
                     **e.tolerance([rows[j]["p"] for j in ids],e.single_at))
            if policy=="first" and base:
                orig = check["arms"][arm]
                require(all(z[key]==orig[key] for key in ("normal","window","box","inside","point",
                        "outside_only","changed","correct_swap","wrong_swap")), "first readout")
            out["priority"][policy,arm] = z
            out["dense"][policy,arm] = e.dense(hit,pts,dict(normal=z["normal"],points=z["points"]),
                                                prior,union(anchors,ref))
    return out


def veto(e, plan, d0, old, smooth, mask):
    rows, drops = plan["rows"],plan["drops"]
    t = alarm13.Truth(e.y,d0)
    initial = t.measure(smooth,mask)
    require(len(d0)==len(old) and mask[d0].all() and
            all(0<=a<z<=len(mask) and mask[a:z].all() for a,z in old), "D0 geometry")
    require(not drops or drops.keys()==set(B3[1:]), "unequal drop count")
    old_points = np.zeros_like(mask)
    for a,z in old:
        old_points[a:z] = True
    raw = e.hit([w["p"] for w in rows])
    pre = e.hit(d0)
    narrow = legal = repeat = 0
    for i,w in enumerate(rows):
        if w["reason"]!="matched" or w["b"]-w["a"]>60:
            continue
        narrow += 1
        left = rows[i-1]["b"] if i else 0
        right = rows[i+1]["a"] if i+1<len(rows) else len(mask)
        if right-left>=61:
            continue
        legal += 1
        main, bad = [np.array(w["central"][arm]).reshape(3,2).min(1) for arm in ("CROSS","MISPAIR")]
        repeat += int((main<bad).all() and np.median(main)<=.5*np.median(bad))
    require(bool(repeat)==bool(drops), "veto eligibility")
    results = {}
    for arm in B3:
        j = drops.get(arm)
        m = mask.copy()
        if j is not None:
            w = rows[j]
            m[w["a"]:w["b"]] = False
        require(not r.lost_possible(mask,m),"unsafe veto")
        result = t.compare(initial,t.measure(smooth,m))
        # Keep the original D0 intact. Also report what requiring containment would cost.
        present = [i for i in d0 if m[i]]
        removed = mask & ~m
        result.update(removed=int(j is not None), narrow_pool=narrow,legal_pool=legal,
                      repeated_pool=repeat, removed_points=int(removed.sum()),
                      removed_normal=int((removed&~e.y).sum()), removed_empty=int(j is not None and not e.y[removed].any()),
                      same_as_veto=int(j is not None and drops["VETO"]==j),
                      d0_outside=len(d0)-len(present), d0_files=int(len(present)!=len(d0)),
                      d0_windows_affected=sum(bool(removed[a:z].any()) for a,z in old),
                      d0_union=int(old_points.sum()), d0_union_normal=int((old_points&~e.y).sum()),
                      d0_removed_union=int((old_points&removed).sum()),
                      **e.bins(pre-e.hit(present),"exposed_d0_"),
                      **e.compare(e.hit([w["p"] for i,w in enumerate(rows) if i!=j]),raw,"raw_"))
        require(result["lost_long"]==0, "long geometry regression")
        results["Bi",arm] = result
    return results


def ink_marks(ink, starts):
    # Independent replay with a cross-window exclusion set and chronological ties.
    positions = (np.array(starts,dtype=int)[:,None]+np.arange(61)).ravel()
    order = positions[np.lexsort((positions,-ink[positions]))]
    chosen, blocked = [],set()
    for i in order:
        if i not in blocked:
            chosen.append(int(i))
            blocked.update(range(i-2,i+3))
            if len(chosen)==len(starts)*5:
                break
    require(len(chosen)==len(starts)*5,"ink quota")
    return chosen


def capacity(options, targets, ink):
    ls = [w["start"] for w in options]
    pools = [targets.intersection(range(l,l+61)) for l in ls]
    front, tail = set().union(*pools[:5]), set().union(*pools[5:])
    def gap3(points):
        last, n = -3,0
        for p in sorted(points):
            if p-last>=3:
                last, n = p,n+1
        return n
    def found(starts):
        return len(targets.intersection(ink_marks(ink,starts)))
    free = {i for i,w in enumerate(options) if w["reason"]=="matched"}
    result = {}
    for k in (1,3,5):
        slots = min(k,len(ls))
        required = set(range(slots))-free
        z = dict(supplied=len(ls), short_supply=int(len(ls)<10), targets=len(targets),
                 target_files=int(bool(targets)), missing_pool=int(bool(targets and not (front|tail))),
                 front=len(front),tail=len(tail),outside_ten=len(targets-front-tail),
                 tail_files=int(bool(tail)), tail_only_files=int(bool(tail and not front)),
                 front_windows=sum(map(bool,pools[:5])), tail_windows=sum(map(bool,pools[5:])),
                 tail_ink=found(ls[5:]),full_ink=found(ls),full_budget=5*len(ls),
                 selected_max=0, visible_max=0, gap3_max=0, ink_max=0, movable_ink_max=0,
                 movable_visible_max=0, movable_window_max=0, subsets=0, movable_subsets=0)
        for ix in combinations(range(len(ls)),slots):
            seen = set().union(*(pools[i] for i in ix))
            count = sum(bool(pools[i]) for i in ix)
            exact = found([ls[i] for i in ix]) if seen else 0
            z["subsets"] += 1
            z["selected_max"] = max(z["selected_max"],count)
            z["visible_max"] = max(z["visible_max"],len(seen))
            z["gap3_max"] = max(z["gap3_max"],min(5*slots,gap3(seen)))
            z["ink_max"] = max(z["ink_max"],exact)
            if set(ix)-free==required:
                z["movable_subsets"] += 1
                z["movable_ink_max"] = max(z["movable_ink_max"],exact)
                z["movable_visible_max"] = max(z["movable_visible_max"],len(seen))
                z["movable_window_max"] = max(z["movable_window_max"],count)
        result["K"+str(k),"ORACLE"] = z
    return result


def outside(e, plan, x, mask, d0, old, meta, extra):
    side = plan["outside"]
    require(bool(side)==bool(plan["rows"]), "missing outside plan")
    original = score15.supplement(e.y,side,meta)
    options, output = side.get("options",[]),side.get("output",{})
    if side:
        require(side["first"]==plan["rows"][plan["orders"]["PEAK"][0]]["start"], "PEAK was moved")
        require(set(output)=={f"{a}/{k}" for a in B2 for k in (1,3,5)}, "outside arm coverage")
        prior = shared12.predict({k:x[k] for k in shared12.KEYS}, x["boxes"])
        require([[w["start"],w["p"]] for w in options]==prior["arms"]["context"][:10],"context pool")
    used = mask.copy()
    if side:
        used[side["first"]:side["first"]+61] = True
    seen = e.hit(used)
    targets = {p for p in e.single_at if not used[p]}
    projected = np.zeros_like(mask)
    for l,h in old:
        projected[l:h] = True
    out = dict(outside={},dense={},capacity=capacity(options,targets,x["ink"]))
    initial = e.hit(d0)
    missing = [group-seen for group in e.groups if group-seen]
    for arm in B2:
        free = [i for i,w in enumerate(options) if arm=="SCORE" and w["reason"]!="long_band"
                or arm not in ("CTX","SCORE") and w["reason"]=="matched"]
        q = iter(sorted(free,key=lambda i: -(options[i]["score"] if arm=="SCORE" else options[i]["scores"][arm])))
        order = [next(q) if i in free else i for i in range(len(options))]
        last = set()
        for k in (1,3,5):
            name = f"{arm}/{k}"
            empty = dict(starts=[],marks=[])
            row, ref = output.get(name,empty), output.get(f"CTX/{k}",empty)
            ls, marks = row["starts"], row["marks"]
            require(ls==[options[i]["start"] for i in order[:k]] and
                    marks==ink_marks(x["ink"],ls),"outside order or ink replay")
            if side and arm=="CTX":
                record = (meta["windows"] if k==5 else extra["prefix"][str(k)])["context"]
                require(ls==record["starts"] and marks==record["arms"]["ink_g3_r0"], "CTX prefix drift")
            def positions(st):
                return [p for l in st for p in range(l,l+61)]
            ix = positions(ls)
            visible = e.hit(ix)-seen
            before = e.hit(positions(ref["starts"]))-seen
            all_marks = e.hit(marks)
            actual = all_marks-seen
            prior = e.hit(ref["marks"])-seen
            windows = [e.hit(slice(l,l+61))-seen for l in ls]
            single = [w & e.singles for w in windows]
            dense = [w for w in single if len(w)>1]
            movable = [i for i,w in enumerate(options) if w["reason"]=="matched"]
            z = dict(windows=len(ls), sent=len(marks), points=len(ix), shortage=k-len(ls),
                     swappable=int(bool(movable) and movable[0]<k<=movable[-1]),
                     changed=int(ls!=ref["starts"]), changed_set=int(set(ls)!=set(ref["starts"])),
                     swapped_in=len(set(ls)-set(ref["starts"])), normal=len(marks)-int(e.y[marks].sum()),
                     normal_window=len(ix)-int(e.y[ix].sum()), empty=sum(not e.y[l:l+61].any() for l in ls),
                     repeated=int(e.y[marks].sum())-len(all_marks), seen_events=len(all_marks & seen),
                     single_windows=sum(map(bool,single)), found=int(bool(actual&e.singles)),
                     rescued=int(bool(actual&e.singles) and not prior&e.singles),
                     reversed=int(bool(prior&e.singles) and not actual&e.singles),
                     dense=len(dense), dense_full=sum(w<=actual for w in dense),
                     repeated_windows=sum(map(len,windows))-len(visible),
                     visible=len(visible & e.singles), pool_files=int(bool(targets)),
                     extra_d0=len(ix)-int(projected[ix].sum()), d0_plus_marks=len(d0)+len(marks),
                     marginal_gain=len((actual-last)&e.singles), marginal_lost=len((last-actual)&e.singles),
                     **e.compare(actual,prior), **e.compare(visible,before,"visible_"),
                     **e.bins(initial|all_marks,"joint_"), **e.tolerance(marks,targets))
            if side:
                check = original[name]
                require(all(z[f]==check[f] for f in ("sent","normal","normal_window","empty","repeated",
                        "found","visible","single_windows","dense","dense_full")) and
                        [z[f] for f in ("single","short2","long")]==check["events"], "outside readout")
            last = actual
            key = "K"+str(k),arm
            out["outside"][key] = z
            dense_starts = [l for l,w in zip(ls,single) if len(w)>1]
            dense_sent = [p for p in marks if any(l<=p<l+61 for l in dense_starts)]
            # A covered singleton need not have an exact D0 center.
            out["dense"][key] = e.dense(seen|visible,initial|all_marks,
                dict(points=len(ix),normal=z["normal_window"],normal_marks=z["normal"],
                     dense_windows=len(dense),full_windows=z["dense_full"],
                     dense_marks=len(dense_sent),dense_normal_marks=len(dense_sent)-int(e.y[dense_sent].sum()),
                     missing_groups=len(missing),missing_all=sum(g<=actual for g in missing),
                     missing_any=sum(bool(g&actual) for g in missing),
                     dense_targets=sum(map(len,dense)),dense_exact=sum(len(w&actual) for w in dense)),
                seen|before,initial|e.hit(ref["marks"]))
    return out


def references(e, lane, rows, order, mask, out):
    reasons = Counter(w["reason"] for w in rows)
    require(not reasons.keys()-set(REASONS), "unrecognized rejection")
    matched = reasons["matched"]
    first = rows[order[0]]["reason"] if order else None
    availability = dict(candidates=len(rows), none=int(not rows), one=int(len(rows)==1),
        no_match=int(not matched), solitary_match=int(matched==1), multi=int(matched>=2),
        swappable=int(first=="matched" and matched>=2), fixed=int(bool(order) and first!="matched"),
        abstained=len(rows)-matched, **{k: reasons[k] for k in REASONS},
        **{"first_"+k:int(first==k) for k in REASONS})
    out["availability"][lane,"CROSS"] = availability
    phase = {h:dict(tested=0,selected=0,edge=0,query_edge=0,limit=0,g_sum=0.,
                    cross_sum=0.,same_sum=0.,miss_sum=0.,beat_same=0,beat_miss=0) for h in range(-7,8)}
    refs = {a:dict(pairs=0,zero_shift=0,edge=0,limit=0,changed_view=0,changed_pair=0,
                   query_event=0,query_column_event=0,query_view_event=0,
                   same_anchor_event=0,same_column_event=0,same_view_event=0,same_group_event=0,
                   same_neighbor_event=0,any_alarm=0,any_event=0,same_queries=0,
                   same_nearest=0,same_two_thirds=0,nearest=0,
                   distance_sum=0.,score_sum=0.,nearest_sum=0.,beat_cross=0) for a in b.ARMS[:5]}
    cost = Counter(flank_pairs=0,tested=0,completed_thirds=0,queried=0,unique_central=0)
    for w in rows:
        if "view" not in w:
            require(w["reason"] in ("dense","long_band","no_embed","no_two_sides"), "missing view")
            continue
        cost["queried"] += 1
        st, n = e.st,len(mask)
        i,c,p = w["view"],w["col"],w["p"]
        require(i==np.searchsorted(st+60,p,side="right") and 0<i<len(st)-1 and
                st[i+1]-st[i]==st[i]-st[i-1]==60 and (p-st[i])//4==c, "query alignment")
        h0,h1 = max(-7,-c),min(7,14-c)
        pairs = w["flank_pairs"]
        tested,remainder = divmod(pairs,16*(h1-h0+1))
        groups = b.candidates(st,i,n,[(w["a"],w["b"])] if lane=="B1" else [])
        ends = np.cumsum([len(g) for g in groups]).tolist()
        require(not remainder and tested in [0,*ends] and
                (min(map(len,groups))<4)==(w["reason"]=="too_few"), "flank cost")
        cost["completed_thirds"] += ends.index(tested)+1 if tested else 0
        cost["flank_pairs"] += pairs
        cost["tested"] += tested
        for h in range(h0,h1+1):
            phase[h]["tested"] += tested
        if w["reason"]!="matched":
            continue
        plan = w["plan"]
        require(len(plan)==6 and tested==ends[-1],"incomplete reference plan")
        for t,g in enumerate(groups):
            two = plan[2*t:2*t+2]
            require(len({w[key] for w in two for key in ("j","miss")})==4 and
                    all(w[key] in g for w in two for key in ("j","miss")) and
                    [w["early"][0] for w in two]==g[:2] and
                    len({w["random"][0] for w in two}&set(g))==2, "reference or miss geometry")
        anchor = e.hit([p])
        a = int(st[i])
        qcol = e.hit(slice(a+4*c,a+4*c+4))
        view = e.hit(slice(a,a+60))
        query = e.hit(slice(a-60,a+120))
        unique = set()
        main = np.asarray(w["central"]["CROSS"])
        g = np.array([row["g"] for row in plan])
        require(np.all((0<=g)&(g<=2)) and w["scores"]["MEDIAN"]==np.median(main)
                and w["scores"]["MINUS_G"]==np.median(main-g)
                and w["scores"]["FLANK"]==-np.median(g),"derived readouts")
        for arm,z in refs.items():
            d = np.array(w["central"][arm])
            require(d.shape==(6,) and np.all((0<=d)&(d<=2)) and
                    w["scores"][arm]==b.cross_stat(d), "central distances")
            best = set(2*np.arange(3)+d.reshape(3,2).argmin(1))
            z["score_sum"] += w["scores"][arm]
            contaminated = set()
            for k,row in enumerate(plan):
                if arm in ("RANDOM","EARLY"):
                    j,h = row[arm.lower()]
                else:
                    j = row["miss" if arm=="MISPAIR" else "j"]
                    h = 0 if arm=="SAME" else row["h"]
                require(h0<=h<=h1,"invalid shift")
                unique.add((j,h))
                start = int(st[j])
                col = start+4*(c+h)
                donor = e.hit(slice(start,start+60))
                target = e.hit(slice(col,col+4))
                flank = e.hit(slice(start-60,start)) | e.hit(slice(start+60,start+120))
                shared = bool(qcol & target)
                if shared:
                    contaminated.add(k//2)
                boundary = int(c+h in (0,14))
                limit = int(h in (h0,h1))
                z["pairs"] += 1
                z["zero_shift"] += int(h==0)
                z["edge"] += boundary
                z["limit"] += limit
                z["changed_view"] += int(j!=row["j"])
                z["changed_pair"] += int((j,h)!=(row["j"],row["h"]))
                z["query_event"] += int(bool(anchor))
                z["query_column_event"] += int(bool(qcol))
                z["query_view_event"] += int(bool(view))
                z["same_anchor_event"] += int(bool(anchor&target))
                z["same_column_event"] += int(shared)
                z["same_view_event"] += int(bool(view&donor))
                z["same_group_event"] += int(bool(query&(flank|donor)))
                z["same_neighbor_event"] += int(bool(view&flank))
                z["any_alarm"] += int(mask[start-60:start+120].any())
                z["any_event"] += int(bool(target))
                z["same_nearest"] += int(k in best and shared)
                z["nearest"] += int(k in best)
                z["nearest_sum"] += float(d[k]) if k in best else 0.
                z["distance_sum"] += float(d[k])
                z["beat_cross"] += int(d[k]<main[k])
                if arm=="CROSS":
                    ph = phase[h]
                    ph["selected"] += 1
                    ph["edge"] += boundary
                    ph["query_edge"] += int(c in (0,14))
                    ph["limit"] += limit
                    ph["g_sum"] += row["g"]
                    ph["cross_sum"] += float(d[k])
                    for name,key in (("same","SAME"),("miss","MISPAIR")):
                        other = w["central"][key][k]
                        ph[name+"_sum"] += other
                        ph["beat_"+name] += int(d[k]<other)
            z["same_queries"] += int(bool(contaminated))
            z["same_two_thirds"] += int(len(contaminated)>=2)
        cost["unique_central"] += len(unique)
    for h,ph in phase.items():
        out["b_phase"][lane,f"h{h:+d}"] = ph
    for arm,z in refs.items():
        out["reference"][lane,arm] = z
    for arm in (*(B1 if lane=="B1" else B2), "SHARED"):
        search = arm not in ("PEAK","SCORE","CTX")
        side = cost["flank_pairs"] if search else 0
        central = (30 if arm=="SHARED" else 6)*matched if search else 0
        out["b_cost"][lane,arm] = dict(
            queries=len(rows) if search else 0, attempted=cost["queried"] if search else 0,
            matched=matched if search else 0, tested=cost["tested"] if search else 0,
            thirds=cost["completed_thirds"] if search else 0, left=side//2,right=side//2,
            central=central, unique_central=cost["unique_central"] if arm=="SHARED" else central,
            consumed=0 if arm=="FLANK" else central, column_products=896*(side+central),
            partial_zero_center=reasons["zero_center"] if search else 0, new_forwards=0)


def score(y, x, plan, d0, old, meta, extra):
    e = Events(y)
    mask = r.alarm(x["d"],False)
    require(y.shape==x["d"].shape==(meta["short"]["n"],) and
            r.runs(mask).tolist()==meta["boxes"]==x["boxes"].tolist(),"M2 mask alignment")
    out = priority(e,plan,x)
    for name, rows in outside(e,plan,x,mask,d0,old,meta,extra).items():
        out.setdefault(name,{}).update(rows)
    out["veto"] = veto(e,plan,d0,old,r.smooth(x["d"],False),mask)
    out.update(availability={},reference={},b_phase={},b_cost={})
    options = plan["outside"].get("options",[])
    references(e,"B1",plan["rows"],plan["orders"]["PEAK"],mask,out)
    references(e,"B2",options,list(range(len(options))),mask,out)
    all_rows = plan["rows"]+options
    present = any(w["reason"] not in ("long_band","dense","no_embed") for w in all_rows)
    absent = any(w["reason"]=="no_embed" for w in all_rows)
    require(not (present and absent), "mixed embedding status")
    for z in out["availability"].values():
        z.update(embed=int(present), missing=int(absent), unobservable=int(not (present or absent)),
                 views=len(e.st) if present else 0)
    out["b_audit"] = {("fixed","PEAK"):dict(
        checked=1, points=len(y), boxes=len(plan["rows"]), p0_checked=len(plan["rows"]),
        d0_checked=len(d0), small_windows_checked=len(old), ctx_checked=int(bool(plan["outside"])),
        **{f"ctx{k}_windows":out["outside"]["K"+str(k),"CTX"]["windows"] for k in (1,3,5)},
        **{f"ctx{k}_marks":out["outside"]["K"+str(k),"CTX"]["sent"] for k in (1,3,5)})}
    return out
