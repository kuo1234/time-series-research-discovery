"""Host-only helpers after opening. Supply the original Events, never write event sets publicly."""
import numpy as np
from rank17 import need, NEW
from attest17 import trace, ceiling

BASE = ("J14","R_IN","R_OUT","R15","R_TAPER","R_ALL")
EXT = ("J14","R_FLOOR","L8","L30","L60","R16")
LOC = ("CTX","B16","CTX_C16","B16_C16","C17","C17_SHIFT","C17_TOKEN")


def rank_audit(y,curves,vus):
    """Private file-level ledgers. Full roster includes the negative controls for audit only."""
    need(len(curves)==24 and set(vus)==set(curves),"roster")
    led = {k:trace(y,curves["M2"],v) for k,v in curves.items()}
    for r in led["A17"].values():
        need(all(r[f]["guard"] for f in ("contact","smooth","raw")),"A17")
    union = tuple(dict.fromkeys(("M2",)+BASE+EXT))
    pools = dict(old=("M2",)+BASE, new=("M2",)+EXT, union=union,
                 extended=union+tuple(k for k in NEW if k!="R17_SHIFT"))
    fixed = {a:{key:row for key,row in logs.items() if key.endswith("/0.1")}
             for a,logs in led.items()}
    need(all(len(rows)==2 for rows in fixed.values()),"fixed protocol")
    scores = {mode:{name:ceiling(vus,logs,pool) for name,pool in pools.items()}
              for mode,logs in (("fixed",fixed),("fixed_points",led))}
    for mode,table in scores.items():
        check_pools(table)
    for name in pools:
        for level,strict in scores["fixed_points"][name].items():
            weak=scores["fixed"][name][level]
            need(weak["score"]>=strict["score"] and weak["eligible"]>=strict["eligible"],
                 "non-nested budgets")
    return led,scores


def check_pools(scores):
    for table in scores.values():
        seq = [r["score"] for r in table.values()]
        counts = [r["eligible"] for r in table.values()]
        for values in (seq,counts):
            need(all(a>=b for a,b in zip(values,values[1:])),"non-nested levels")
    for level in scores["old"]:
        a,b,c,d = (scores[k][level]["score"] for k in ("old","new","union","extended"))
        need(d>=c>=max(a,b),"non-nested pools")


def opportunity(e,ref):
    """Exact maximum EXTRA singles for one same-window swap, under geometric constraints.
    Consider every unseen singleton. A single swap cannot add two; keeping all old hits
    requires the displaced mark to be normal, redundant or an already credited event.
    """
    marks=sorted(ref["marks"])
    before=e.hit(marks)-e.seen
    available=e.targets-set(marks)
    best={"geometry":0,"keep_long":0,"keep_all":0,"keep_all_from_normal":0}
    for l in ref["starts"]:
        group=[p for p in marks if l<=p<l+61]
        offers=available.intersection(range(l,l+61))
        for drop in group[1:-1]:
            other=[p for p in marks if p!=drop]
            if not any(all(abs(p-q)>=3 for q in other) for p in offers):
                continue
            lost=before-e.hit(other)
            if any(e.size[t]==1 for t in lost):
                continue
            best["geometry"]=1
            if not any(e.size[t]>=61 for t in lost):
                best["keep_long"]=1
            if not lost:
                best["keep_all"]=1
                if not e.y[drop]:
                    best["keep_all_from_normal"]=1
    return best


def outside_audit(e,old,new):
    """Pass Events(y,boxes,first,d0), old meta['outside']['output'], new meta['outside']."""
    rows,limits={},{}
    for k in (1,3,5):
        ref=old.get(f"CTX/{k}",dict(starts=[],marks=[]))
        limits[k]=opportunity(e,ref)
        for name in LOC:
            key=f"{name}/{k}"
            if name.startswith("C17"):
                spec=new[key]
                need(spec["starts"]==ref["starts"],"window drift")
                step=spec["step"]
                pts=list(ref["marks"])
                if step is not None:
                    pts[pts.index(step["drop"])]=step["add"]
                need(pts==spec["marks"],"unpaid swap")
                for start in ref["starts"]:
                    group=lambda s:sorted(p for p in s["marks"] if start<=p<start+61)
                    a,b=group(ref),group(spec)
                    need(len(a)==len(b) and (not a or {a[0],a[-1]}<=set(b)),"moved anchors")
            else:
                need(key in old or not old,"missing legacy arm")
                spec=old.get(key,dict(starts=[],marks=[]))
            row=e.measure(spec)
            need(row["paid"]==5*len(ref["starts"])==row["normal"]+row["new"]+row["repeat_global"],"cost")
            row.update(unserved=int(not spec["starts"]),partial=int(len(spec["starts"])<k))
            for lab,points in (("",lambda s:s["marks"]),
                               ("visible_",lambda s:[p for l in s["starts"] for p in range(l,l+61)])):
                got,was=[e.hit(points(s))-e.seen for s in (spec,ref)]
                row.update(e.types(got-was,lab+"gain_"))
                row.update(e.types(was-got,lab+"lost_"))
            for tag,eligible in (("shared_windows",e.targets),("shared_exact",e.targets.intersection(spec["marks"]))):
                row[tag]=sum(len(eligible.intersection(range(l,l+61)))>=2 for l in spec["starts"])
            if name.startswith("C17"):
                need(not row["lost_long"],"lost long")
                net=row["gain_single"]-row["lost_single"]
                need(net<=limits[k]["keep_long"],"above swap ceiling")
                if not row["lost_short"]:
                    need(net<=limits[k]["keep_all"],"above protected ceiling")
            rows[key]=row
    return rows,limits
