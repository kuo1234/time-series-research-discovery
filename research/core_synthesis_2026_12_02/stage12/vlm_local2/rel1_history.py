"""REL1 H: private historical scoring, no new images or model calls."""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path
from statistics import NormalDist
import csv
import gzip
import json
import os
import sys

import numpy as np
import pandas as pd
from metrics import band, capacity, protected_short, score
from protocol import best, digest, load, supply

assert __debug__ and os.nice(0) == 19 and os.environ["CUDA_VISIBLE_DEVICES"] == ""
root, base, truth, history, work = map(Path, sys.argv[1:])
cpu = work/"private/cpu"
out = work/"public"
tables = defaultdict(list)
plan = load(work/"private/h.json","02551b5b29312ebbaf6002222fb73293042a710fec0eeef42f8c7c0751c64300")
audit = load(work/"private/h_audit.json","513f6a17b3bafc8711db8f3865789cfbf59fdb3d4fcd2bd03f5c0b97047ea48c")
roster = {r["key"]:r for r in csv.DictReader((cpu/"roster.csv").open()) if r["split"]=="u"}
sample = {r["key"]:r for r in load(root/"real3-v1/selection.json","008e38ba9e049e83ddb4006c1fdae85edaac9290d2dafa3c069cba5b59e70019")}
assert sample.keys()==plan.keys() and set(plan)<=roster.keys() and len(roster)==350
files = load(root/"public/pred_seal.json","688201e1e080cc9f9b2168a89241ce982dee95428bf09298b85a9cf670e2bfda")["files"]
basefiles = load(base/"out/pred_seal.json","447127dea5180f1942bb14d5b16a4e731c0d6d5169d9fe3a5a2355cabfa0955a")["files"]
assert digest(base/"out/roster.csv")=="079af8f9d3cc85c5c96bbc619d41dc083a1f84cea5392f69a20a0e5fea13cd58"
labels = {r["key"]:r["label_sha256"] for r in csv.DictReader((base/"out/roster.csv").open())}
fid = {k:f"F{i:03}" for i,k in enumerate(sorted(roster))}
sources = sorted({r["source"] for r in roster.values()})
sid = {k:f"S{sources.index(r['source']):02}" for k,r in roster.items()}


def emit(name,k,panel,/,**fields):
    tables[name].append(dict(stage="H",panel=panel,file_id=fid[k],source_id=sid[k],**fields))


def hashed(x, dtype="<i8"):
    a = np.ascontiguousarray(x,dtype=dtype)
    return sha256(f"{a.shape}|{a.dtype.str}|".encode()+a.tobytes()).hexdigest()


def check_baseline(rec,d,sm):
    n = max(1,len(d)//100)
    if sm=="CAP240":
        n = min(n,240)
    def avg(x):
        return pd.Series(x).ewm(span=n).mean().to_numpy()
    h = (avg(d)+avg(d[::-1])[::-1])/2
    mask = h > h.mean()+NormalDist().inv_cdf(.9)*h.std()
    edges = np.flatnonzero(np.diff(np.r_[0,mask,0])).reshape(-1,2)
    peaks = [int(l+np.argmax(d[l:r])) for l,r in edges]
    parents = [b["b"] for b in rec["parents"]]
    assert parents == [[int(l),int(r),p] for (l,r),p in zip(edges,peaks)]
    for name,value in dict(d_hash=hashed(d,"<f8"),H_hash=hashed(h,"<f8"),mask_hash=hashed(mask,"?"),
                           interval_hash=hashed(edges),p0_hash=hashed(peaks)).items():
        assert value == rec["hashes"][name], name
    return parents


def compare_arms(k,panel,parents,ids,lengths,arms,reference):
    budget = len(arms[reference])
    basecount, primary, pguard = score(ids,lengths,parents,{})
    _, old, guard = score(ids,lengths,parents,arms[reference])
    n = Counter(band(v) for v in lengths.values())
    assert all(set(v)==set(arms[reference]) for v in arms.values()) or panel=="REAL3_rank"
    emit("files",k,panel,group_id=fid[k],exposed=1,boxes=len(parents),k=budget,
         pool=len(plan[k]["fresh"]["pool"]) if panel in ("REAL3_178","REAL3_rank") else budget,
         p0_single=basecount["single"],p0_two60=basecount["two60"],p0_long=basecount["long"],
         covered=len({e for l,r,p in parents for e in ids[l:r]}-{0}),u279=roster[k]["u279"],
         single=n["single"],two60=n["two60"],long=n["long"],raw_ok=1,smooth_ok=1,mask_ok=1,boxes_ok=1,p0_ok=1)
    for name,marks in {"P0":{},**arms}.items():
        c, hits, edges = score(ids,lengths,parents,marks)
        direct={ids[p] for _,_,p in parents}-{0}
        points=[ids[x] for x in marks.values()]
        assert hits==direct|set(points)-{0}
        assert c["normal"]==points.count(0) and c["repeat"]==len(points)-points.count(0)-len(hits-direct)
        assert edges=={(i,ids[x]) for i,(_,_,p) in enumerate(parents)
                       for x in (p,marks.get(i,p)) if lengths[ids[x]]>60}
        assert primary<=hits and pguard<=edges and (name=="P0" or len(marks)==budget)
        emit("counts",k,panel,arm=name,k=budget,**{x:c[x] for x in "extra single two60 long new normal repeat repair second".split()})
        emit("guard",k,panel,arm=name,reference=reference,missing_primary=0,changed_alarms=0,violations=0,
             lost_parent_long=len(guard-edges),lost_long=sum(lengths[e]>60 for e in old-hits))
        for how,changes in [("gain",hits-old),("loss",old-hits)]:
            for e in sorted(changes):
                pts = marks if how=="gain" else arms[reference]
                i = min(i for i,x in pts.items() if ids[x]==e)
                emit("losses",k,panel,arm=name,reference=reference,change=how,event_id=f"E{e}",kind=band(lengths[e]),
                     role="second" if ids[parents[i][2]] else "repair")
        if panel=="REAL3_73" and name!="P0":
            prior = audit["files"][k]["detail"][name]
            assert c == Counter(prior["summary"]) and hits == set(prior["hits"])
    return basecount


def bound(k,panel,parents,ids,lengths,grids,ref):
    limit = len(ref)
    upper, edges = capacity(ids,lengths,parents,grids,limit)
    protected = protected_short(ids,lengths,parents,grids,ref)
    assert protected["status"]=="optimal"
    _,p0,g0 = score(ids,lengths,parents,{})
    _,rh,rg = score(ids,lengths,parents,ref)
    mandatory = dict(rg-g0)
    options = {i:{ids[x] for a in gs for x in range(a,a+5)} for i,gs in grids.items()}
    # Independent exhaustive search over distinct event choices, including normal.
    maximum = -1
    for group in combinations(options,limit):
        if not mandatory.keys() <= set(group):
            continue
        choices = [options[i] if i not in mandatory else options[i]&{mandatory[i]} for i in group]
        for es in product(*choices):
            maximum = max(maximum,sum(lengths[e]<=60 for e in set(es)-p0-{0}))
    assert maximum==protected["new_short"]
    if panel in audit["files"][k]["detail"]:
        old = audit["files"][k]["detail"][panel]
        assert old["upper"]==upper and old["protected"]["new_short"]==maximum
    for i,es in edges.items():
        for e in sorted(es):
            emit("matching",k,panel,parent_id=f"B{i}",event_id=f"E{e}",kind=band(lengths[e]),mandatory=int(mandatory.get(i)==e))
    emit("supply",k,panel,k=limit,pool=len(grids),reference_new_short=sum(lengths[e]<=60 for e in rh-p0),
         max_single=upper["single"],max_two60=upper["two60"],max_short=upper["short"],max_long=upper["long"],
         max_all=upper["all"],forced=len(mandatory),protected_short=maximum,status="optimal")


def real(k,parents,ids,lengths,d):
    rec = plan[k]
    fresh = rec["fresh"]
    assert fresh==supply(d,parents)
    old = {int(i):gs for i,gs in rec["grids"].items()}
    arms = {name:{int(i):x for i,x in pts.items()} for name,pts in rec["arms"].items()}
    compare_arms(k,"REAL3_73",parents,ids,lengths,arms,"first_peak")
    for name,grids in [("old_first",{i:gs[:1] for i,gs in old.items()}),("old_all",old)]:
        bound(k,name,parents,ids,lengths,grids,arms["first_peak"])
    pool = fresh["pool"]
    limit = fresh["k"]
    for i,why in fresh["skipped"].items():
        emit("eligibility",k,"fresh_pool",parent_id="B"+i,reason=why,units=1)
    for row in audit["files"][k]["stages"]:
        for cause,n in Counter(row["cells"].values()).items():
            emit("eligibility",k,"W60_cells",parent_id="B"+str(row["i"]),reason=cause,units=n)
        emit("eligibility",k,"deepest",parent_id="B"+str(row["i"]),reason=row["deepest"],units=1)
    names = ["HEIGHT_GRID","NEAR","DIVERSE","CENTER"]
    pts = {name:{} for name in names}
    for row in pool[:limit]:
        i = row["i"]
        for name,x in zip(names,[row["hi"][row["base"]],*row["hi"],row["starts"][row["base"]]+2],strict=True):
            pts[name][i] = x
    compare_arms(k,"REAL3_178",parents,ids,lengths,pts,"HEIGHT_GRID")
    ranked = {"HEIGHT_GRID":pts["HEIGHT_GRID"]}
    for name,rows in [("order",sorted(pool,key=lambda v:v["i"])),
                      ("wide",sorted(pool,key=lambda v:parents[v["i"]][0]-parents[v["i"]][1])),
                      ("swap",pool[:limit-1]+pool[limit:limit+1] if len(pool)>limit else pool)]:
        ranked[name]={v["i"]:v["hi"][v["base"]] for v in rows[:limit]}
    compare_arms(k,"REAL3_rank",parents,ids,lengths,ranked,"HEIGHT_GRID")
    outcomes=[]
    for group in combinations(pool,limit):
        c,_,_=score(ids,lengths,parents,{v["i"]:v["hi"][v["base"]] for v in group})
        outcomes.append([c["single"]+c["two60"],c["long"],c["normal"],c["repeat"]])
    emit("allocation",k,"REAL3_rank",arm="uniform",choices=len(outcomes),
         **dict(zip(["short","long","normal","repeat"],np.mean(outcomes,axis=0))))
    bound(k,"fresh_chosen",parents,ids,lengths,{v["i"]:[v["starts"][v["base"]]] for v in pool[:limit]},pts["HEIGHT_GRID"])
    for name,rows in [("fresh_fixed",pool[:limit]),("fresh_pool",pool)]:
        grids = {v["i"]:v["starts"] for v in rows}
        bound(k,name,parents,ids,lengths,grids,pts["HEIGHT_GRID"])
    # A fixed common-parent comparison. Equal one-grid views and one point per parent.
    common = {v["i"]:v for v in pool if v["i"] in old}
    selections = {name:{} for name in ("first","far","near","diverse","high")}
    for i,v in common.items():
        p = parents[i][2]
        gs = [old[i][0],max(old[i],key=lambda a:abs(a+2-p)),*v["starts"],v["starts"][v["base"]]]
        for name,g in zip(selections,gs,strict=True):
            selections[name][i] = best(d,g)
    compare_arms(k,"REAL3_common",parents,ids,lengths,selections,"first")
    controls={name:{} for name in ("first","highest","outside","coarse_unasked")}
    for i,v in common.items():
        l,r,p=parents[i]
        gs=set(range(l+(-l)%5,r-4,5))|{p-5,p+1}
        gs=sorted(x for x in gs if max(l,4)<=x and x+5<=min(r,len(d)-4) and not x<=p<x+5)
        outside=[x for x in gs if (x+2)//60!=p//60]
        unseen=[x for x in gs if f"60/{(x+2)//60}" not in rec["why"]
                and any(rec["why"].get(f"{w}/{(x+2)//w}")=="asked" for w in [240,960])]
        if outside and unseen:
            controls["first"][i]=selections["first"][i]
            for arm,options in [("highest",gs),("outside",outside),("coarse_unasked",unseen)]:
                controls[arm][i]=max((best(d,g) for g in options),key=lambda x:d[x])
    compare_arms(k,"REAL3_strict",parents,ids,lengths,controls,"first")
    two = {"first_two":{}, "fresh_two":{}}
    for i,v in common.items():
        if len(old[i])>=2:
            for arm,gs in zip(two,[old[i][:2],v["starts"]]):
                two[arm][i]=max((best(d,g) for g in gs),key=lambda x:d[x])
    compare_arms(k,"REAL3_two",parents,ids,lengths,two,"first_two")
    for i,(l,r,p) in enumerate(parents):
        events=set(ids[l:r])-{0}
        role=("empty" if not events else "repair" if not ids[p] else "multiple" if len(events)>1 else "same")
        emit("localization",k,"REAL3_73",parent_id=f"B{i}",role=role,events=len(events),
             legal=len(old.get(i,[])),selected=int(i in old),fresh=int(i in pts["HEIGHT_GRID"]),
             first_hit=int(str(i) in rec["arms"]["first_micro"] and ids[arms["first_micro"][i]]!=0),
             high_hit=int(i in old and ids[arms["first_peak"][i]]!=0))


def ledger():
    from core import row_reading
    trace=defaultdict(dict)
    for stage in ["q1","retry","center","first","micro"]:
        folder=history/stage
        rows=list(map(json.loads,(folder/"answers.jsonl").open()))
        replies={r["body"]:r for r in rows}
        assert len(rows)==len(replies) and all((r["http"],r["finish"],r["attempts"])==(200,"stop",1) for r in rows)
        answers={b:r["answer"] for b,r in replies.items()}
        seen={}
        cost=defaultdict(Counter)
        for j,q in enumerate(map(json.loads,(folder/"queue.jsonl").open())):
            k=q["key"]
            views=q["views"]
            cost[k]["items"]+=1
            if not views:
                continue
            assert len(views)==2
            a,b=[answers[v["body"]] for v in views]
            if stage=="micro":
                letters=list("ABCDE")
                if a in letters and b in letters:
                    status="agree" if letters.index(a)==(letters.index(b)+2)%5 else "split"
                else:
                    status="multiple" if "MULTIPLE" in (a,b) else "uncertain"
            elif stage=="first":
                status="agree" if a==b else "split"
            else:
                status=row_reading(views,answers)
            if q["W"]==60:
                trace[k,q["j"]][stage]=status
            for order,v in enumerate(views):
                h=v["body"]
                r=replies[h]
                reuse=h in seen
                idx=seen.setdefault(h,len(seen))
                c=cost[k]
                c["views"]+=1
                if not reuse:
                    c["success"]+=1
                    c["tokens"]+=r["prompt_tokens"]+r["completion_tokens"]
                    c["seconds"]+=r["seconds"]
                emit("receipts",k,"U350",arm=stage,pair_id=f"{stage}-{j}",request_id=f"{stage}-{idx}",
                     order=order,status=200,finish="stop",decode=status,cache=int(reuse),retries=0,
                     fallback=int(status!="agree") if stage=="micro" else "NA")
        assert seen.keys()==replies.keys()
        for k in roster:
            c=cost[k]
            emit("cost",k,"U350",arm=stage,items=c["items"],views=c["views"],success=c["success"],
                 tokens=c["tokens"],service_s=c["seconds"],failed=0,new_requests=0,new_gpu_s=0,new_visible=0)
    for k,f in audit["files"].items():
        for row in f["stages"]:
            for j,reason in row["cells"].items():
                q=trace[k,int(j)]
                assert ("q1" in q)==(reason=="asked")
                if q:
                    verdict=q.get("retry",q["q1"])
                    if verdict!="D":
                        reason="initial_"+verdict
                    elif q.get("center")!="D":
                        reason="center_"+q.get("center","absent")
                    elif "first" not in q:
                        reason="first_absent"
                    elif "micro" not in q:
                        reason="first_split" if q["first"]=="split" else "micro_absent_unknown"
                    else:
                        reason="micro_"+q["micro"]
                emit("eligibility",k,"W60_join",parent_id="B"+str(row["i"]),reason=reason,units=1)


def run():
    ledger()
    trans = pd.read_csv(cpu/"transitions.csv.gz",dtype={"alpha":str})
    trans = trans[trans.key.isin(roster) & (trans.alpha=="0.1")].groupby(["key","smooth"])
    rows = pd.read_csv(cpu/"extras.csv.gz",dtype={"alpha":str})
    rows = rows[rows.key.isin(roster) & (rows.alpha=="0.1")].set_index(["key","smooth","arm"]).sort_index()
    for k in sorted(roster):
        path = root/"private"/(k+".json.gz")
        assert digest(path)==files[k]
        with gzip.open(path) as stream:
            rec = json.load(stream)
        path = base/"private"/(k+".npz")
        assert digest(path)==basefiles[k]
        with np.load(path) as src:
            d = src["M2_NONE"]
        y = np.load(truth/(k+".npy")).astype(np.int8)
        assert len(d)==len(y) and sha256(y.tobytes()).hexdigest()==labels[k]
        ids = (np.cumsum(np.diff(np.r_[0,y])==1)*y).tolist()
        lengths = Counter(ids)
        lengths.pop(0,None)
        for sm in ("Bi","CAP240"):
            original, = [r for r in rec["records"] if r["smooth"]==sm and r["alpha"]=="0.1"]
            parents = check_baseline(original,d,sm)
            if k in plan and sm=="Bi":
                real(k,parents,ids,lengths,d)
            for panel,names in [("ADD1",["HEIGHT","ADD1"]),("GRID",["EXTRA_SEC_MAX","EXTRA_MICRO","EXTRA_CENTER","EXTRA_MIRROR"])]:
                arms = {a:{i:x for i,par in enumerate(original["parents"]) for x in par["extras"][a]} for a in names}
                compare_arms(k,"U350_"+sm+"_"+panel,parents,ids,lengths,arms,names[0])
                for name,marks in arms.items():
                    c,hit,_ = score(ids,lengths,parents,marks)
                    r = rows.loc[k,sm,name]
                    assert (len(marks),c["normal"],c["hits"],c["single"],c["long"]) == (r.n_extra,r.extra_normal,r.distinct_events,r.single_P,r.long_P)
                    if panel=="ADD1":
                        t = trans.get_group((k,sm))
                        assert set(t.loc[t[name]==1,"event"])=={sha256(f"{k}|event|{e-1}".encode()).hexdigest()[:16] for e in hit}
    dense = pd.read_csv(cpu/"dense_pairs.csv.gz",dtype={"alpha":str})
    dense = dense[dense.key.isin(roster) & (dense.smooth=="Bi") & (dense.alpha=="0.1")]
    assert (len(dense),dense.same_parent.sum(),dense.reachable.sum())==(13026,1458,75)
    for name,records in tables.items():
        frame = pd.DataFrame(records)
        frame.to_csv(out/(name+".csv"),index=False)
        if name in ("counts","supply"):
            print(frame.groupby(["panel","arm"] if name=="counts" else "panel").sum(numeric_only=True).to_string())


if __name__=="__main__":
    run()
