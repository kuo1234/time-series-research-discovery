"""REL2 real-only historical exporter. Run from the new private workspace."""
from collections import Counter, defaultdict
from itertools import combinations, product
from pathlib import Path
import csv, gzip, json, os, sys
import numpy as np
import pandas as pd
from legacy import load, digest, pick, score, events, band
from blind import protected
from visual import point_status
from protocol import relation
from prepare import verify

assert __debug__ and os.nice(0)==19 and os.environ["CUDA_VISIBLE_DEVICES"]==""
old,local,base,truth,history=map(Path,sys.argv[1:])
dev=old/"dev/private"
out=Path("public")
tables=defaultdict(list)
roster={r["key"]:r["source"] for r in csv.DictReader((old/"private/cpu/roster.csv").open()) if r["split"]=="u"}
sources=sorted(set(roster.values()))
lookup={k:(f"F{i:03}",f"S{sources.index(roster[k]):02}") for i,k in enumerate(sorted(roster))}
devsrc={r["file_id"]:r["source_id"] for r in csv.DictReader((old/"dev/public/files.csv").open())}
real=load(old/"private/h.json","02551b5b29312ebbaf6002222fb73293042a710fec0eeef42f8c7c0751c64300")
prior=load(old/"private/h_audit.json","513f6a17b3bafc8711db8f3865789cfbf59fdb3d4fcd2bd03f5c0b97047ea48c")
for name,h in json.loads((old/"public/freeze.json").read_text())["historical_queue_and_receipts"].items():
    assert digest(history/name)==h
pins={"H":("169831fa449a30b2b98d0ebf31f6408c312186938bc05023db62b865735e63fa","9784fd8db61f6c29e4afa09545df5864ca249f28cb662bdd8eb869bd1c28f3fc"),
      "DEV1":("5b76777792cb476f0f551f7563fd58315f1ad52866c225f5dedcad504920963c","f644c5299f4eeecccca804f8e4c59da3843c22849ec5f185ac8ba5b13215a055")}

def emit(table,**kw):
    tables[table].append(dict(stage=stage,panel=sm+"_0.1",file_id=fid,source_id=sid,**kw))

def cert(i,x):
    h=arms[ref][i]
    p=parents[i][2]
    return all(j<=p<j+61 or j<=x<j+61 for j in range(max(0,h-60),min(h,len(ids)-61)+1))

def record(name,marks,reference,prior_score=None):
    c,h,g=score(ids,lens,parents,marks)
    _,a,b=score(ids,lens,parents,reference)
    primary={ids[p] for _,_,p in parents}-{0}
    assert h==primary|({ids[x] for x in reversed(list(marks.values()))}-{0})
    assert g=={(i,ids[x]) for i,(_,_,p) in enumerate(parents) for x in (p,marks.get(i,p)) if lens[ids[x]]>60}
    if prior_score:
        assert sorted(h)==prior_score["hit"] and sorted(g)==list(map(tuple,prior_score["long_edges"]))
        assert all(c[t]==v for t,v in prior_score["counts"].items())
    assert name=="P0" or len(marks)==len(reference)
    emit("counts",arm=name,k=len(reference),**{t:c[t] for t in "extra single two60 long new normal repeat repair second".split()})
    proposed=arms.get(name.removesuffix("_L61"),marks)
    if name=="MICRO2_L61": proposed=arms["true_001"]
    if name=="REAL3_micro_L61": proposed=real_marks
    emit("guard",arm=name,missing_primary=len(primary-h),changed_alarms=0,lost_long=sum(lens[e]>60 for e in a-h),
         lost_edges=len(b-g),pairs=";".join(f"B{i}:E{e}" for i,e in sorted(b-g)) or "NA",
         moved=sum(reference.get(i)!=x for i,x in marks.items()),rollback=sum(marks.get(i)!=x for i,x in proposed.items()),
         duplicate_primary=c["repeat_primary"],duplicate_extra=c["repeat_extra"])
    for mode,es,m in [("gain",h-a,marks),("loss",a-h,reference)]:
        for e in sorted(es):
            i=min(i for i,x in m.items() if ids[x]==e)
            emit("losses",arm=name,change=mode,event_id=f"E{e}",kind=band(lens[e]),parent_id=f"B{i}",
                 role="second" if ids[parents[i][2]] else "repair")

def history_bounds():
    gap=r["gap"]
    h=arms["HEIGHT"]
    primary={ids[p] for _,_,p in parents}-{0}
    required={i:ids[x] for i,x in h.items() if lens[ids[x]]>60 and ids[x]!=ids[parents[i][2]]}
    variants={i:sorted({v[i] for v in arms.values() if i in v}) for i in h}
    choices={}
    for i,xs in variants.items():
        choices[i]=[]
        for j,x in enumerate(xs):
            e=ids[x]
            good=i not in required or e==required[i]
            if good: choices[i].append(x)
            emit("matching",arm="F",parent_id=f"B{i}",position=f"V{j}",event_id=f"E{e}" if e else "BG",
                 kind=band(lens[e]) if e else "BG",primary=int(e in primary),height=int(x==h[i]),
                 locked=int(i in required),allowed=int(good),cert=int(cert(i,x)))
    # Enumerate complete frame choices independently, including empty budgets.
    feasible=[]
    for xs in product(*choices.values()):
        hit=primary|({ids[x] for x in xs}-{0})
        safe=all(cert(i,x) for i,x in zip(choices,xs))
        feasible.append((hit,safe,xs))
    targets=set(gap["add"])
    short={e for e in r["scores"]["HEIGHT"]["hit"] if lens[e]<=60}
    for name,b in gap["bounds"].items():
        lock=set(b["locked"])
        goal=set(b["targets"])
        options=[(len(hit&goal),xs) for hit,safe,xs in feasible if lock<=hit and (safe or not name.endswith("cert"))]
        assert bool(options)==(b["status"]=="optimal")
        if options:
            assert max(options)[0]==len(b["achieved"])
            check={int(i):x for i,x in b["witness"].items()}
            assert set(check)==set(h) and all(x in choices[i] and (not name.endswith("cert") or cert(i,x)) for i,x in check.items())
            hit=primary|{ids[x] for x in check.values()}
            assert lock<=hit and goal&hit==set(b["achieved"])
        export_bound(name,lock,goal,options,variants)
    for strict in [False,True]:
        for safe in [False,True]:
            lock=short if strict else set()
            opts=[(len(hit&targets),xs) for hit,ok,xs in feasible if lock<=hit and (ok or not safe)]
            export_bound("all35_"+("strict" if strict else "long")+("_cert" if safe else "_actual"),lock,targets,opts,variants)
    if not targets: return
    with gzip.open(local/"private"/(key+".json.gz")) as f: evidence=json.load(f)["evidence"]
    with np.load(base/"private"/(key+".npz")) as z: d=z["M2_NONE"]
    for e in sorted(targets):
        i,=[i for i,x in arms["ADD1"].items() if ids[x]==e]
        x=arms["ADD1"][i]
        t,=[v for v in evidence if v["micro"]==x]
        assert t["asked"] and t["valid"]
        start=t["start"]
        l,z,p=parents[i]
        pts=[start+int(np.argmax(d[start:start+5])),start+2,2*(start+2)-x]
        reasons=[n+("_P0" if u==p else "_outside") for n,u in zip(["high","center","mirror"],pts) if u==p or not l<=u<z]
        assert bool(reasons)==(i not in arms["EXTRA_MICRO"])
        emit("gap",arm="ADD1",parent_id=f"B{i}",event_id=f"E{e}",original20=int(e in gap["micro"]),
             common=int(i in arms["EXTRA_MICRO"]),reason=";".join(reasons) or "eligible",cert=int(cert(i,x)),
             conflict=f"E{ids[h[i]]}" if ids[h[i]] else "BG",**{a:int(e in v["hit"]) for a,v in r["scores"].items()})

def export_bound(name,lock,goal,opts,variants):
    best,xs=max(opts) if opts else ("NA",[])
    emit("bounds",arm=name,k=len(variants),status="optimal" if opts else "infeasible",upper=best,
         targets=len(goal),locked_ids=";".join(f"E{e}" for e in sorted(lock-set(r["scores"]["P0"]["hit"]))) or "NA",
         target_ids=";".join(f"E{e}" for e in sorted(goal)) or "NA",
         witness=";".join(f"B{i}:V{variants[i].index(x)}" for i,x in zip(variants,xs)) or "NA")

def dev_cases():
    from score_u import smooth,readout
    doc=devpred[sm][key]
    plan=doc["plan"]
    with np.load(dev/(sm+key+".npz")) as z: d=z["d"]
    assert [list(b) for b in readout(smooth(d,sm),d,(),sm,{})["0.1"]]==parents
    verify(d,sm,parents,case["hashes"])
    for a,fields in r["factorial"].items():
        for field,v in fields.items():
            emit("factorial",arm=a,measure=field,**{n:u if not isinstance(u,list) else ";".join(map(str,u)) for n,u in v.items()})
        accepted=[]
        for rank,t in enumerate(plan["pool"],1):
            i=t["i"];v=doc["votes"][str(i)]
            j,ok=pick(t,v[a]);pair=v[a]
            if ok: accepted.append(i)
            emit("allocation",arm=a,parent_id=f"B{i}",rank=rank,accepted=int(ok),tie=int(pair is not None and pair[0]==pair[1]),
                 selected=int(i in arms[a+"_111"]),base=t["base"],choice=j,sham_ok=int(t["sham_ok"]))
        chosen={i:arms[a+"_111"][i] for i in accepted[:plan["k"]]}
        prefix={t["i"]:arms[ref][t["i"]] for t in plan["pool"][:len(chosen)]}
        record(a+"_REFUSE",chosen,prefix)
        record(a+"_PREFIX",prefix,prefix)
    for t in plan["pool"]:
        i=t["i"]
        for j,start in enumerate(t["starts"]):
            values=answers[sm][key,i,"micro"+str(j)]
            offset,status=point_status(values)
            assert offset==doc["votes"][str(i)]["offset"][j]
            for order,(text,perm) in enumerate(values):
                decoded=perm["ABCDE".index(text)] if text in list("ABCDE") else "abstain"
                emit("localization",arm="MICRO",parent_id=f"B{i}",grid=j,view=order,decoded=decoded,
                     high=t["hi"][j]-start,status=status,final=offset if offset is not None else t["hi"][j]-start,
                     available=len(set(ids[start:start+5])-{0}))
        for a in ["plain","true","sham"]:
            pairs=[relation(text,perm) for text,perm in answers[sm][key,i,a]]
            assert (list(pairs[0]) if pairs[0]==pairs[1] else None)==doc["votes"][str(i)][a]
            for view,pair in enumerate(pairs):
                priority={"NEW":2,"FIX":1}
                emit("relations",arm=a,parent_id=f"B{i}",view=view,agree=int(pairs[0]==pairs[1]),
                     equal_priority=int(priority.get(pair[0],0)==priority.get(pair[1],0)))

def real3():
    global real_marks
    rec=real[key]
    assert rec["fresh"]["parents"]==parents
    grids={int(i):g for i,g in rec["grids"].items()}
    arm={a:{int(i):x for i,x in m.items()} for a,m in rec["arms"].items()}
    old=arm["first_peak"]
    real_marks=arm["first_micro"]
    arm["mirror"]={i:2*(g[0]+2)-arm["first_micro"][i] for i,g in grids.items()}
    arm["micro_L61"]=protected(len(ids),parents,old,arm["first_micro"])
    for name,v in arm.items():
        record("REAL3_"+name,v,old)
    pool=rec["fresh"]["pool"]; k=rec["fresh"]["k"]
    reference={t["i"]:t["hi"][t["base"]] for t in pool[:k]}
    primary={ids[p] for _,_,p in parents}|{0}
    for name,rows in [("fresh_chosen",pool[:k]),("fresh_fixed",pool[:k]),("fresh_pool",pool)]:
        opts={}
        for t in rows:
            i=t["i"];p=parents[i][2]
            gs=[t["starts"][t["base"]]] if name=="fresh_chosen" else t["starts"]
            opts[i]={ids[x] for s in gs for x in range(s,s+5)}
            for e in sorted(opts[i]-primary):
                emit("matching",arm=name,parent_id=f"B{i}",event_id=f"E{e}",kind=band(lens[e]))
        forced={i:ids[x] for i,x in reference.items() if lens[ids[x]]>60 and ids[x]!=ids[parents[i][2]]}
        best=-1
        for group in combinations(opts,k):
            if not forced.keys()<=set(group): continue
            for es in product(*(opts[i] if i not in forced else {forced[i]} for i in group)):
                value=sum(lens[e]<=60 for e in set(es)-primary)
                if value>best:
                    best=value
                    witness=";".join(f"B{i}:E{e}" for i,e in zip(group,es)) or "NA"
        if name!="fresh_chosen":assert prior["files"][key]["detail"][name]["protected"]["new_short"]==best
        emit("supply",arm=name,k=k,pool=len(opts),protected_short=best,witness=witness)

answers={}
devpred={}
for sm in ["Bi","CAP240"]:
    devpred[sm]=json.loads((dev/(sm+".pred")).read_text())["files"]
    replies={v["request"]:v for v in json.loads((dev/(sm+".answers")).read_text())}
    answers[sm]=defaultdict(list)
    for t in json.loads((dev/sm/"queue.json").read_text())["queue"]:
        req=t["request"];v=replies[req]
        assert digest(dev/"receipts"/(req+".raw"))==v["sha"]
        answers[sm][t["key"],t["i"],t["arm"]].append((v["answer"],t["order"]))
for stage,(pp,sp) in pins.items():
    tag=stage.lower()
    pred=load(Path("private")/(tag+".pred"),pp)
    scored=load(Path("private")/(tag+".score"),sp)
    assert scored["prediction"]==pp
    for case,r in zip(pred["cases"],scored["cases"],strict=True):
        key,sm=case["key"],case["mode"]
        assert (key,sm)==(r["key"],r["mode"])
        fid,sid=lookup[key] if stage=="H" else (key,devsrc[key])
        y=np.load((truth if stage=="H" else dev)/(key+".npy"))
        ids,lens=events(y)
        parents=case["parents"]
        arms={a:{int(i):x for i,x in v.items()} for a,v in case["arms"].items()}
        ref="HEIGHT" if stage=="H" else "true_000"
        n=Counter(map(band,lens.values()))
        emit("files",group_id=fid,k=len(arms[ref]),boxes=len(parents),pool=len(arms["EXTRA_MICRO"]) if stage=="H" else len(case["plan"]["pool"]),
             single=n["single"],two60=n["two60"],long=n["long"],exposed=1,baseline_differences=0,
             empty=sum(not any(ids[l:z]) for l,z,p in parents),normal_alarm=sum(ids[l:z].count(0) for l,z,p in parents))
        for a,v in r["scores"].items():
            record(a,arms.get(a,{}),arms[v.get("reference",ref)],v)
        if stage=="DEV1":dev_cases()
        else:
            history_bounds()
            if sm=="Bi" and key in real:real3()
for table,rows in tables.items():
    frame=pd.DataFrame(rows)
    frame.to_csv(out/(table+".csv"),index=False,na_rep="NA")
    if table=="bounds":print(frame.groupby(["panel","arm"]).upper.apply(lambda x:sum(v for v in x if v!="NA")))
    if table=="gap":print(frame.groupby(["panel","reason"]).size())
    if table=="counts":
        print(frame[frame.arm.str.startswith("REAL3_")].groupby("arm").sum(numeric_only=True).to_string())
