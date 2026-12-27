"""Open measured labels only after verifying both DEV predictions."""
import csv, json, os, sys
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
from protocol import digest, load, write
from rel1_dev import utc, DATA, P
from evaluate import run
from metrics import band

assert __debug__ and os.nice(0)==19 and os.environ["CUDA_VISIBLE_DEVICES"]==""
pred=load(P/"predictions.json",sys.argv[1])
q=load(P/"queues.json",pred["queue"])
spec=load(P/"freeze.json",q["freeze"])
assert spec["stage"]=="DEV" and set(pred["pins"])==set(q["pins"])=={"Bi","CAP240"}
chosen=load(P/"selection.json",spec["data_and_split_sha256"])["chosen"]
raw={}
requests=set()
for sm,h in pred["pins"].items():
    doc=load(P/(sm+".pred"),h)
    queue=load(P/sm/"queue.json",q["pins"][sm])
    answers=load(P/(sm+".answers"),doc["receipts"])
    assert doc["queue"]==q["pins"][sm] and doc["files"].keys()==chosen.keys()
    assert {v["request"] for v in answers}=={v["request"] for v in queue["queue"]}
    for v in answers:
        k=v["request"]
        assert digest(P/"receipts"/(k+".raw"))==v["sha"] and v["status"]==200 and v["finish"]=="stop"
        assert raw.setdefault(k,v)==v
assert len(raw)==len(list((P/"receipts").glob("*.attempt")))
write(P/"opened.json",dict(utc=utc(),prediction=sys.argv[1]))
labels={}
for k,r in chosen.items():
    src=DATA/"TSB-AD-M"/r["file"]
    assert digest(src)==r["raw"]
    y=pd.read_csv(src,usecols=["Label"]).Label.to_numpy()
    assert np.isin(y,[0,1]).all()
    path=P/(k+".npy")
    np.save(path,y.astype(np.int8))
    labels[k]=dict(file=path.name,sha256=digest(path))
pin=write(P/"labels.json",labels)
sources=sorted({r["source"] for r in chosen.values()})
out=Path("public")
out.mkdir()
tables={}
def emit(table,**kw):
    tables.setdefault(table,[]).append(dict(stage="DEV",panel=sm+"_0.1",file_id=k,source_id=sid,**kw))

for sm,h in pred["pins"].items():
    result=P/(sm+".score")
    run(P/(sm+".pred"),h,P/"labels.json",pin,result)
    docs=load(P/(sm+".pred"),h)["files"]
    for k,r in json.loads(result.read_text())["files"].items():
        sid="S%d"%sources.index(chosen[k]["source"])
        doc=docs[k]
        plan=doc["plan"]
        y=np.load(P/(k+".npy"))
        ids=y*np.cumsum(np.diff(np.r_[0,y])==1)
        lengths=Counter(ids)
        lengths.pop(0,None)
        n=Counter(map(band,lengths.values()))
        parents=plan["parents"]
        primary={ids[p] for l,z,p in parents}-{0}
        ref=r["scores"]["HEIGHT_GRID"]
        emit("files",group_id=k,exposed="DEV",boxes=len(parents),pool=len(plan["pool"]),k=plan["k"],
             single=n["single"],two60=n["two60"],long=n["long"],sham_all=int(r["sham_all"]),
             covered=len({e for l,z,p in parents for e in ids[l:z]}-{0}),baseline_ok=1)
        for a,v in r["scores"].items():
            marks=doc["arms"].get(a,{})
            points=[ids[x] for x in marks.values()]
            hits=primary|(set(points)-{0})
            c=Counter(v["summary"])
            assert hits==set(v["hits"]) and c["normal"]==points.count(0)
            assert c["extra"]==len(points)==c["normal"]+c["repeat"]+len(hits-primary)
            assert c["new"]==c["second"]+c["repair"]==len(hits-primary)
            guard={(i,ids[x]) for i,(_,_,p) in enumerate(parents) for x in (p,marks.get(str(i),p)) if lengths[ids[x]]>60}
            assert guard==set(map(tuple,v["long_guard"]))
            budget=len(points) if a in ("REFUSE","PREFIX") else plan["k"]
            emit("counts",arm=a,k=budget,**{t:c[t] for t in "extra single two60 long new normal repeat repair second".split()})
            refname="PREFIX" if a in ("REFUSE","PREFIX") else "HEIGHT_GRID"
            baseline=r["scores"][refname]
            old=set(baseline["hits"])
            emit("guard",arm=a,reference=refname,missing_primary=len(primary-hits),changed_alarms=0,
                 lost_long=sum(lengths[e]>60 for e in old-hits),lost_parent_long=len(set(map(tuple,baseline["long_guard"]))-guard))
            for mode,es in [("gain",hits-old),("loss",old-hits)]:
                for e in sorted(es):
                    m=marks if mode=="gain" else doc["arms"][refname]
                    i=min(int(i) for i,x in m.items() if ids[x]==e)
                    emit("losses",arm=a,reference=refname,change=mode,kind=band(lengths[e]),event_id=f"E{e}",
                         role="second" if ids[parents[i][2]] else "repair")
        for a,v in r["capacity"].items():
            emit("supply",arm=a,k=plan["k"],baseline_new_short=sum(lengths[e]<=60 for e in set(ref["hits"])-primary),
                 protected_short=v["protected"]["new_short"],status=v["protected"]["status"],**v["upper"])
        for t in r["relations"]:
            for arm,guess in t["readings"].items():
                emit("relations",arm=arm,fixed=int(t["fixed"]),sham_ok=int(t["sham_ok"]),kind=t["kind"],decoded=guess)
        for row in plan["pool"]:
            i=str(row["i"])
            vote=doc["votes"][i]
            emit("localization",arm="MICRO",fixed=int(i in doc["arms"]["HEIGHT_GRID"]),
                 agreed=sum(x is not None for x in vote["offset"]),fallback=int(vote["offset"][row["base"]] is None))
        emit("allocation",arm="V4",exchanged=len(set(doc["arms"]["V4"])-set(doc["arms"]["HEIGHT_GRID"])))
    queue=load(P/sm/"queue.json",q["pins"][sm])
    for j,t in enumerate(queue["queue"]):
        k=t["key"]
        sid="S%d"%sources.index(chosen[k]["source"])
        request=t["request"]
        v=raw[request]
        reused=request in requests
        requests.add(request)
        emit("receipts",arm=t["arm"],pair=j//2,order=j%2,request_id="R"+request[:16],status=200,
             finish="stop",cache=int(reused),tokens=0 if reused else v["usage"]["total_tokens"],
             seconds=0 if reused else v["seconds"],retries=0)
assert requests==raw.keys()
if not tables.get("losses"):
    (out/"losses.csv").write_text("stage,panel,file_id,source_id,arm,reference,change,kind,event_id,role\n")
for name,rows in tables.items():
    f=pd.DataFrame(rows)
    f.to_csv(out/(name+".csv"),index=False)
    if name=="counts":
        print(f.groupby(["panel","arm"]).sum(numeric_only=True).to_string())
    if name=="receipts":
        f.groupby(["stage","panel","file_id","arm"]).agg(views=("status","size"),reuse=("cache","sum"),
            tokens=("tokens","sum"),service_s=("seconds","sum")).reset_index().to_csv(out/"cost.csv",index=False)
        print("views, requests, tokens",len(f),len(requests),f.tokens.sum())
