"""DEV2 V0: reuse the frozen renderer and decoder in a separate namespace."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import os
import sys
import numpy as np
import score_u as U
from predict import candidates,parent

F = U.F
DATA = Path("dev2").resolve()
F.ROOT = DATA/"v0"
FIRST_CAP = F.CAP.copy()
REF = F.C1.references
PROFILES = ["M2","N0","M2_legacy","N0_legacy"]


def read(p):
    return json.loads(p.read_text())


def outbox(*args,**kwargs):
    refs,status = REF(*args,**kwargs)
    return (None,status) if status=="fallback" else (refs,status)


def setup(st):
    assert st in PROFILES
    F.CAP = FIRST_CAP.copy()
    F.C1.references = REF
    if not st.endswith("_legacy"):
        F.CAP.update(q1=16,retry=4,center=16)
        F.C1.references = outbox
    F.series = series


def series(st):
    assert st in PROFILES
    arm = st.split("_")[0]
    seal = read(DATA/arm/"seal.json")
    assert U.digest(DATA/"inputs.json")==seal["inputs"]
    hashes = read(DATA/"inputs.json")["hashes"]
    src = []
    for key,h in sorted(seal["files"].items()):
        assert key.startswith("d2-") and "/" not in key
        x,y = DATA/"inputs"/(key+".npy"),DATA/arm/(key+".npz")
        assert U.digest(x)==hashes["inputs/"+x.name] and U.digest(y)==h
        src.append((key,x,y,"d","P0"))
    assert len(src)==224
    return src


def inspect(st,stage,done):
    queue,answers = F.load(st,stage)
    seen,used = set(),Counter()
    for q in queue:
        assert q["key"].startswith("d2-")
        if not q["views"]:
            continue
        assert len(q["views"])==len({v["png"] for v in q["views"]})==2
        assert st.endswith("_legacy") or q["how"]=="outbox"
        for v in q["views"]:
            png = (F.ROOT/st/stage/"png"/(v["png"]+".png")).read_bytes()
            assert U.sha(png)[:32]==v["png"] and U.sha(F.K.B4.payload(v["prompt"],png))==v["body"]
            seen.add(v["body"])
            used[q["key"]]+=1
    assert max(used.values(),default=0)<=2*F.CAP[stage]
    assert set(answers)<=seen
    if done:
        assert set(answers)==seen and all(not v.startswith("!") for v in answers.values())
    return used


def send(st,stage):
    folder = F.ROOT/st/stage
    if not (folder/"queue.jsonl").exists():
        if stage=="q1":
            F.plan(st)
        else:
            F.nxt(st,stage)
    inspect(st,stage,False)
    wanted = {v["body"] for row in F.load(st,stage)[0] for v in row["views"]}
    cached = {}
    for other in PROFILES[:PROFILES.index(st)]:
        p = F.ROOT/other/stage/"answers.jsonl"
        if p.exists():
            for r in F.K.lines(p):
                if r["body"] in wanted and r["http"]==200 and r["finish"]=="stop":
                    cached.setdefault(r["body"],dict(r,reused_from=other))
    answered = F.K.answers(folder)
    with (folder/"answers.jsonl").open("a") as f:
        for k in sorted(cached.keys()-answered.keys()):
            f.write(json.dumps(cached[k])+"\n")
    F.ask(st,stage)
    counts = inspect(st,stage,True)
    return counts


def seal(st,counts):
    by = defaultdict(list)
    for t in F.route(st).values():
        t["sgn"]=F.sign(t)
        by[t["key"]].append(t)
    predictions = {}
    for s in series(st):
        key = s[0]
        cells = by[key]
        _,d,boxes = F.K.load(s)
        legacy,pool = candidates(d,cells)
        predictions[key] = {}
        for name in U.SMOOTH:
            for alpha,bs in U.readout(U.smooth(d,name),d,(),name,{}).items():
                if name=="Bi" and alpha=="0.1":
                    assert boxes.tolist()==[list(b) for b in bs]
                rows = []
                for b in bs:
                    r = parent(b,d,d,cells,legacy,pool,[],False)
                    rows.append([b,r["modes"]["M4"],r["extras"]["ADD1"],r["extras"]["HEIGHT"]])
                predictions[key][name+"_"+alpha]=rows
    out = F.ROOT/st
    F.K.write(out,"predictions.jsonl",[dict(key=k,readouts=v) for k,v in predictions.items()])
    hashes = {str(p.relative_to(out)):U.digest(p) for p in out.rglob("*.jsonl")}
    assert max(counts.values())<=(160 if st.endswith("_legacy") else 104)
    U.save(out/"seal.json",views=counts,files=hashes,profile=st,n=len(predictions),caps=F.CAP)


if __name__=="__main__":
    assert __debug__ and os.nice(0)==19 and os.environ["CUDA_VISIBLE_DEVICES"]==""
    task = sys.argv[1]
    for st in PROFILES:
        setup(st)
        if task=="plan":
            if not (F.ROOT/st/"q1/queue.jsonl").exists():
                F.plan(st)
            used = inspect(st,"q1",False)
            print("Q1",st,sum(used.values()),flush=True)
        elif task=="send":
            if (F.ROOT/st/"seal.json").exists():
                continue
            counts = Counter()
            for stage in U.STAGES:
                counts.update(send(st,stage))
            seal(st,counts)
        else:
            raise ValueError(task)
