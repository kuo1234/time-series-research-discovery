"""Evaluate only complete saved plans; run from this directory."""
import csv
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
from check import check,base

seed = 202712151145
models = ["B0","P4-ROUTE","MSAD-Vote"]
methods = ["multi","s16","raw16","rank16","sum"]
keys = [f"{src}.{scope}" for src in ("avg","peak") for scope in ("last","any")]
arms = ["H0"]+[k+"."+m for k in keys for m in methods]


def width(plan):
    p = sorted(plan)
    assert all(b-a>=120 for a,b in zip(p,p[1:]))
    return 240+sum(min(240,b-a) for a,b in zip(p,p[1:]))


def plan(r,m):
    h = r["h"].copy()
    swap = r["swaps"].get(m)
    if swap:
        i,s = swap
        assert s in r["legal"][m.rsplit(".",1)[0]]
        assert ".last." not in m or i==len(h)-1
        h[i] = s
    assert width(h)==width(r["h"])
    return h


def validate():
    gate,a7,a5 = check()
    data = {m:{} for m in models}
    for r in map(json.loads,open("decisions.jsonl")):
        sid,m = r["series"],r["model"]
        assert sid not in data[m] and r["T"]==gate[sid]["T"]
        data[m][sid] = r
        assert set(r["swaps"])==set(arms[1:])
        for pool in r["pools"].values():
            assert pool[:len(r["h"])]==r["h"]
            width(pool)
        for arm in arms:
            p = plan(r,arm)
            if m=="B0" and (arm=="H0" or arm.startswith("avg.last.")):
                assert r["pools"]["avg"]==gate[sid]["pools"]["old"]
                assert p==gate[sid]["plans"][arm.replace("avg.","old.")],(sid,arm)
    assert all(len(d)==586 and d.keys()==data["B0"].keys() for d in data.values())
    return data,gate,a7,a5


def hits(p,events):
    return {i for i,(a,b) in enumerate(events) if any(s<b and s+240>a for s in p)}


def labels(gate,a7,a5):
    cmd = ["ssh","kuo","OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B - labels"]
    raw = subprocess.check_output(cmd,input=Path("remote.py").read_bytes())
    events = dict(map(json.loads,raw.splitlines()))
    assert events.keys()==gate.keys()
    stem = {s.split("::")[1]:s for s in gate}
    for r in a7+a5:
        sid = stem[r["series"].split("::")[1]]
        ev = events[sid]
        assert len(ev)==r["event_count"]
        h = hits(gate[sid]["plans"]["H0"],ev)
        assert h==set(r["H0_hits"])
        for m,o in r["outcomes"].items():
            after = hits(gate[sid]["plans"][m],ev)
            assert after-h==set(o["gained"]) and h-after==set(o["lost"]),(sid,m)
    return events


def audit(ids):
    with (base/"stage4/data_manifests/dev_series_v1.csv").open() as f:
        dev = {r["id"]:r for r in csv.DictReader(f)}
    old = ["P4-ROUTE","B0","P1","P2","APP","gate-only","P3-RANK","P3-PATH","P4-SERIES"]
    out = {}
    for j in (2,3,4):
        path = base/f"stage7/agents/S7_RUN/phase{j}_formal/s7_p{j}_oof_evaluation.json"
        for m,v in json.loads(path.read_text())["candidate_budget_p1"+("_percent" if j==3 else "")].items():
            scores = {i:r["event_recall_p1"] for i,r in v["per_series"].items()}
            assert out.setdefault(m,scores)==scores
    assert set(ids)==set(out["P4-ROUTE"])
    single = [i for i in out["P4-ROUTE"] if int(dev[i]["event_count"])==1]
    unique = {dev[i]["sha256"]:i for i in sorted(single,key=lambda i:i.startswith("UCR2021::"))}
    miss = {i for i in unique.values() if not any(out[m][i] for m in old)}
    assert len(unique)==335 and len(miss)==52
    return miss


def measure(r,ev):
    n = len(ev)
    h = hits(r["h"],ev)
    normal = [(l,b) for l,b in zip([0]+[b for a,b in ev],[a for a,b in ev]+[r["T"]]) if l<b]
    assert n and normal
    funnel = {}
    for key in keys:
        pool = hits(r["pools"][key.split(".")[0]],ev)-h
        legal = hits(r["legal"][key],ev)-h
        assert legal<=pool
        funnel[key] = [sorted(pool),sorted(legal)]
    outcomes = {}
    y = np.zeros(r["T"]+1,dtype=np.int64)
    for a,b in ev:
        y[a+1:b+1] = 1
    np.cumsum(y,out=y)
    assert y[-1]==sum(b-a for a,b in ev)
    for m in arms:
        p = plan(r,m)
        after = hits(p,ev)
        if m!="H0":
            assert after-h<=set(funnel[m.rsplit(".",1)[0]][1])
        false = sum(not hits([s],ev) for s in p)
        ordered = sorted(p)
        covered = sum(int(y[s+240]-y[max(s,t+240)]) for t,s in zip([-240]+ordered,ordered))
        outcomes[m] = [sorted(after-h),sorted(h-after),len(hits(p,normal)),false,
                       covered,width(p)-covered]
    return dict(n=n,normal=len(normal),positive=int(y[-1]),negative=r["T"]-int(y[-1]),
                baseline=sorted(h),funnel=funnel,outcomes=outcomes)


def summarize(rows,groups,ids):
    names = sorted(set(groups.values()))
    assert len(names)==286
    g = np.array([names.index(groups[s]) for s in ids])
    weights = np.eye(len(names))[g].T/np.bincount(g)[:,None]
    rng = np.random.default_rng(seed)
    draw = rng.integers(len(names),size=(10000,len(names)))
    boot = np.array([np.bincount(v,minlength=len(names)) for v in draw])/len(names)
    def ci(x):
        lo,hi = np.quantile(boot@x,[.025,.975])
        return [float(x.mean()),float(lo),float(hi)]
    fields = "gain loss recall normal_segments false_windows pool legal anomaly_points normal_points".split()
    pooled,summary,contrasts = {},{},{}
    for m in arms:
        vals = []
        for sid in ids:
            row = rows[sid]
            a,b,c,d,tp,fp = row["outcomes"][m]
            u,v = row["funnel"].get(m.rsplit(".",1)[0],([],[]))
            vals.append([len(a),len(b),len(row["baseline"])+len(a)-len(b),c,d,len(u),len(v),tp,fp])
        mat = np.array(vals)
        den = np.array([[rows[s]["n"]]*3+[rows[s]["normal"],rows[s]["k"]]+[rows[s]["n"]]*2
                        +[rows[s]["positive"],rows[s]["negative"]] for s in ids])
        pooled[m] = weights@(100*mat/den)
        summary[m] = dict(counts=dict(zip(fields,mat.sum(0).tolist())),
                          percent={f:ci(x) for f,x in zip(fields,pooled[m].T)})
        refs = [] if m=="H0" else ["H0"]
        if ".any." in m:
            refs.append(m.replace(".any.",".last."))
        if m.startswith("peak."):
            refs.append(m.replace("peak.","avg."))
        for ref in refs:
            contrasts[m+" - "+ref] = {f:ci(x) for f,x in zip(fields,(pooled[m]-pooled[ref]).T)}
    return dict(arms=summary,paired_pp=contrasts)


if __name__=="__main__":
    data,gate,a7,a5 = validate()
    events = labels(gate,a7,a5)
    ids = sorted(data["B0"])
    miss = audit(ids)
    groups = {r["series"]:r["group"] for r in a7 if r["series"] in ids}
    result = dict(seed=seed,draws=10000,groups=groups,miss52=sorted(miss),models={},
                  sha256={f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
                          for f in ["gate.jsonl","decisions.jsonl"]})
    for model,d in data.items():
        rows = {s:dict(measure(d[s],events[s]),k=len(d[s]["h"])) for s in ids}
        sub = {s:rows[s] for s in sorted(miss)}
        trace = {}
        for arm in arms:
            trace[arm] = [sum(len(r["baseline"]) for r in sub.values()),
                          *[sum(len(r["funnel"].get(arm.rsplit(".",1)[0],[[],[]])[i])
                                for r in sub.values()) for i in range(2)],
                          *[sum(len(r["outcomes"][arm][i]) for r in sub.values()) for i in range(2)]]
        if model=="B0":
            assert trace["avg.last.multi"]==[0,26,9,2,0] and trace["avg.any.multi"][2]==16
        result["models"][model] = dict(summarize(rows,groups,ids),trace52=trace,
                                       union=sum(width(r["h"]) for r in d.values()),rows=rows)
    Path("REPLAY.json").write_text(json.dumps(result,separators=(",",":"),allow_nan=False)+"\n")
