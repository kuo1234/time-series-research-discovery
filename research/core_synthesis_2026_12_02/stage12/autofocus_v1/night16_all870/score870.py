"""Scoring host only, after the independent ALL870 seal announcement."""
from collections import Counter
import fcntl
import hashlib
import json
import os
from pathlib import Path as P
import resource
import sys
import time
import numpy as np

HERE = P(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE),str(ROOT/"night16"),str(ROOT/"night16/review")]
from verify_overlap import registry,prior_keys,check,INPUT,io,rank16
from native16 import validate,opened

UOPEN = "a746761041df3d0c077b6a43e50b17102e332f538d8464096dd1f7b61ba7a5ec"
TRUTH = "15cdf548382ecf008968ac162689c44120fff9e3d5fb89be1ab0debad59b0887"
ARMS = rank16.NAMES


def scorer():
    return {p.name:io.sha(p) for p in (
        P(__file__),HERE/"verify_overlap.py",ROOT/"night16/native16.py",
        ROOT/"night16/review/review_cases.py",ROOT/"night13/alarm13.py",
        ROOT/"night16_plan/evidence16.py",ROOT/"night13_plan/judge13.py",
        ROOT/"night13/rankwork.py",ROOT/"night14_plan/score14.py")}


def bind(matched,new):
    prior = io.read(HERE/"matched.json",matched)
    io.check(HERE/"verify_overlap.py",prior["code"])
    visual = prior["visual"]
    base = io.read(HERE/"visual.json",visual)
    assert base["input"]==INPUT and prior["curves"]==5950
    op = check("overlap",prior["overlap"],visual,350)
    more = check("new",new,visual,520)
    assert not op.keys()&more.keys() and op.keys()|more.keys()==base["files"].keys()
    rec = io.read(HERE/"new/sealed.json",new)
    cfg = io.read(HERE/"new/freeze.json",rec["freeze"])
    assert prior["at"]<cfg["at"]<rec["at"]
    deep = io.read(HERE/"deep_seal.json",cfg["deep"])
    assert deep["files"].keys()==more.keys() and io.read(HERE/"deep_plan.json",deep["plan"])["input"]==INPUT
    reg = registry()
    panels = {}
    for panel,scope,n in (("New472","extra",472),("Tuning48","tune",48)):
        subset = {k:[base["files"][k],deep["files"][k]] for k in more if reg[k]["scope"]==scope}
        assert len(subset)==n
        panels[panel] = hashlib.sha256(io.encode(subset)).hexdigest()
    print("PUBLIC",io.save(HERE/"commitment.json",dict(matched=matched,new=new,visual=visual,
          deep=cfg["deep"],overlap=prior["overlap"],input=INPUT,at=time.time(),code=io.sha(P(__file__)),
          panels=panels,scorer=scorer())))


def open_run(pin,epoch):
    rec = io.read(HERE/"commitment.json",pin)
    assert rec["at"]<=float(epoch)<time.time()
    io.check(P(__file__),rec["code"])
    assert rec["scorer"]==scorer()
    reg = registry()
    old = prior_keys()
    files = {}
    for lane,n in (("overlap",350),("new",520)):
        for k,v in check(lane,rec[lane],rec["visual"],n).items():
            assert bool(reg[k]["prior"])==(lane=="overlap")
            files[k] = dict(v,lane=lane,u350=old.get(reg[k]["prior"]))
    assert files.keys()==reg.keys()
    print("OPENED",io.save(HERE/"opened.json",dict(public=pin,announcement=float(epoch),files=files,
        truth=TRUTH,at=time.time(),uopen=UOPEN,code=io.sha(P(__file__)))))


def inputs(pin):
    rec = io.read(HERE/"opened.json",pin)
    io.check(P(__file__),rec["code"])
    cfg = io.read(HERE/"commitment.json",rec["public"])
    assert cfg["scorer"]==scorer()
    assert cfg["at"]<=rec["announcement"]<rec["at"]
    return rec,cfg


def outside(y,plan,d0,boxes):
    from review_cases import Events,positions
    event = Events(y,boxes,plan["first"],d0)
    rows = {}
    for k in (1,3,5):
        before = {}
        for arm in ("CTX","B16","CTX_C16","B16_C16"):
            key = f"{arm}/{k}"
            spec = plan["output"].get(key,dict(starts=[],marks=[]))
            row = event.measure(spec)
            row["shared_windows"] = sum(y0>=2 for y0 in (
                sum(p in event.targets for p in range(l,l+61)) for l in spec["starts"]))
            row["shared_exact"] = sum(sum(p in event.targets and p in spec["marks"]
                for p in range(l,l+61))>=2 for l in spec["starts"])
            row["unserved"] = int(not spec["starts"])
            row["partial"] = int(len(spec["starts"])<k)
            for label,pts in (("",spec["marks"]),("visible_",positions(spec["starts"]))):
                got = event.hit(pts)-event.seen
                if arm=="CTX":
                    before[label] = got
                row.update(event.types(got-before[label],label+"gain_"))
                row.update(event.types(before[label]-got,label+"lost_"))
            assert row["paid"]==row["normal"]+row["new"]+row["repeat_global"]
            assert row["paid"]==5*len(plan["output"].get(f"CTX/{k}",{"starts":[]})["starts"])
            rows[key] = row
    return rows


def write(dest,row):
    temp = dest.with_suffix(f".{os.getpid()}.tmp")
    with temp.open("x") as f:
        json.dump(row,f,allow_nan=False,default=lambda v:v.item(),separators=(",",":"))
    os.link(temp,dest)
    temp.unlink()


def worker(pin,job):
    import opening14 as op
    import score14,rankwork,cache,alarm13
    from judge13 import native
    from rank14 import normalized
    from evidence16 import alarms
    rec,cfg = inputs(pin)
    io.check(P(cache.__file__),rankwork.CACHE)
    io.check(P(cache.basic_metrics.__file__),score14.UPSTREAM)
    reg = registry()
    labs = io.read(op.VP/"out/REAL_opened.json",rec["truth"])["truth"]
    assert set(labs)=={r["key"] for r in reg.values()}
    visual = io.read(HERE/"visual.json",cfg["visual"])
    d0 = io.read(HERE/"centers.json",visual["d0"])
    assert d0.keys()==reg.keys()
    store,fn = cache.Store("native"),rankwork.evaluator(cache)
    dest = HERE/job
    dest.mkdir(exist_ok=True)
    start = time.time()
    count = Counter()
    for k in sorted(reg,key=lambda i:-reg[i]["n"]):
        f = rec["files"][k]
        if job=="native" and f["u350"]:
            continue
        target = dest/f"{k}.json"
        if target.exists():
            continue
        with target.with_suffix(".lock").open("a") as lock:
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if target.exists():
                continue
            name = reg[k]["key"]
            label = op.array(op.VP/f"private/REAL/labels/{name}.npz",labs[name])
            y,w = label["y"].astype(int),int(label["w"])
            assert 0<w==label["w"] and np.array_equal(y,label["y"]) and np.isin(y,[0,1]).all()
            assert y.shape==(reg[k]["n"],) and 0<y.sum()<len(y)
            base = HERE/f["lane"]
            curves = op.array(base/f"{k}.npz",f["pred"])
            assert tuple(curves)==ARMS
            data = {}
            if job=="native":
                seen = {}
                for arm,x in curves.items():
                    assert x.shape==y.shape and x.dtype==np.float64 and np.isfinite(x).all()
                    h = cache.digest(x)
                    t = time.monotonic()
                    v,state,_ = store.score(x,y,w,cfg["new"],native=fn)
                    assert state in ("HIT","MISS")
                    t1 = time.monotonic()
                    fresh = h not in seen
                    if fresh:
                        seen[h] = native(y,x,w,cache.basic_metrics.generate_curve)
                    point = cache.basic_metrics.basic_metricor().metric_PointF1(y,normalized(x),preds=None)
                    errors = validate(v,seen[h],point,cache.native_keys)
                    data[arm] = dict(metrics=v,curve=h,state=state,opt=seen[h],errors=errors,
                        independent="new" if fresh else "shared",seconds=t1-t,check_s=time.monotonic()-t1)
                    count[state] += 1
            else:
                detail = io.read(base/f"{k}.json",f["meta"])
                centers = d0[k]["centers"]
                with np.load(io.check(HERE/f"visual/{k}.npz",visual["files"][k])) as x:
                    boxes = x["boxes"]
                    assert np.array_equal(x["d"],curves["M2"])
                truth = alarm13.Truth(y.astype(bool),centers)
                rows = alarms(curves,truth,alarm13,score14.threshold)
                assert len(rows)==510 and rows["Bi/0.1/M2/M2"]["boxes"]==len(boxes)
                data = dict(alarm=rows,outside=outside(y.astype(bool),detail["outside"],centers,boxes))
            write(target,dict(pin=pin,job=job,pred=f["pred"],truth=labs[name],data=data))
            count["files"] += 1
    store.close()
    print("DONE",job,dict(count),time.time()-start,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__=="__main__":
    assert __debug__ and P.cwd()==ROOT/"night14"
    os.umask(0o077)
    if sys.argv[1] in ("bind","open"):
        {"bind":bind,"open":open_run}[sys.argv[1]](*sys.argv[2:])
    else:
        assert sys.argv[1] in ("native","alarm")
        worker(sys.argv[2],sys.argv[1])
