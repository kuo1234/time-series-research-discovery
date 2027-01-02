"""Synthetic-only staging, G16 regression, and blind forward/reverse feature seals."""
import hashlib
import json
import os
from pathlib import Path as P
import secrets
import sys
import time
from collections import Counter,defaultdict

HERE=P(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(ROOT/"night16/gpu"),str(ROOT/"night17_plan")]
import run_gpu as prev
from run_gpu import g,save,now
import lock_gpu as hist
import probe17 as probe
from locate17 import plateau
import numpy as np

OLD="ce58621eb553e7f416e13c7ddad0db490f5fdf2001b033e239608a215c5914b4"
DONE="ead8cb5085d14a797afb91aaf0ef98920b13811e6dd2f7f37193b573a3baa4ab"
RULES=("early","mean","isolated","pair")
WORK=ROOT/"g17"


def load(p,h):
    assert g.digest(p)==h
    return json.loads(p.read_bytes())


def code():
    return {p.name:g.digest(p) for p in (P(__file__),ROOT/"night17_plan/probe17.py",
        ROOT/"night17_plan/locate17.py",ROOT/"night17_plan/rank17.py",ROOT/"night16_plan/gpu16.py",
        ROOT/"night16/gpu/run_gpu.py",ROOT/"night14_plan/gpu14.py")}


def prepare():
    work=ROOT/"trial"
    lock=load(work/"lock.json",OLD)
    end=load(work/"holdout.json",DONE)
    assert lock["state"]["code"]==prev.code() and end["lock"]==OLD
    WORK.mkdir()
    past=set()
    def add(x):
        past.update(hashlib.sha256(a.tobytes()).digest() for a in (x,x.round(6)))
    for _,_,_,_,x,_,_ in hist.p3.jobs():
        add(x)
    for seed in [*range(15000,15009),*range(15101,15121)]:
        for sign in (-1,1):
            for _,_,x,_,_ in hist.gpu15.panel(seed,sign):
                add(x)
    count=0
    ties=defaultdict(Counter)
    for panel,seeds in prev.SEEDS.items():
        records=hist.checked(work,panel,(end if panel=="holdout" else lock)[panel])
        items=[item for s in seeds for item in g.fixtures(s)]
        cache={}
        for reverse in (False,True):
            for key,x,p,gap in reversed(items) if reverse else items:
                k=str(key)
                add(x)
                r=records[k]
                base=r["full"]["G16"]
                raw=np.load(work/panel/(hashlib.sha256(k.encode()).hexdigest()+".npy"),allow_pickle=False)
                assert hashlib.sha256(raw.tobytes()).hexdigest()==r["raw"]
                arms={(n,a):plateau(raw,base["start"],n,a) for n in (1,2) for a in RULES}
                assert arms[1,"early"]==[base["point"]] and arms[2,"early"]==[base["point"],base["extra3"]]
                if reverse:
                    assert cache[k]==arms
                    continue
                cache[k]=arms
                count+=1
                for (n,a),pts in arms.items():
                    for policy in ("fixed","refuse"):
                        sent=policy=="fixed" or base["strength"]>lock["dev"]["thresholds"]["G16"]
                        def measure(q):
                            kind=key[-1]
                            points=q if sent else []
                            targets={p,p+gap} if kind=="pair" else {p} if kind in ("mixed","single") else set()
                            return dict(exact=int(bool(targets.intersection(points))),
                                both=int(len(targets)==2 and targets<=set(points)),
                                long_peak=int(kind=="mixed" and any(p-120<=v<p-35 for v in points)))
                        v=measure(pts)
                        old=measure(arms[n,"early"])
                        for group in (["all","gap"+str(gap)] if key[-1]=="pair" else ["all"]):
                            t=ties[panel,key[-1],policy,n,a,group]
                            t.update(n=1,sent=int(sent),marks=n*int(sent),**v)
                            for f in v:
                                t["lost_"+f]+=max(0,old[f]-v[f])
                                t["gain_"+f]+=max(0,v[f]-old[f])
    assert count==696
    print("REPLAY",count,save(WORK/"ties.json",[[*k,dict(v)] for k,v in sorted(ties.items())]),flush=True)
    registry={}
    jobs={}
    seeds=set()
    for panel,group in probe.SEEDS.items():
        folder=WORK/panel
        folder.mkdir()
        jobs[panel]={}
        current=set()
        for s in group:
            assert s not in seeds and s>=17000
            seeds.add(s)
            for key,x,_,_,_ in probe.fixtures(s):
                token=secrets.token_hex(16)
                registry[token]=key
                for a in (x,x.round(6)):
                    h=hashlib.sha256(a.tobytes()).digest()
                    assert h not in past
                    current.add(h)
                path=folder/(token+".npy")
                with path.open("xb") as f:
                    np.save(f,x)
                jobs[panel][token]=g.digest(path)
        past.update(current)
    assert len(registry)==1568 and len(seeds)==49
    pin=save(WORK/"registry.json",registry)
    print("PLAN",save(WORK/"gpu_plan.json",dict(jobs=jobs,registry=pin,at=now(),code=code(),
          old=OLD,done=DONE,ties=g.digest(WORK/"ties.json"))))


def infer(panel,pin,engine,weights):
    import torch
    plan=load(WORK/"gpu_plan.json",pin)
    assert plan["code"]==code()
    jobs=plan["jobs"][panel]
    folder=WORK/panel
    dest=folder/"maps"
    prev.idle()
    dest.mkdir()
    eng,encode=g.setup(P(engine).resolve(),P(weights).resolve(),"cuda")
    assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
    wall=time.monotonic()
    refs={}
    costs=[]
    seconds=0.
    original=probe.residual
    def timed(layer):
        nonlocal seconds
        t=time.process_time()
        v=original(layer)
        seconds+=time.process_time()-t
        return v
    probe.residual=timed
    with torch.inference_mode():
        for rev in (False,True):
            start=now()
            t,c,prior=time.monotonic(),time.process_time(),seconds
            torch.cuda.reset_peak_memory_stats()
            for i,k in enumerate(sorted(jobs,reverse=rev)):
                src=folder/(k+".npy")
                assert g.digest(src)==jobs[k]
                x=np.load(src,allow_pickle=False)
                data=probe.infer(x,g,eng,encode,"cuda")
                if panel=="smoke" and not rev:
                    old=g.infer(x,eng,encode,"cuda")
                    assert old.tobytes()==data["G16"].tobytes() and g.readout(old)==g.readout(data["G16"])
                path=dest/(k+".npz")
                if rev:
                    assert g.digest(path)==refs[k]
                    with np.load(path,allow_pickle=False) as z:
                        assert tuple(z)==tuple(data) and all(z[a].dtype==v.dtype and
                            z[a].shape==v.shape and z[a].tobytes()==v.tobytes() for a,v in data.items())
                else:
                    with path.open("xb") as f:
                        np.savez(f,**data)
                    refs[k]=g.digest(path)
                if (i+1)%100==0:
                    print(panel,rev,i+1,time.monotonic()-wall,flush=True)
            costs.append(dict(start=start,end=now(),reverse=rev,wall=time.monotonic()-t,
                cpu=time.process_time()-c,retrieval_cpu=seconds-prior,peak=torch.cuda.max_memory_allocated(),
                images=192*len(jobs),regression_images=192*len(jobs) if panel=="smoke" and not rev else 0))
    assert plan["code"]==code() and refs.keys()==jobs.keys()
    print(panel,save(folder/"sealed.json",dict(plan=pin,files=refs,costs=costs,utc=now())),costs)


if __name__=="__main__":
    assert __debug__
    if sys.argv[1]=="prepare":
        prepare()
    else:
        infer(*sys.argv[1:])
