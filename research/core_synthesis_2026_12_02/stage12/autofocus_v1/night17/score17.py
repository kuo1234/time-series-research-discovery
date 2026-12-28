"""Private host only. Each job consumes the same opening and writes once per key."""
import fcntl,resource,sys,time,os
from collections import Counter,defaultdict
from pathlib import Path as P
import numpy as np
sys.path.insert(0,str(P(__file__).resolve().parent))
from bind17 import H,R,B,s,read,PRIOR,OP,ARMS,OLD,NEW,signature
sys.path.insert(0,str(B))
import score870 as prior
import opening14 as op
import score14,rankwork,cache,alarm13
from judge13 import native
from rank14 import normalized
from native16 import validate


def setup(pin):
    opened=read(H/"opened.json",pin)
    config=read(H/"freeze_public.json",opened["public"])
    assert config["code"]==signature() and config["utc"]<=opened["announcement"]<opened["utc"]
    assert config["plan"]==s.code() and tuple(config["arms"])==ARMS
    rec,cfg=prior.inputs(OP)
    led=read(B/"public_ledger.json",PRIOR)
    base=read(R/"night16/rank_pub_ledger.json",led["u350"])
    reg=prior.registry()
    labels=read(op.VP/"out/REAL_opened.json",rec["truth"])["truth"]
    assert led["pin"]==OP and base["pin"]==prior.UOPEN and len(reg)==870
    centers=read(B/"centers.json",read(B/"visual.json",cfg["visual"])["d0"])
    assert sum(len(v["centers"]) for v in centers.values())==12367
    items=s.roster(B)
    assert items.keys()==reg.keys()==centers.keys()==rec["files"].keys()==led["alarm"].keys()
    for lane,v in config["lanes"].items():
        data=read(H/lane/"sealed.json",v["sealed"])["files"]
        assert data.keys()==items.keys()
        for k,d in data.items():
            items[k][lane]=d
    groups=defaultdict(list)
    for k,d in items.items():
        r=reg[k]
        j=rec["files"][k]["u350"]
        assert all(d[f]==rec["files"][k][f] for f in ("lane","pred","meta"))
        d.update(n=r["n"],truth=labels[r["key"]],name=r["key"],j=j,centers=centers[k]["centers"],
                 result=base["files"][j] if j else led["native"][k],alarm=led["alarm"][k])
        groups[r["source"] if r["scope"]=="extra" else r["scope"]].append(k)
    assert len(groups)==6
    for group,keys in groups.items():
        keys.sort(key=lambda k:(items[k]["n"],k))
        for label,index in (("shortest",0),("median",(len(keys)-1)//2),("longest",-1)):
            items[keys[index]]["repeat"]=(group,label)
    assert sum("repeat" in d for d in items.values())==18
    return items


def arrays(k,d):
    lab=op.array(op.VP/f"private/REAL/labels/{d['name']}.npz",d["truth"])
    y,w=lab["y"].astype(int),int(lab["w"])
    assert np.array_equal(y,lab["y"]) and y.shape==(d["n"],) and np.isin(y,[0,1]).all()
    assert 0<y.sum()<len(y) and 0<w==lab["w"]
    old=op.array(B/d["lane"]/(k+".npz"),d["pred"])
    more=op.array(H/"rank"/(k+".npz"),d["rank"]["pred"])
    assert tuple(old)==OLD and tuple(more)==NEW
    curves={**old,**more}
    assert all(v.shape==y.shape and v.dtype==np.float64 and np.isfinite(v).all() for v in curves.values())
    return y,w,curves


def oldrow(k,d):
    j=d["j"]
    r=read(R/f"night16/native/{j}.json" if j else B/f"native/{k}.json",d["result"])
    if j:
        assert r["opened"]==prior.UOPEN
    else:
        assert r["pin"]==OP and r["truth"]==d["truth"] and r["pred"]==d["pred"]
    return r["data"]


def metrics(k,d,y,w,curves,store,fn,pin,repeat=False):
    previous=oldrow(k,d)
    if repeat:
        previous=record("native",k,pin)["data"]
    seen,result={},{}
    for a in reversed(ARMS) if repeat else ARMS:
        x=curves[a]
        h=cache.digest(x)
        if repeat:
            v,state,_=store.score(x,y,w,pin,native=fn,replay=True)
            opt=native(y,x,w,cache.basic_metrics.generate_curve)
            assert state=="REPLAY" and previous[a]["curve"]==h
            errors={f:abs(v[f]-previous[a]["metrics"][f]) for f in cache.native_keys}
            errors["independent"]=abs(opt-previous[a]["opt"])
            assert max(errors.values())<=1e-9
            result[a]=errors
            continue
        if a in OLD:
            legacy=previous[a]
            assert legacy["curve"]==h
            key=cache.key_for(store.ns,cache.truth(y,w),w,len(y),h)
            found=store.get(key)
            assert found and found[0]==legacy["metrics"]
            v,opt,state=legacy["metrics"],legacy["opt"],"legacy"
        else:
            v,state,_=store.score(x,y,w,pin,native=fn)
            opt=seen[h][1] if h in seen else native(y,x,w,cache.basic_metrics.generate_curve)
        point=cache.basic_metrics.basic_metricor().metric_PointF1(y,normalized(x),preds=None)
        errors=validate(v,opt,point,cache.native_keys)
        if h in seen:
            assert seen[h]==(v,opt)
        result[a]=dict(metrics=v,curve=h,opt=opt,state=state,errors=errors,
                       independent="shared" if h in seen else "legacy" if a in OLD else "new")
        seen[h]=(v,opt)
    return result


def record(job,k,pin):
    path=H/job/(k+".json")
    r=read(path,s.digest(path))
    assert r["pin"]==pin and r["job"]==job and r["key"]==k
    return r


def worker(job,pin):
    assert job in ("native","repeat","alarm","locate","capacity","oracle")
    start=time.monotonic()
    items=setup(pin)
    dest=H/job
    dest.mkdir(exist_ok=True)
    if job in ("native","repeat"):
        s.check(P(cache.__file__),rankwork.CACHE)
        s.check(P(cache.basic_metrics.__file__),score14.UPSTREAM)
        store,fn=cache.Store("native"),rankwork.evaluator(cache)
    else:
        import diagnostics17 as diag
    counts=Counter()
    for k in sorted(items,key=lambda k:(-items[k]["n"],k)):
        d=items[k]
        if job=="repeat" and "repeat" not in d:
            continue
        path=dest/(k+".json")
        if path.exists():
            continue
        with path.with_suffix(".lock").open("a") as lock:
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if path.exists():
                continue
            t=time.monotonic()
            y,w,curves=arrays(k,d)
            if job in ("native","repeat"):
                data=metrics(k,d,y,w,curves,store,fn,pin,job=="repeat")
                if job=="native":
                    counts.update(v["state"] for v in data.values())
            else:
                data=diag.run(job,k,d,y.astype(bool),curves,pin)
            prior.write(path,dict(pin=pin,job=job,key=k,truth=d["truth"],rank=d["rank"],loc=d["loc"],
                       seconds=time.monotonic()-t,data=data))
            counts["files"]+=1
    if job in ("native","repeat"):
        store.close()
    print("DONE",job,dict(counts),time.monotonic()-start,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__=="__main__":
    assert __debug__ and P.cwd()==R/"night14"
    os.umask(0o077)
    worker(*sys.argv[1:])
