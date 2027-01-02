"""Anonymous CLS and J14 only. No registry, evaluation or truth imports."""
import hashlib, os, sys, time
from pathlib import Path
import numpy as np

H=Path(__file__).resolve().parent
P=H.parent
sys.path[:0]=[str(P/"night19_plan"),str(P/"night16_all870")]
import scene19 as scene
import gcache as g
from gcache import digest,sha,read,seal

LAYERS=(4,8,12)
NEW="J_RANK O_ONLY S_ONLY19 O19 S19 F19 B19 SX19 O19_L4 O19_L8".split()
PRIMARY=["O19","S19"]
METHOD=dict(arms=NEW,primary=PRIMARY,metric="VUS-PR",panel="Full822",holm=2,seed=16,
            draws=10000,batch=32,layers=list(LAYERS),widths=list(scene.WIDTHS),
            policies=["0.1","0.01","0.001","points","boxes_points"],modes=["Bi","CAP240"],
            mapping="linear J14 order statistics at average rank minus one")


def signature():
    return {name:sha(P/name) for name in (
        "night19/blind19.py","night19/gpu19.py","night19/freeze19.py","night19/tests19.py",
        "night19_plan/scene19.py","night19_plan/check_host.py","night19_plan/PLAN.md",
        "night19_plan/RETURN.md","night19_plan/jobs.csv","night16_all870/gcache.py",
        "night13/alarm13.py","night17_plan/rank17.py","night18/blind18.py",
        "night18/host18.py","night18/native18.py","night18/rankcheck18.py","night18/alarm18.py",
        "night18/peer18.py","night17/peer17.py")}


def check_time(*times):
    assert all(0<x<y for x,y in zip(times,(*times[1:],time.time())))


def config(pin):
    cfg=read(H/"freeze.json",pin)
    assert cfg["code"]==signature() and cfg["method"]==METHOD and len(cfg["inputs"])==870
    check_time(cfg["utc"])
    return cfg


def axes(n):
    for w in scene.WIDTHS:
        t=scene.schedule(n,w)
        if len(t)>=24:
            yield w,t


def check_cls(n,w,t,z,pin):
    assert np.array_equal(t,np.arange(0,n-w+1,w//2)) and len(t)>=24
    assert z.dtype==np.float32 and z.shape==(len(t),896) and np.isfinite(z).all()
    assert digest(z)==pin


def predict(j,frames):
    curves,count=scene.predict(j,frames[12])
    for layer in (4,8):
        alt,c=scene.predict(j,frames[layer])
        assert np.array_equal(c,count)
        curves["O19_L"+str(layer)]=alt["O19"]
    return curves,count.astype("u1")


def validate(curves,mask,n):
    assert list(curves)==NEW and mask.shape==(n,) and mask.dtype==np.uint8
    support=np.zeros(n,dtype="u1")
    for w,t in axes(n):
        support[t[2]+w//2:t[-3]+w//2]+=1
    assert np.array_equal(mask,support)
    for v in curves.values():
        assert v.dtype==np.float64 and v.shape==(n,) and np.isfinite(v).all()


def export_npz(path,values):
    tmp=path.with_suffix(".tmp")
    with tmp.open("xb") as f:
        np.savez(f,**values)
    os.link(tmp,path)
    tmp.unlink()
    return sha(path)


def inputs(k,d):
    path=H/"input"/(k+".npz")
    assert sha(path)==d["bundle"]
    with np.load(path,allow_pickle=False) as data:
        j=data["J14"]
        assert j.shape==(d["n"],) and digest(j)==d["j"]
        return j


def features(k,d,pin,receipt):
    info=read(H/"receipts"/(k+".json"),receipt)
    assert info["s0"]==pin and info["key"]==k and info["input"]==d
    path=H/"frames"/(k+".npz")
    assert sha(path)==info["output"]
    frames={l:{} for l in LAYERS}
    with np.load(path,allow_pickle=False) as data:
        assert len(data.files)==4*len(list(axes(d["n"])))
        for w,t in axes(d["n"]):
            row=info["scales"][str(w)]
            assert digest(t)==row["axis"] and np.array_equal(data[f"t{w}"],t)
            assert len(row["images"])==(len(t)+31)//32 and row["count"]==len(t)
            assert digest("".join(row["images"]).encode())==row["raster"]
            for l in LAYERS:
                z=data[f"w{w}_l{l}"]
                check_cls(d["n"],w,t,z,row["cls"][str(l)])
                frames[l][w]=z
    return frames


def replay(job):
    k,d,pin,receipt,reverse=job
    j=inputs(k,d)
    frames=features(k,d,pin,receipt)
    curves,mask=predict(j,frames)
    validate(curves,mask,len(j))
    path=H/"curves"/(k+".npz")
    arrays=dict(**curves,support=mask)
    if not reverse and not path.exists():
        export_npz(path,arrays)
    with np.load(path,allow_pickle=False) as data:
        assert data.files==list(arrays)
        assert all(digest(data[a])==digest(v) for a,v in arrays.items())
    return k,dict(pred=sha(path),digest={a:digest(v) for a,v in arrays.items()},receipt=receipt,
                  support=np.bincount(mask,minlength=4).tolist())


def run(pin,gpu,workers):
    from concurrent.futures import ProcessPoolExecutor
    cfg=config(pin)
    record=read(H/"gpu.json",gpu)
    assert record["s0"]==pin and record["receipts"].keys()==cfg["inputs"].keys()
    check_time(cfg["utc"],record["utc"])
    (H/"curves").mkdir(exist_ok=True)
    start=time.time()
    with ProcessPoolExecutor(int(workers)) as pool:
        def batch(reverse):
            order=sorted(cfg["inputs"],reverse=reverse)
            jobs=((k,cfg["inputs"][k],pin,record["receipts"][k],reverse) for k in order)
            return dict(pool.map(replay,jobs))
        files=batch(False)
        assert files==batch(True)
    assert cfg==config(pin)
    print("S1",seal(H/"blind.json",dict(s0=pin,gpu=gpu,files=files,utc=time.time(),start=start)))


if __name__=="__main__":
    assert __debug__
    os.umask(0o077)
    run(*sys.argv[1:])
