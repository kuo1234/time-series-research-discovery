"""Trusted exporter. Private roster, sample and truth commitments never enter the predictor."""
import os,sys,time,shutil
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
from blind19 import H,P,METHOD,signature,axes,digest,sha,read,seal,np,export_npz
sys.path.insert(0,str(P/"night18"))
from host18 import Batch,m

OLD="c59e3a4209f6fc2b7c6bda60b6d187a932b208ba627aa5d2378c2c0b6ea31736"
LEDGER="dbd98b888bdb2dcf5dd3045d74316abfe853023ff2fc101eac0df7dc391ae2d7"
WEIGHTS="f65b63daa30d38e9c4afe87ebd40140cee700cf0a1091711248f512f48706840"
ENGINE="e094cead6ac3a0bba3a764b2433219b34688133d61d85bf688bf9fa83b748bee"
FRAME="276b3d28a66870ae179373a3cb4f602c1a9fe638b6f2722756e4f4e51a3b4ae9"


def freeze():
    code=signature()
    assert code["night19_plan/scene19.py"]=="5d18dc0ba2916fd0abf374f14525dd1962df8550cf092750bac1a6d1ec0cce25"
    assert code["night16_all870/gcache.py"]=="b936a00618e674ff5eac15be8f510c159a2afeb3ab625a30a929f7f4338a2ee2"
    batch=Batch(OLD)
    led=read(P/"night18/public1_ledger.json",LEDGER)
    reg=m.prior.registry()
    assert reg.keys()==batch.items.keys()==led["files"]["rank"].keys() and led["pin"]==OLD
    evaluator={key:sha(path) for key,path in (("cache",m.cache.__file__),("metrics",m.cache.basic_metrics.__file__),
                                               ("native",P/"vit_parallel4/post/native4.py"))}
    assert list(evaluator.values())==[m.rankwork.CACHE,m.score14.UPSTREAM,m.cache.NATIVE]
    groups=defaultdict(list)
    dest=H/"input"
    dest.mkdir(exist_ok=True)
    inputs={}
    for k in batch.keys:
        r,d=reg[k],batch.items[k]
        groups[r["source"]].append(k)
        x=P/"vit_parallel2/private"/r["stage"]/"x"/(r["key"]+".npy")
        assert sha(x)==r["x"]
        raw=m.B/d["lane"]/(k+".npz")
        assert sha(raw)==d["pred"]
        with np.load(raw,allow_pickle=False) as a:
            j=a["J14"]
        assert j.shape==(r["n"],) and digest(j)==batch.previous(k)["data"]["J14"]["curve"]
        target=dest/(k+".npz")
        if not target.exists():
            export_npz(target,dict(x=np.load(x,allow_pickle=False),J14=j))
        with np.load(target,allow_pickle=False) as a:
            assert a.files==["x","J14"] and digest(a["J14"])==digest(j)
            xpin=digest(a["x"])
            assert xpin==digest(np.load(x,allow_pickle=False))
            assert a["x"].shape==j.shape and np.isfinite(a["x"]).all()
        inputs[k]=dict(bundle=sha(target),n=len(j),j=digest(j),x=xpin)
    sample=set()
    for group in groups.values():
        order=sorted(group,key=lambda k:(reg[k]["n"],k))
        sample.update((order[0],order[-1]))
    roster=seal(H/"roster.json",dict(sample=sorted(sample),truth={k:r["truth"] for k,r in batch.items.items()},
               panels={a:[batch.keys[i] for i in ix] for a,ix in batch.panels.items()},registry=sha(m.B/"registry.json")))
    counts={w:sum(len(t) for d in inputs.values() for v,t in axes(d["n"]) if v==w) for w in (60,240,960)}
    size=sum(counts.values())*3*896*4
    assert shutil.disk_usage(H).free>size+10_000_000_000 and len(groups)==23
    smoke=[min(inputs,key=lambda k:(abs(inputs[k]["n"]-n),k)) for n in (1000,50000)]
    print("COST",counts,size,"repeat",len(sample))
    print("S0",seal(H/"freeze.json",dict(code=code,inputs=inputs,smoke=smoke,method=METHOD,roster=roster,
          weights=WEIGHTS,engine=ENGINE,frame=FRAME,counts=counts,evaluator=evaluator,old=OLD,ledger=LEDGER,
          revision="4d3a393962b334a8e0cb0949065b35c991bd47ce",parent="e9a28c3c8b649f53cb59f62e8bfe5b2d70257dea",
          utc=time.time())))


if __name__=="__main__":
    assert __debug__
    os.umask(0o077)
    freeze()
