"""Private index of immutable whole-frame CLS receipts. No GPU, labels or scores."""
import os,sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from blind19 import H,LAYERS,axes,config,features,sha,digest,read,seal,np

if not __debug__:
    raise RuntimeError("Cache verification requires Python assertions")

S0="313d90e007332ed9ff07771e590c867500209e28e8d976926181dc512305007d"
PLAN="4794a36399e5db1bd634ea8c4f75879ee1a48b7e52c3a4d21612ad0878011e08"
INDEX=H/"cls_index_v1.json"


def recipe(cfg):
    return dict(weights=cfg["weights"],engine=cfg["engine"],frame=cfg["frame"],
                extractor=cfg["code"]["night19/gpu19.py"],setup=cfg["code"]["night16_all870/gcache.py"],
                scene=cfg["code"]["night19_plan/scene19.py"],batch=32,widths=[60,240,960],
                stride="half",minimum=24,layers=list(LAYERS),token=0,projected=False,
                dimensions=896,precision="FP32",tf32=False,axis="<i8",input="<f8")


def make_index(cfg,pins):
    signals=defaultdict(list)
    for k,h in sorted(pins.items()):
        d=cfg["inputs"][k]
        info=read(H/"receipts"/(k+".json"),h)
        assert info["input"]==d and info["key"]==k and info["s0"]==S0
        if "peer" in info:
            assert info["peer"]==PLAN
        original=info.get("reused")
        if original:
            assert original!=k and cfg["inputs"][original]["x"]==d["x"]
            source=read(H/"receipts"/(original+".json"),pins[original])
            assert not source["reused"] and source["output"]==info["output"]
            assert (H/"frames"/(k+".npz")).samefile(H/"frames"/(original+".npz"))
        signals[d["x"]].append(dict(key=k,receipt=h,producer="peer" if "peer" in info else "host",
                                    reused=original))
    return dict(version=1,s0=S0,plan=PLAN,recipe=recipe(cfg),signals=signals)


def validate_index(idx):
    assert idx["version"]==1 and idx["s0"]==S0 and idx["plan"]==PLAN
    assert len(idx["signals"])==852 and sum(map(len,idx["signals"].values()))==870
    cfg=config(S0)
    assert idx["recipe"]==recipe(cfg)
    gpu=read(H/"gpu.json",idx["gpu"])
    assert gpu["s0"]==S0 and gpu["receipts"].keys()==cfg["inputs"].keys()
    seen=set()
    for h,rows in idx["signals"].items():
        assert rows
        for row in rows:
            k=row["key"]
            assert k not in seen and cfg["inputs"][k]["x"]==h and gpu["receipts"][k]==row["receipt"]
            seen.add(k)


def load(index_pin):
    idx=read(INDEX,index_pin)
    validate_index(idx)
    return idx


def lookup(idx,expected,x):
    """Get exact frozen CLS by normalized input bytes. Missing => None; bad data => error."""
    assert idx["recipe"]==expected
    assert x.ndim==1 and x.dtype==np.dtype("<f8") and np.isfinite(x).all()
    h=digest(np.ascontiguousarray(x))
    rows=idx["signals"].get(h)
    if not rows:
        return None
    k,pin=rows[0]["key"],rows[0]["receipt"]
    d=read(H/"receipts"/(k+".json"),pin)["input"]
    assert d["x"]==h and d["n"]==len(x)
    return features(k,d,S0,pin)


def by_scale(receipts,device):
    out={}
    for w in ("60","240","960"):
        pairs=[(bool(r.get("reused")),r["scales"][w]) for r in receipts
               if ("peer" in r)==(device=="peer") and w in r["scales"]]
        fresh=[v for hit,v in pairs if not hit]
        images=sum(v["count"] for _,v in pairs)
        computed=sum(v["count"] for v in fresh)
        assert all(v["seconds"]==0 if hit else v["seconds"]>0 for hit,v in pairs)
        out[w]=dict(files=len(pairs),fresh=len(fresh),reused=len(pairs)-len(fresh),
                    images=images,computed=computed,saved=images-computed,
                    seconds=sum(v["seconds"] for v in fresh))
    return out


def build(gpu_pin):
    cfg=config(S0)
    gpu=read(H/"gpu.json",gpu_pin)
    plan=read(H/"peer_plan.json",PLAN)
    peer_pin=sha(H/"peer_done.json")
    peer=read(H/"peer_done.json",peer_pin)
    assert peer["plan"]==PLAN and plan["s0"]==gpu["s0"]==S0
    assert gpu["start"]<peer["start"]<peer["utc"]<gpu["utc"]
    assert plan["host"]==sha(H/"scene_host.py") and plan["code"]["scene_peer.py"]==sha(H/"scene_peer.py")
    assert plan["files"]=={k:cfg[k] for k in ("engine","frame","weights")}
    assert gpu["receipts"].keys()==cfg["inputs"].keys()
    assert peer["files"].keys()<=set(plan["keys"])
    idx=make_index(cfg,gpu["receipts"])
    idx.update(gpu=gpu_pin,peer=peer_pin)
    keys={r["key"]:r["receipt"] for rows in idx["signals"].values() for r in rows if r["producer"]=="peer"}
    assert keys==peer["files"] and len(keys)==gpu["restored"]
    validate_index(idx)
    return seal(INDEX,idx)


if __name__=="__main__":
    os.umask(0o077)
    mode,pin=sys.argv[1:]
    if mode=="build":
        pin=build(pin)
    else:
        assert mode=="verify"
    idx=load(pin)
    cfg=config(S0)
    count=0
    for h,rows in idx["signals"].items():
        for row in rows:
            k=row["key"]
            d=cfg["inputs"][k]
            assert d["x"]==h
            features(k,d,S0,row["receipt"])
            count+=1
    assert count==870
    print("CLS INDEX",pin,len(idx["signals"]),count)
