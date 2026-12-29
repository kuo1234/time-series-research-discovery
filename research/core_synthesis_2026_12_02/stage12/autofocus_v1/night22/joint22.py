"""Build the private LC1 handoff without labels, source, previous outcomes or raw data."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common22 import (H,OLD,env,loc,np,load,arrays,check,stash,write,restrict,
                      frozen,roster,batch,sha,time)
import legal as l
import export_lc1

def axis_pin(n,starts):
    assert len(starts)==len(set(starts))==5 and all(type(a) is int for a in starts)
    return l.digest(["LC1",n,starts,[[a,loc.zoom_start(a,n),a-loc.zoom_start(a,n),61]
                                    for a in sorted(starts)]])

def crop(n,starts,inputs):
    axis_pin(n,starts)
    out={}
    for arm in ("Z21","Z15"):
        zoom={i:z[arm] for i,z in inputs.items()}
        assert all(t.dtype==np.float64 and t.shape==(120,) and np.isfinite(t).all()
                   for t in zoom.values())
        tracks=loc.tracks(n,starts,zoom)
        data=np.stack([tracks[a] for a in sorted(starts)])
        for a,t in zip(sorted(starts),data):
            i=min(n-120,max(0,a-30))
            assert t.shape==(61,) and np.array_equal(t,zoom[i][a-i:a-i+61])
        out[arm.lower()]=data
    return out

def generate(k):
    row=idx[k]
    v=load(OLD/"geometry"/(k+".json"),row["geometry"])
    n=v["case"]["n"]
    starts=v["o"]["starts"]
    assert starts==v["ctx"][:5] and n==row["n"]
    f=l.File(n,tuple(sorted(starts)),tuple(sorted(v["o"]["marks"])),tuple(sorted(v["case"]["anchors"])))
    parts=loc.ctx_windows(n,f.original,starts)
    data={}
    for a in starts:
        i=loc.zoom_start(a,n)
        name=f"{k}_{i}"
        data[i]=arrays(OLD/"base21_read"/(name+".npz"),reads[name]["output"])
    z=crop(n,starts,data)
    meta=dict(key=k,n=n,starts=starts,O=list(f.original),P0=list(f.fixed),
              raw_digest=row["signal"],d0_digest=row["d0"],
              parent_digest=l.digest(["NIGHT21",v["case"]["boxes"],v["first"]]),
              score_digest=l.digest([z["z21"].tolist(),z["z15"].tolist()]),
              axis_digest=axis_pin(n,starts),lc1_digest=f.seal(k,row["signal"],row["d0"]))
    item=target/k
    item.mkdir(exist_ok=True)
    mh=check(item/"manifest.json",meta)
    zh=stash(item/"maps.npz",z)
    result=export_lc1.compute(load(item/"manifest.json",mh),arrays(item/"maps.npz",zh))
    assert [x["k"] for x in result["windows"]]==[len(parts[a]) for a in f.starts]
    assert sum(len(x["checks"]) for x in result["windows"])==25*61
    slots=check(item/"slots.json",result)
    return dict(manifest=mh,maps=zh,slots=slots,priority=[starts.index(a) for a in f.starts],
                quota=[len(parts[a]) for a in f.starts])

def run(pin,workers):
    global idx,reads,target
    env()
    cfg=frozen(pin)
    target=H/"joint_cache"
    target.mkdir(exist_ok=True)
    restrict([H/"blind",OLD/"geometry",OLD/"base21_read",target],
             [OLD/"render",OLD/"rank",OLD/"location",OLD/"historical",OLD/"host.json"])
    idx=roster(cfg)
    reads=load(OLD/"base21_read/done.json",cfg["books"]["base21_read"])["files"]
    assert len(idx)==870 and len(reads)==4350
    proof=batch("joint_cache",pin,sorted(idx),workers,generate)
    book=load(target/"done.json",proof)
    assert len(book["files"])==870 and all(sum(z["quota"])==25 for z in book["files"].values())
    print("LC1 SEALED",write(target/"READY.json",dict(version="LC1",pin=pin,book=proof,
          files=870,windows=4350,pairs=870*25*61,export=cfg["prototype"]["export_lc1.py"],
          legal=cfg["prototype"]["legal.py"],utc=time.time())))

if __name__=="__main__":
    run(*sys.argv[1:])
