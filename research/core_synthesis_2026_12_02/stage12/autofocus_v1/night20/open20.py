"""Independent pre-opening inspection of every input, axis, prediction and mask."""
import sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from blind20 import H,P,env,check_keys,check_time,read,sha,seal,inputs,unpack,validate,np,digest,p,NEW
from prepare20 import METHOD,signature,AUDIT,OLD,PLAN,INDEX


def chain(s0,s1):
    cfg=read(H/"freeze.json",s0)
    ex=read(H/"export.json",cfg["export"])
    r=read(H/"curves/blind.json",s1)
    assert cfg["code"]==signature() and cfg["env"]==env() and cfg["method"]==METHOD
    assert cfg["revision"]==PLAN and cfg["audit"]==AUDIT and ex["cache"]==INDEX
    assert cfg["index"]==r["index"]==ex["index"] and r["s0"]==s0
    check_time(ex["start"],ex["utc"],cfg["utc"],r["start"],r["utc"])
    return cfg,ex,r


def inspect(s0,s1):
    cfg,ex,r=chain(s0,s1)
    index=read(H/"blind_inputs.json",cfg["index"])
    check_keys(index,r["files"])
    for root in ("curves","input"):
        check_keys(index,[f.stem for f in (H/root).glob("*.npz")])
    for k,d in index.items():
        rec=r["files"][k]
        assert rec["bundle"]==d["bundle"]
        j,frames=inputs(k,d)
        for bank in frames.values():
            for w,v in bank.items():
                assert v.shape==(len(np.arange(0,len(j)-w+1,w//2)),896) and v.dtype==np.float32
        y,m,logs=unpack(k,rec)
        validate(j,y,m,logs)
        for a,v in y.items():
            assert digest(p.edit(j,m[a],-1 if a[0]=="R" else 1))==digest(v)
    assert chain(s0,s1)==(cfg,ex,r)
    print("S2",seal(H/"opened.json",dict(s0=s0,s1=s1,keys=len(index),arms=NEW,utc=time.time())))


if __name__=="__main__":
    env()
    inspect(*sys.argv[1:])
