"""Independent S2 process. Only after this receipt may scoring read labels."""
import os,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from blind19 import H,NEW,LAYERS,config,read,sha,digest,seal,check_time,np


def open_batch(s0,s1):
    cfg=config(s0)
    blind=read(H/"blind.json",s1)
    gpu=read(H/"gpu.json",blind["gpu"])
    assert blind["s0"]==gpu["s0"]==s0
    check_time(cfg["utc"],gpu["start"],gpu["utc"],blind["start"],blind["utc"])
    keys=set(cfg["inputs"])
    assert len(keys)==870 and keys==gpu["receipts"].keys()==blind["files"].keys()
    for root,suffix in (("input","npz"),("frames","npz"),("receipts","json"),("curves","npz")):
        assert {f.stem for f in (H/root).glob("*."+suffix)}==keys
    for k in sorted(keys):
        d=cfg["inputs"][k]
        n=d["n"]
        r=blind["files"][k]
        assert r["receipt"]==gpu["receipts"][k]
        rec=read(H/"receipts"/(k+".json"),r["receipt"])
        assert rec["s0"]==s0 and rec["key"]==k and rec["input"]==d
        assert sha(H/"input"/(k+".npz"))==d["bundle"]
        assert sha(H/"frames"/(k+".npz"))==rec["output"]
        path=H/"curves"/(k+".npz")
        assert sha(path)==r["pred"]
        mask=np.zeros(n,dtype=np.uint8)
        for w in (60,240,960):
            count=n//(w//2)-1
            if count<24:
                assert str(w) not in rec["scales"]
                continue
            stage=rec["scales"][str(w)]
            assert stage["count"]==count and set(stage["cls"])==set(map(str,LAYERS))
            assert digest(np.arange(count)*(w//2))==stage["axis"]
            mask[3*w//2:(count-2)*w//2]+=1
        with np.load(path,allow_pickle=False) as arr:
            assert arr.files==NEW+["support"] and set(arr.files)==set(r["digest"])
            for a in arr.files:
                z=arr[a]
                assert z.shape==(n,) and digest(z)==r["digest"][a] and np.isfinite(z).all()
                if a=="support":
                    assert np.array_equal(mask,z)
                else:
                    assert z.dtype==np.float64 and z.min()>=0 and z.max()<=1
    assert config(s0)==cfg and sha(H/"blind.json")==s1
    print("S2",seal(H/"opened.json",dict(s0=s0,s1=s1,keys=len(keys),arms=NEW,
          check=sha(__file__),isolation=sha(H/"isolated19.py"),utc=time.time())))


if __name__=="__main__":
    assert __debug__
    os.umask(0o077)
    open_batch(*sys.argv[1:])
