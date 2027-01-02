"""Trusted adapter only. Recover D0 from the sealed visual predictions before inference."""
import gzip, io, os, sys
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent
B=H.parent/"night16_all870"
sys.path[:0]=[str(B),str(H.parent/"night17")]
from bind17 import s,read
import visual870 as v

def export():
    s.check(B/"visual870.py","32a1acb923964c23fbe1b85a84e1d71f5699f7fdc9c5841c37a7864973b7cc35")
    reg=read(B/"registry.json",read(B/"jobs.json",v.INPUT)["registry"])
    old=read(v.VP/"out/REAL_pred.json","a0d75e2940354e9b711d78ea2828ac7b6742214e289f6afa9bd6046824aa6519")["files"]
    items=s.roster(B)
    assert items.keys()==reg.keys()
    out={}
    for k,d in items.items():
        key=reg[k]["key"]
        path=v.VP/"private/REAL/pred"/key
        seal=read(path/"seal.json",old[key])
        blob=s.check(path/"views.pkl.gz",seal["files"]["views.pkl.gz"]).read_bytes()
        data=v.Views(io.BytesIO(gzip.decompress(blob))).load()
        grid=data["grids"]["Bi","0.1"]
        detail=data["detail"]["Bi","0.1","K"]["L4_LOCK2"]
        pts=[int(z[2]) for _,rows in detail for z in rows]
        with np.load(s.check(B/"visual"/(k+".npz"),d["visual"])) as x:
            assert len(x["d"])==seal["T"] and seal["cache"]==reg[k]["maps"]
            win=v.replay(x["d"],x["boxes"],pts,grid,detail)
        out[k]=dict(centers=pts,windows=win,p0=[int(row[2]) for row in grid])
    print("D0",len(out),sum(len(v["centers"]) for v in out.values()),s.save(H/"d0.json",out))

if __name__=="__main__":
    assert __debug__
    os.umask(0o077)
    export()
