"""Separate opening after checking all prediction hashes; no identity inputs."""
import os,sys,time,secrets
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from blind18 import H,P,s,sha,read,signature,PRIMARY,PLAN,NEW,D0,B
import numpy as np

def opening(batch,seal):
    root=H/batch
    prior=read(root/"sealed.json",seal)
    cfg=read(root/"freeze.json",prior["freeze"])
    assert cfg["primary"]==PRIMARY and cfg["code"]==signature() and cfg["plan"]==PLAN
    assert cfg["utc"]<prior["utc"]<time.time() and cfg["inputs"]==s.PINS
    assert cfg["d0"]==s.digest(H/"d0.json")==D0
    files=prior["files"]
    assert files.keys()==s.roster(B).keys() and prior["replayed"]==870
    cases=[]
    for k,row in sorted(files.items()):
        obj=read(root/(k+".json"),row["meta"])
        for a in ("h","alarm","pairs","ctx"):
            assert sha(s.encode(obj[a]))==row[a]
        with np.load(s.check(root/(k+".npz"),row["pred"])) as z:
            assert z.files==NEW
            for a in NEW:
                v=z[a]
                assert v.dtype==np.float64 and v.shape==(row["n"],) and np.isfinite(v).all()
        cases.append((k,row["h"],obj["h"]["case"]["k"]))
    ids={secrets.token_hex(16):k for k,_,_ in cases}
    assert len(ids)==870
    qid=s.save(H/"qid.json",ids)
    brief=dict(files=len(cases),eligible=sum(r[2] for r in cases),
               ordered=sha(s.encode(cases)),qid_manifest=qid)
    print("H18",brief)
    stamp=dict(s0=prior["freeze"],s1=seal,batch=batch,start=cfg["utc"],end=prior["utc"],
               h18=brief,primary=PRIMARY,plan=PLAN,utc=time.time(),checker=s.digest(Path(__file__)))
    print("S2",s.save(H/"opened.json",stamp))

if __name__=="__main__":
    assert __debug__
    os.umask(0o077)
    opening(*sys.argv[1:])
