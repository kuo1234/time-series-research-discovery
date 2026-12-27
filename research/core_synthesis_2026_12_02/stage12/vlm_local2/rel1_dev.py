"""Small REL1 DEV transfer: first measured channel only, no U inference."""
from pathlib import Path
from collections import Counter
from hashlib import sha256
from datetime import datetime, timezone
import csv, os, sys, json
import numpy as np
import pandas as pd
from protocol import digest, load, write

P=Path("private")
DATA=Path(os.environ["DATA"])
def utc():
    return datetime.now(timezone.utc).isoformat()

def fingerprints(x):
    x=np.asarray(x,dtype="<f8")
    z=(x-x.mean())/(x.std() or 1)
    return [sha256(a.tobytes()).hexdigest() for a in (x,x.round(6)+0,z.round(6)+0)]

def select(dev):
    assert not (P/"selection.json").exists()
    candidates=[]
    for r in csv.DictReader((DATA/"meta/M_all.csv").open()):
        if r["in_M_Tuning"]!="1" or r["dataset"] not in {"MITDB","LTDB","SVDB","TAO","OPPORTUNITY"}:
            continue
        path=DATA/"TSB-AD-M"/r["file"]
        assert digest(path)==r["sha256"] and r["rows_dropped"]=="0"
        # Only the first measurement is eligible. Check every sibling for shared parents.
        x=pd.read_csv(path,usecols=list(range(int(r["dims"])))).values.astype(float)
        assert np.isfinite(x).all() and len(x)==int(r["T"])
        candidates.append((r,x))
    seen=set()
    blocked=set()
    def inspect(x):
        if len(x)<128 or not np.isfinite(x).all() or not x.std():
            return
        seen.update(fingerprints(x))
        # Affine-invariant 128-sample anchors checked against every offset.
        for r,a in candidates:
            if r["dataset"]!=source:
                continue
            if r["file"] in blocked:
                continue
            for y in a.T:
                if not y.std():
                    continue
                for u,v in [(x,y),(y,x)]:
                    for j in (0,len(u)//2-64,len(u)-128):
                        t=u[j:j+128]
                        if not t.std() or np.unique(t).size<16:
                            continue
                        if np.sign(np.diff(t)).astype("i1").tobytes() in np.sign(np.diff(v)).astype("i1").tobytes():
                            blocked.add(r["file"])
                            break
    for r in csv.DictReader((DATA/"meta/U_all.csv").open()):
        source=r["dataset"]
        if r["dataset"] in {t["dataset"] for t,_ in candidates}:
            inspect(pd.read_csv(DATA/"TSB-AD-U"/r["file"],usecols=[0]).iloc[:,0].dropna().values.astype(float))
        else:
            seen.update(fingerprints(pd.read_csv(DATA/"TSB-AD-U"/r["file"],usecols=[0]).iloc[:,0].dropna().values))
    for p in dev.rglob("*.npz"):
        with np.load(p) as a:
            seen.update(fingerprints(a["x"]))
    pool=[]
    for r,x in candidates:
        fp=fingerprints(x[:,0])
        if r["file"] in blocked or any(set(fingerprints(y))&seen for y in x.T if y.std()):
            continue
        pool.append(dict(file=r["file"],source=r["dataset"],domain=r["domain"],raw=r["sha256"],fp=fp,
                         rank=sha256(("REL1-dev|"+fp[0]).encode()).hexdigest()))
        seen.update(fp)
    pool.sort(key=lambda r:(r["source"],r["rank"]))
    slots=Counter()
    chosen={}
    for row in pool:
        if slots[row["source"]]<2 and slots[row["domain"]]<3:
            chosen["F%02d"%len(chosen)]=row
            slots.update([row["source"],row["domain"]])
    print("screened",len(candidates),"excluded",len(candidates)-len(pool),"selected",len(chosen),"sources",len({r["source"] for r in chosen.values()}))
    assert chosen
    print("SELECTION",write(P/"selection.json",dict(utc=utc(),chosen=chosen)))

def encode(pin,root):
    import dev_scores as E
    import score_u as U
    import torch
    chosen=load(P/"selection.json",pin)["chosen"]
    assert digest(root/"SEAL.sha256")=="c309fbe4ae51ba69e85821fef769dc676f5cb549631e9b5cddb251f742ad730e"
    E.guard()
    indexes={"Bi":[],"CAP240":[]}
    with torch.inference_mode():
        project=E.m2(root)
        for k,r in chosen.items():
            E.guard()
            path=DATA/"TSB-AD-M"/r["file"]
            assert digest(path)==r["raw"]
            x=pd.read_csv(path,usecols=[0]).iloc[:,0].values.astype(float)
            assert fingerprints(x)==r["fp"]
            d=project(x)
            assert np.isfinite(d).all() and d.shape==x.shape
            for sm,rows in indexes.items():
                b=U.readout(U.smooth(d,sm),d,(),sm,{})["0.1"]
                p=P/(sm+k+".npz")
                with p.open("xb") as f:
                    np.savez(f,trace=x,d=d,parents=np.asarray(b,dtype="<i8").reshape(-1,3))
                rows.append(dict(key=k,file=p.name,sha256=digest(p)))
            print("encoded",len(indexes["Bi"]),flush=True)
    print("BASE",write(P/"base.json",dict(utc=utc(),selection=pin,index={s:write(P/(s+".json"),v) for s,v in indexes.items()})))

if __name__=="__main__":
    assert __debug__ and os.nice(0)==19
    os.umask(0o077)
    if sys.argv[1]=="select":
        select(Path(sys.argv[2]))
    elif sys.argv[1]=="encode":
        encode(sys.argv[2],Path(sys.argv[3]))
