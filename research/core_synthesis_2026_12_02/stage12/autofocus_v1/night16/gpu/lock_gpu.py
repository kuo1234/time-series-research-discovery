"""Preflight against the two previous synthetic generators, then pin DEV."""
from pathlib import Path
import sys
import json
import numpy as np
import run_gpu as r
from run_gpu import g, ROOT, HERE

sys.path.insert(0,str(ROOT/"night14"/"gpu"))
import p3
import gpu15

def history():
    old = [z for _,_,_,_,z,_,_ in p3.jobs()]
    for seed in [*range(15000,15009),*range(15101,15121)]:
        old.extend(z for s in (-1,1) for _,_,z,_,_ in gpu15.panel(seed,s))
    parents = [x for seeds in r.SEEDS.values() for seed in seeds
               for k,x,_,_ in g.fixtures(seed) if k[2:]==(-1,"clean")]
    assert len(parents)==58
    # A shared segment of >=119 samples contains one aligned 60-sample block.
    # Include every historical offset; compare exact, rounded and affine signatures.
    def signatures(block):
        scale = np.ptp(block,axis=1)
        v = block[scale>0]
        norm = (v-v.mean(1)[:,None])/scale[scale>0,None]
        for x in (v,v.round(6),norm.round(6)):
            yield np.ascontiguousarray(x).view("V480").ravel()
    index = {}
    for i,x in enumerate(parents):
        for j,group in enumerate(signatures(x[:2880].reshape(-1,60))):
            for val in group:
                assert index.setdefault((j,bytes(val)),i)==i
    for i,x in enumerate(parents+old):
        for j,group in enumerate(signatures(np.lib.stride_tricks.sliding_window_view(x,60))):
            for val in group:
                assert index.get((j,bytes(val)),i)==i
    return dict(old=len(old),parents=len(parents),overlap=0,
                generators={k.__name__:g.digest(Path(k.__file__)) for k in (p3,gpu15)})

def checked(work,n,data):
    f,b = data["costs"]
    assert f["pin"]==b["pin"] and f["end"]<=b["start"]
    for x in (f,b):
        assert g.digest(work/n/(x["direction"]+".json"))==x["pin"]
    records = json.loads((work/n/"forward.json").read_text())
    assert len(records)==24*len(r.SEEDS[n])
    return records

def lock(work,pin):
    assert g.digest(work/"dev.json")==pin
    data = json.loads((work/"dev.json").read_text())
    assert data["state"]["code"]==r.code()
    for n in ("smoke","dev"):
        records = checked(work,n,data[n])
    cases = [(k,records[str(k)]["full"],p) for s in r.SEEDS["dev"] for k,_,p,_ in g.fixtures(s)]
    for a in r.ARMS:
        values = sorted(x[a]["strength"] for k,x,_ in cases if k[-1]=="clean")
        assert len(values)==32 and values[30]==data["dev"]["thresholds"][a]
    hits = data["dev"]["hits"]
    approved = sum(x["G16"]["strength"]>data["dev"]["thresholds"]["G16"] and
                   x["G16"]["point"]==p for k,x,p in cases if k[-1]=="single")
    data.update(history=history(),dev_pin=pin,accepted_single=approved,
                primary="positive" if all(hits["G16"]>hits[a] for a in r.REFS) else "no_advantage",
                analysis={name:g.digest(HERE/name) for name in ("lock_gpu.py","export_gpu.py")})
    data["locked"]=r.now()
    assert data["utc"]<data["locked"]
    print(data["locked"],data["primary"],approved,data["history"],r.save(work/"lock.json",data))

if __name__=="__main__":
    lock(Path(sys.argv[1]),sys.argv[2])
