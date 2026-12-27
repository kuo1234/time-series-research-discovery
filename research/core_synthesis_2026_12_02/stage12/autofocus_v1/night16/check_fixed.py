"""Independent fixed-alpha accounting using the original curves and event IDs."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from native16 import opened,io,HERE,NAMES,prev,require
from base16 import old


def derive(y,z,cap):
    ids = np.cumsum(np.diff(y.astype(int),prepend=0)>0)*y
    longs = set(np.flatnonzero(np.bincount(ids)>=61))-{0}
    for a in NAMES:
        v = old.smooth(z[a],cap)
        mask = v>v.mean()+old.ndtri(.9)*v.std()
        spans = old.runs(mask)
        peaks = [l+np.argmax(v[l:r]) for l,r in spans]
        touches = set(ids[mask]) & longs
        hits = set(ids[peaks]) & longs
        if a=="M2":
            ref,refpeak = touches,hits
        yield a,dict(points=int(mask.sum()),normal=int((mask & ~y).sum()),boxes=len(spans),
                     empty=sum(not y[l:r].any() for l,r in spans),lost_long=len(ref-touches),
                     gain_long=len(touches-ref),lost_peak_long=len(refpeak-hits),gain_peak_long=len(hits-refpeak))


def run(pin,alarm):
    lanes = opened(pin)
    import opening14 as op
    receipt = io.read(HERE/"alarm/private_alarm_receipt.json",alarm)
    require(receipt["pin"]==lanes["rank"],"alarm pin")
    files = io.read(HERE/"rank/sealed.json",lanes["rank"])["files"]
    book = op.load(prev.BOOK)
    count = 0
    for k,_,y,*rest in op.cases(book):
        z = op.array(HERE/f"rank/{k}.npz",files[k]["pred"])
        rows = io.read(HERE/f"alarm/private_a/{k}.json",receipt["files"][k])
        require(rows["book"]==prev.BOOK and rows["pin"]==lanes["rank"],"row header")
        for mode in ("Bi","CAP240"):
            for a,expected in derive(y,z,mode=="CAP240"):
                row = rows["data"][f"{mode}/0.1/{a}/M2"]
                for key,val in expected.items():
                    require(row[key]==val,key)
                count += 1
    require(count==366*34,"fixed coverage")
    print("FIXED",count,"x 8")


if __name__=="__main__":
    run(*sys.argv[1:])
