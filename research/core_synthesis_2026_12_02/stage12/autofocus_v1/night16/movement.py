"""Post-announcement, fixed B rank changes; publish only aggregated counts."""
from collections import Counter, defaultdict
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from scipy.ndimage import maximum_filter1d
from native16 import HERE, ROOT, io, opened, prev, require
from base16 import old


def top(v,b):
    mask = np.zeros(len(v),bool)
    mask[np.argsort(-v,kind="stable")[:b]] = True
    return mask


def compare(y,ids,region,zone,a,b,budget,arm,ref):
    before,after = top(a,budget),top(b,budget)
    left,right = before & ~after,after & ~before
    was,now = np.bincount(ids[before],minlength=ids.max()+1),np.bincount(ids[after],minlength=ids.max()+1)
    was[0] = now[0] = 0
    out = Counter(points=budget,enter=int(right.sum()),leave=int(left.sum()),
                  gain=int(((was==0)&(now>0)).sum()),lost=int(((now==0)&(was>0)).sum()),
                  extra_seen=int(np.maximum(now-was,0)[was>0].sum()),
                  unchanged_short=int((left & (region==4) & (arm==ref)).sum()))
    peak = np.zeros(len(y),bool)
    for l,r in old.runs(y):
        if r-l<=60:
            peak[l+np.argmax(ref[l:r])] = True
    out["unchanged_peak"] = int((left & peak & (arm==ref)).sum())
    for tag,index,seen in (("in",right,was),("out",left,now)):
        for i,label in enumerate(("background","gap","edge","core","short")):
            out[tag+"_"+label] = int((index & (region==i)).sum())
        for i,label in enumerate(("edge","core"),2):
            out[tag+"_seen_"+label] = int((index & (region==i) & (seen[ids]>0)).sum())
        for j,cnt in enumerate(np.bincount(zone[index],minlength=6)):
            out[f"{tag}_zone{j}"] = int(cnt)
    require(out["enter"]==out["leave"],"unbalanced")
    return out


def run(pin):
    lanes = opened(pin)
    import opening14 as op
    import stats14
    book = op.load(prev.BOOK)
    files = io.read(HERE/"rank/sealed.json",lanes["rank"])["files"]
    totals,features = defaultdict(Counter),{}
    for k,_,y,*rest in op.cases(book):
        if book["rows"][k]["clean"]:
            continue
        x = io.load(ROOT/"night11",k,book["rows"][k]["blind"])
        curves = op.array(HERE/f"rank/{k}.npz",files[k]["pred"])
        parent = op.curves(book,k)
        _,band = old.support(x)
        f = np.minimum(old.mid(x["fine"]),old.mid(x["local"]))
        lock = ((f>=.975)&(f==maximum_filter1d(f,9,mode="nearest"))) | (curves["J14"]>parent["P1_CORE"])
        near = maximum_filter1d(lock.astype(int),9,mode="constant")
        zone = 3*band.astype(int)+2-near-maximum_filter1d(lock.astype(int),61,mode="constant")
        ids,region,single = stats14.geometry(y)
        lift = curves["R16"]-curves["R_FLOOR"]
        moved = curves["R_SHIFT"]-curves["R_FLOOR"]
        for l,r in old.runs(band):
            require(np.allclose(np.sort(lift[l:r]),np.sort(moved[l:r]),rtol=0,atol=1e-12),"shift mass")
        features[k] = dict(close=bool((np.diff(np.flatnonzero(single))<=60).any()),
                           sparse=bool(ids.max()<=5),moved=int((moved!=lift).sum()),
                           mass=float(np.abs(moved-lift).sum()/2),
                           tied=int(len(lift)-len(np.unique(curves["R16"]))),
                           tiny=sum(int(r-l<121) for l,r in old.runs(band)))
        for mode in ("Bi","CAP240"):
            cap = mode=="CAP240"
            budget = int(old.alarm(curves["M2"],cap).sum())
            for stage in ("raw","smooth"):
                z = {a:old.smooth(curves[a],cap) if stage=="smooth" else curves[a]
                     for a in ("M2","J14","R_FLOOR","R16","R_SHIFT","R_SAFE16")}
                for a,b in (("R16","J14"),("R16","R_FLOOR"),("R16","M2"),("R_SHIFT","R_FLOOR"),("R_SAFE16","M2")):
                    counts = compare(y,ids,region,zone,z[b],z[a],budget,curves[a],curves[b])
                    totals[mode,stage,a,b].update(counts)
    require(len(features)==350,"movement roster")
    print("MOVES",io.save(HERE/"moves.json",dict(pin=pin,features=features,
          totals={"/".join(key):v for key,v in totals.items()})))


if __name__=="__main__":
    run(sys.argv[1])
