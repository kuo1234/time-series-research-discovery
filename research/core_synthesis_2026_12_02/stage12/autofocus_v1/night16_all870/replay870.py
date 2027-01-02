"""Post-opening remeasurement of paid shared windows, independent of Events."""
from collections import Counter
from pathlib import Path
import sys
import time
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from score870 import inputs,registry,io,HERE


def measure(y,boxes,first,starts,marks):
    change = np.diff(np.r_[0,y,0].astype(int))
    left,right = np.flatnonzero(change==1),np.flatnonzero(change==-1)
    assert len(left)==len(right)
    blocked = np.zeros(len(y),bool)
    for l,r in boxes:
        blocked[l:r] = True
    if first is not None:
        blocked[first:first+61] = True
    single = left[(right-left==1)&~blocked[left]]
    used = np.zeros(len(y),bool)
    picked = np.zeros(len(y),bool)
    picked[marks] = True
    assert picked.sum()==len(marks)==5*len(starts)
    seen = np.r_[0,blocked.cumsum()]
    hits = np.r_[0,picked.cumsum()]
    new = ((hits[right]>hits[left])&(seen[right]==seen[left])).sum()
    normal = (picked&~y).sum()
    result = Counter(windows=len(starts),paid=len(marks),normal=int(normal),new=int(new),
                     repeat_global=int(len(marks)-normal-new),shared_windows=0,shared_exact=0,
                     visible_single=0,single=0)
    for l in starts:
        r = l+61
        assert 0<=l<r<=len(y) and not (used[l:r]|blocked[l:r]).any()
        used[l:r] = True
        targets = single[(single>=l)&(single<r)]
        exact = int(picked[targets].sum())
        result.update(shared_windows=int(len(targets)>=2),shared_exact=int(exact>=2),
                      visible_single=len(targets),single=exact)
    assert not (picked&~used).any()
    return result


def run(pin):
    import opening14 as op
    start = time.monotonic()
    rec,cfg = inputs(pin)
    reg = registry()
    labels = io.read(op.VP/"out/REAL_opened.json",rec["truth"])["truth"]
    visual = io.read(HERE/"visual.json",cfg["visual"])
    n = 0
    totals = {}
    for k in sorted(reg,reverse=True):
        row = rec["files"][k]
        name = reg[k]["key"]
        y = op.array(op.VP/f"private/REAL/labels/{name}.npz",labels[name])["y"].astype(bool)
        with np.load(io.check(HERE/f"visual/{k}.npz",visual["files"][k])) as z:
            boxes = z["boxes"]
        plan = io.read(HERE/row["lane"]/f"{k}.json",row["meta"])["outside"]
        path = HERE/f"alarm/{k}.json"
        alarm = io.read(path,io.sha(path))
        assert alarm["pin"]==pin and alarm["truth"]==labels[name] and alarm["pred"]==row["pred"]
        for key,r in alarm["data"]["outside"].items():
            spec = plan["output"].get(key,dict(starts=[],marks=[]))
            counts = measure(y,boxes,plan["first"],spec["starts"],spec["marks"])
            assert all(r[f]==v for f,v in counts.items()),"shared-window replay"
            totals.setdefault(key,Counter()).update(counts)
            n+=1
    assert n==10440 and len(totals)==12
    print("REPLAY",n,time.monotonic()-start,totals["CTX/5"])


if __name__=="__main__":
    assert __debug__
    run(sys.argv[1])
