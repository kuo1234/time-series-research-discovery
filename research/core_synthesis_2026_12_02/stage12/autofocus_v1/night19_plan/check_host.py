"""Host-only spot checks against real CLS exports. No opening or metric evaluation."""
import sys
from pathlib import Path
import numpy as np
from scene19 import WIDTHS, schedule, states, rarity, predict


def check(path):
    with np.load(Path(path), allow_pickle=False) as f:
        j = f["j14"]
        frames = {w:f["w"+str(w)] for w in WIDTHS if len(schedule(len(j),w))>=24}
    a,count = predict(j,frames)
    b,replay = predict(j,dict(reversed(list(frames.items()))))
    assert len(a)==8 and np.array_equal(count,replay)
    for name,v in a.items():
        assert v.shape==j.shape and np.all(np.isfinite(v)) and np.array_equal(v,b[name])
    assert np.allclose(a["O19"][count==0],(.75*a["J_RANK"]+.125)[count==0])
    for z in frames.values():
        z = np.asarray(z,dtype=float)
        q = states(z/np.linalg.norm(z,axis=1,keepdims=True))
        for vec,dim in ((q[2:-2,0],8),(q[2:-2,0]+8*q[:-4,0],64)):
            hits,n = rarity(vec,dim)
            for t in (0,1,len(vec)//2,len(vec)-2,len(vec)-1):
                valid = abs(np.arange(len(vec))-t)>=6
                assert n[t]==valid.sum() and hits[t]==(valid & (vec==vec[t])).sum()
    print("checked",len(j),"points",len(frames),"scales")


if __name__=="__main__":
    if not __debug__ or len(sys.argv)<2:
        raise SystemExit("python3 -B check_host.py PRIVATE_EXAMPLE.npz [...]")
    for item in sys.argv[1:]:
        check(item)
