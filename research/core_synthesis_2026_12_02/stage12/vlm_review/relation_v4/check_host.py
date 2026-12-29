"""Check real sealed envelopes before opening. Reads no event labels."""
import sys
import numpy as np
from slate4 import build, combine, feasible, project, consensus


def check(fname):
    with np.load(fname,allow_pickle=False) as r:
        args = [r[k].copy() for k in ("starts","marks","ink","fine","local")]
    for lock in (False, True):
        rows = build(*args,lock=lock)
        assert rows == build(*args,lock=lock)
        old = tuple(sorted(map(int,args[1])))
        assert combine(rows,[0]*5)==old
        valid = dict(feasible(rows))
        assert 1<=len(valid)<=243
        for key in ("vit","local"):
            ids,points = project(rows,[r[key] for r in rows])
            assert valid[ids]==points
        for r in rows:
            before,*rest = r["choices"]
            for proposal in rest:
                assert len(set(proposal)-set(before))<=2
                if lock and before:
                    assert {min(before),max(before)}<=set(proposal)
        print("locked",lock,"eligible windows",sum(len(r["choices"])>1 for r in rows),"feasible",len(valid))


def parser():
    for k in (2,3):
        for i in range(k):
            receipts = []
            for name in ("F0","F1","R0","R1"):
                ix = list(range(k))
                if name.endswith("1"):
                    ix = ix[1:]+ix[:1]
                receipts.append((name,ix,"stop",'{"pick":"%s"}' % "ABC"[ix.index(i)]))
            assert consensus(receipts,k)==(i,"agree")
            receipts[-1] = (*receipts[-1][:3],'{"pick":"A","pick":"B"}')
            assert consensus(receipts,k)==(0,"invalid")


if __name__=="__main__":
    if not __debug__ or len(sys.argv)<2:
        raise SystemExit("python3 -B check_host.py PRIVATE.npz [...]")
    parser()
    for arg in sys.argv[1:]:
        check(arg)
