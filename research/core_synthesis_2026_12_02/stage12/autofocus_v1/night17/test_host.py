"""Host integration without opening any labels."""
import json,sys,tempfile
from pathlib import Path as P
import numpy as np
sys.path.insert(0,str(P(__file__).resolve().parent))
from bind17 import R,B,H,s,read,unique,verify
sys.path.insert(0,str(B))
import blind870
import rank15,rank17,locate17
sys.path.insert(0,str(R/"night13"))
import alarm13


def reject(fn):
    try:
        fn()
    except (ValueError,KeyError):
        return
    raise AssertionError("negative test accepted")


def main():
    assert __debug__
    items=s.roster(B)
    ref=blind870.backproject()
    groups=set()
    for k,d in items.items():
        with np.load(s.check(B/f"visual/{k}.npz",d["visual"])) as z:
            v=z["d"]
        n=len(v)
        if n in groups:
            continue
        groups.add(n)
        for w in ([240,480] if n>=2640 else [240]):
            size=1+(n-w+w//4-1)//(w//4)
            a=np.arange(size*15,dtype=np.float32).reshape(-1,15)
            assert np.array_equal(s.project(n,w,a),ref(n,w,a))
        for cap in (True,False):
            assert np.array_equal(rank17.smooth(v,cap),rank15.smooth(v,cap))
            for count in (0,n//10,n):
                assert np.array_equal(rank17.views(v,cap,count)[0],alarm13.top(rank15.smooth(v,cap),count))
    x=dict.fromkeys(("d","ink","fine","local","c","c2","deep"),np.zeros(250))
    out,m=rank17.predict(x,dict.fromkeys(("M2","J14","R_TAPER"),x["d"]))
    assert m["duplicate"] and np.array_equal(out["A17"],x["d"])
    x["boxes"]=[]
    assert all(not r["marks"] for r in locate17.review(x,dict(outside=dict(output={},first=None))).values())
    assert locate17.swap(x,[0,61],list(range(0,30,3)),"dual")[1] is None
    reject(lambda:locate17.swap(x,[0,61],[0,4,8,12,60,61,65,69,73,77],"dual"))
    for n in (60,61,62):
        before=np.zeros(250,bool)
        for left in (0,250-n):
            before[:]=False
            before[left:left+n]=True
            assert rank17.covers(before,~before)==(n<61)
    with tempfile.TemporaryDirectory(dir=H) as t:
        p=P(t)/"copy"
        h=s.save(p,dict(a=1))
        p.write_bytes(p.read_bytes().replace(b"1",b"0"))
        reject(lambda:read(p,h))
        reject(lambda:json.loads('{"a":1,"a":1}',object_pairs_hook=unique))
    reject(lambda:verify("rank",s.digest(H/"rank/sealed.json"),dict(list(items.items())[1:])))
    reject(lambda:verify("loc",s.digest(H/"rank/sealed.json"),items))
    print("PASS",len(groups),"distinct lengths; integration, edge cases and 4 seal negatives")


if __name__=="__main__":
    main()
