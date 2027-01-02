"""Extra contract checks, run before S0. No labels or metrics."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from blind20 import np,p,validate,split,digest,check_keys,check_time
sys.path.insert(0,str(Path(p.__file__).parent))
from check_host import contract,toy


def reject(reason,fn,*args):
    try:
        fn(*args)
    except (ValueError,AssertionError,KeyError):
        print("REJECTED",reason)
        return
    raise RuntimeError(reason)


def scalar(j,f):
    curves,masks,records=contract(j,f)
    validate(j,curves,masks,records)
    for w,r in records.items():
        m=len(j)//w
        sec,anchors=p.geometry(m)
        v=p._unit(f[8][w][::2])
        for t in sorted({1,m//2,m-2,1+int(np.argmin(abs(r["fourth"]-.75*r["typical"])))}):
            pool=[]
            wins=[]
            for g,options in enumerate(anchors):
                if abs(g-sec[t])<2:
                    continue
                d=[(round(sum(float(np.dot(v[t+h]-v[s+h],v[t+h]-v[s+h])) for h in (-1,1))/4,12),s)
                   for s in options]
                wins.append(min(d))
                pool.extend(cost for cost,_ in d)
            best=sorted(wins)[:4]
            assert abs(np.median(pool)-r["typical"][t-1])<=2e-12
            assert abs(best[-1][0]-r["fourth"][t-1])<=2e-12
            assert [s for _,s in best]==r["ref"][t-1].tolist()
            v[t]*=-1
            assert np.array_equal(p.retrieve(v,np.array([t]),sec,anchors)[0][0],r["ref"][t-1])
            v[t]*=-1


def negative():
    j=np.arange(2880,dtype=float)
    d=dict(J14=j)
    for l in (4,8,12):
        d[f"w60_l{l}"]=np.full((95,896),l,dtype="f4")
    pins={a:digest(v) for a,v in d.items()}
    _,f=split(d,pins)
    for name in ("x","identity","y"):
        reject("extra "+name,split,{**d,name:j},pins)
    reject("other file",split,dict(d,J14=j+1),pins)
    reject("wrong layer",split,dict(d,w60_l8=d["w60_l4"]),pins)
    reject("digest",split,d,dict(pins,J14="0"*64))
    reject("missing frame",p.predict,j,{**f,8:{60:f[8][60][1:]}})
    reject("zero CLS",p.predict,j,{**f,8:{60:f[8][60]*0}})
    reject("NaN",p.predict,j*np.nan,f)
    reject("missing key / deleted abstention",check_keys,set(range(870)),set(range(869)))
    reject("opening before seal",check_time,2,1)
    y,m,r=p.predict(j,f)
    assert np.array_equal(r[60]["ref"][0],[13,19,25,31])
    reject("arm missing",validate,j,dict(list(y.items())[1:]),m,r)
    reject("wrong shift",validate,j,y,dict(m,R_SHIFT=~m["R_SHIFT"]),r)
    reject("rewired original",validate,j,y,m,{60:dict(r[60],rewired=r[60]["ref"])})
    from blind19 import check_cls
    reject("half-window offset",check_cls,len(j),60,np.arange(1,96)*30,d["w60_l4"],pins["w60_l4"])
    for w in p.WIDTHS:
        for n in (48*w-1,48*w,48*w+1):
            frames={l:{v:np.ones((n//(v//2)-1,896),"f4") for v in p.WIDTHS
                       if n//(v//2)-1>=24} for l in f}
            assert (w in p.predict(np.ones(n),frames)[2])==(n>=48*w)
    print("PASS ties, constant, thresholds ±1")


if __name__=="__main__":
    toy()
    negative()
