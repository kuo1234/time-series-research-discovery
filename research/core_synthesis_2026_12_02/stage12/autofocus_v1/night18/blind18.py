"""NIGHT18 prediction process. Only anonymous images/maps and old blind decisions."""
import hashlib, json, os, sys, time
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import numpy as np
from scipy.special import ndtri

H=Path(__file__).resolve().parent
P=H.parent
sys.path[:0]=[str(P/n) for n in ("night18","night18_plan","night17","night16_plan","night13")]
from bind17 import s, read, B
import rank17, rank18, outside18, bridge18, supply16, rel16, alarm13

D0="b374c56be5cb562ef4237d5c4c29450a8107caff6224b13c4e75877a58e8ddf2"
NEW="R18 R18_UNLOCK R18_SHIFT R18_SMALL R18_BAND R18_WRONG".split()
PRIMARY=["R18-J14:VUS-PR","R18_BAND-J14:VUS-PR","W2_M1-W0_M0:exact_single"]
PLAN="fcc7173c2e71a86e5263057e9f09c8313e4bee2c"

def sha(v):
    return hashlib.sha256(v).hexdigest()

def maps(k,d):
    with np.load(s.check(B/"visual"/(k+".npz"),d["visual"])) as z:
        x=dict(z)
    n=len(x["d"])
    if d["maps"]:
        with np.load(s.check(B/"maps"/(k+".npz"),d["maps"])) as z:
            assert set(z.files)==({"w240","w480"} if n>=2640 else {"w240"})
            x["deep"]=np.minimum.reduce([s.project(n,int(t[1:]),z[t]) for t in z.files])
    for a in ("d","local","fine","ink","c","c2","deep","w2"):
        assert x[a].shape==(n,) and np.isfinite(x[a]).all()
    return x

def choices(x,ref):
    ctx=ref["pools"]["CTX"]
    base=ref["output"]["CTX/5"]
    n=len(x["d"])
    archived=[i for i in ref["pools"]["B16"] if i not in ctx]
    legal,_=supply16.shared.outside(n,x["boxes"],ref["first"])
    blocked=np.zeros(n-60,bool)
    for pos in ctx:
        blocked[max(pos-60,0):pos+61]=True
    novel=legal[~blocked[legal]]
    solo,_=supply16.signals(x)
    def order(v):
        return [supply16.tops(v,novel,b) for b in (True,False)]
    fresh=supply16.alternate(order(solo),min(4,len(ctx)))
    assert len(fresh)==ref["inserted"]["B16"] and archived==fresh[:len(archived)]
    assert len(archived)==min(len(fresh),sum(i<len(ctx) for i in (0,4,6,8)))
    alt={"RAND":supply16.alternate([np.random.default_rng(18).permutation(novel)],len(fresh)),
         "SHIFT":supply16.alternate(order(np.roll(solo,n//2)),len(fresh))}
    def propose(new):
        return outside18.propose(ctx,new,x["ink"],x["fine"],x["local"])
    out=propose(fresh)
    assert out["W0_M0"]==base
    for name,pool in alt.items():
        for a,v in propose(pool).items():
            if a.startswith("W2"):
                out[name+a[2:]]=v
    fixed=[p for p in base["marks"] if not base["starts"][4]<=p<base["starts"][4]+61]
    start=out["W2_M1"]["starts"][-1]
    score=rank18.mid(x["ink"])+.12*np.minimum(rank18.mid(x["fine"]),rank18.mid(x["local"]))
    pts=fixed.copy()
    for p in sorted(range(start,start+61),key=lambda i:-score[i]):
        if len(pts)<25 and all(abs(p-q)>=3 for q in pts):
            pts.append(p)
    reason="no_slot" if len(fixed)==25 else "infeasible" if len(pts)<25 else "ok"
    out["W2_LOCK"]=dict(starts=ctx[:4]+[start],marks=pts) if reason=="ok" else base
    for row in out.values():
        assert len(row["marks"])==25 and np.all(np.diff(sorted(row["marks"]))>=3)
        assert all(any(i<=p<i+61 for i in row["starts"]) for p in row["marks"])
    return dict(old=ctx,fresh=fresh,controls=alt,plans=out,legal=len(novel),reason=reason)

def track(z,base,policy):
    cut=z.mean()+ndtri(1-float(policy))*z.std() if policy[0]=="0" else None
    weight=1.
    if cut is not None:
        mask=z>cut
    else:
        b,m=base
        k=int(m.sum())
        mask=alarm13.top(z,k)
        if policy=="boxes_points":
            z,mask,weight=alarm13.equal_boxes(b,z,mask,k,len(rank17.runs(m)))
    return z,mask,dict(weight=weight,cut=cut,boxes=rank17.runs(mask).tolist(),smooth=sha(z.tobytes()))

def trims(m,other,weak,lock):
    tally=Counter()
    out=m.copy()
    reverse=m.copy()
    for l,r in rank17.runs(m):
        cap=min(5,(r-l)//10)
        tally["budget"]+=2*int(cap)
        if not cap:
            tally["small"]+=1
            continue
        for left in (True,False):
            ids=range(l,l+cap) if left else range(r-1,r-1-cap,-1)
            for i in ids:
                if i in lock or other[i] or not weak[i]:
                    tally["locked" if i in lock else "shared" if other[i] else "strong"]+=1
                    break
                out[i]=False
        # Test contact against the original mask, including adjacent boxes.
        if not rank17.covers(m,out):
            out[l:r]=True
            tally["rollback"]+=1
        left=int(np.argmax(out[l:r]))
        right=int(np.argmax(out[l:r][::-1]))
        accepted=False
        for a in sorted(range(max(0,left+right-cap),min(cap,left+right)+1),key=lambda a:abs(a-right)):
            b=left+right-a
            if any(t in lock for t in (*range(l,l+a),*range(r-b,r))):
                continue
            reverse[l:l+a]=False
            reverse[r-b:r]=False
            if rank17.covers(m,reverse):
                accepted=True
                tally["same"]+=int((left or right) and a==left)
                break
            reverse[l:r]=True
        if not accepted:
            reverse[l:r]=out[l:r]
            tally["fallback"]+=1
    assert rank17.covers(m,out) and rank17.covers(m,reverse) and out.sum()==reverse.sum()
    return dict(counts=tally,trim=rank17.runs(out).tolist(),opposite=rank17.runs(reverse).tolist())

def alarms(curves,x,centers):
    result={}
    masks={cap:rank17.views(curves["M2"],cap) for cap in (False,True)}
    _,_,f,w=rank18.inputs(x,curves["J14"])
    for cap,mode in enumerate(("Bi","CAP240")):
        b=rank17.smooth(curves["M2"],cap)
        mask,peak,raw=masks[cap]
        protected=set(centers)|set(np.flatnonzero(peak|raw))
        result[mode]=trims(mask,masks[not cap][0],(f<.5)&(w<.5),protected)
        for a,v in curves.items():
            z=rank17.smooth(v,cap)
            for policy in ("0.1","0.01","0.001","points","boxes_points"):
                result[f"{mode}/{policy}/{a}"]=track(z,(b,mask),policy)[2]
    return result

def predict(k,d,loc):
    x=maps(k,d)
    with np.load(s.check(B/d["lane"]/(k+".npz"),d["pred"])) as f:
        m,j,t=(f[a] for a in ("M2","J14","R_TAPER"))
    assert np.array_equal(m,x["d"])
    orig=read(B/d["lane"]/(k+".json"),d["meta"])["outside"]
    assert rel16.handoff(x)==orig["handoff"]
    curves,pairs=rank18.predict(x,j)
    assert list(curves)==NEW
    ctx=choices(x,orig)
    boxes=x["boxes"]
    smooth=rank17.smooth(m,False)
    assert np.array_equal(boxes,rank17.runs(smooth>smooth.mean()+ndtri(.9)*smooth.std()))
    p0=[int(a+m[a:b].argmax()) for a,b in boxes]
    assert p0==loc["p0"]
    keep=set(p0+loc["centers"]+ctx["plans"]["W0_M0"]["marks"])
    tracks=dict(raw=m,smooth=smooth,j14=j,taper=t,local=x["local"])
    case=bridge18.build(tracks,boxes,p0,sorted(keep))
    peaks={a:[int(l+v[l:r].argmax()) for l,r in boxes] for a,v in tracks.items()}
    hashes={a:sha(v.astype("<f8").tobytes()) for a,v in tracks.items()}
    h=dict(case=case,seal=bridge18.seal(case),tracks=hashes,peaks=peaks)
    for a in ("stay","other")[:1+case["k"]]:
        assert len(bridge18.apply(case,a,h["seal"]))==len(keep)+case["k"]
    plan=alarms(dict(M2=m,J14=j,**curves),x,loc["centers"])
    return curves,dict(pairs=pairs,ctx=ctx,h=h,alarm=plan,n=len(m),duplicate=np.array_equal(x["c"],x["c2"]))

def one(k):
    curves,detail=predict(k,items[k],d0[k])
    js=dest/(k+".json")
    z=dest/(k+".npz")
    if js.exists():
        assert js.read_bytes()==s.encode(detail)
        with np.load(z) as f:
            assert f.files==NEW and all(f[a].tobytes()==v.tobytes() for a,v in curves.items())
    else:
        with z.open("xb") as stream:
            np.savez(stream,**curves)
        s.save(js,detail)
    return k,dict(meta=s.digest(js),pred=s.digest(z),n=detail["n"],
                  **{a:sha(s.encode(detail[a])) for a in ("h","ctx","alarm","pairs")})

def signature():
    files=[*sorted((P/"night18_plan").glob("*.py")),*sorted((P/"night18_plan").glob("*.md")),
           P/"night18_plan/jobs.csv",H/"blind18.py",H/"export18.py",H/"check18.py",H/"tests18.py",
           P/"night17_plan/seal17.py",P/"night17_plan/rank17.py",P/"night16_plan/supply16.py",
           P/"night13/alarm13.py",P/"night16_plan/rel16.py",P/"night17/bind17.py"]
    return {str(f.relative_to(P)):s.digest(f) for f in files}

def run(name,workers):
    global items,d0,dest
    items=s.roster(B)
    d0=read(H/"d0.json",D0)
    assert items.keys()==d0.keys()
    dest=H/name
    dest.mkdir()
    keys=sorted(items)
    smoke=[keys[0],keys[-1]]
    config=dict(code=signature(),d0=D0,inputs=s.PINS,plan=PLAN,primary=PRIMARY,workers=workers,utc=time.time())
    freeze=s.save(dest/"freeze.json",config)
    print("S0",freeze)
    for k in smoke:
        assert one(k)==one(k)
    print("SMOKE",len(smoke))
    with ProcessPoolExecutor(workers,mp_context=mp.get_context("fork")) as pool:
        files=dict(pool.map(one,keys))
        assert files==dict(pool.map(one,reversed(keys)))
    assert config["code"]==signature()
    for lane in ("h","ctx","alarm","pairs","pred"):
        print(lane,sha(s.encode([files[k][lane] for k in keys])))
    print("S1",s.save(dest/"sealed.json",dict(files=files,freeze=freeze,replayed=len(files),utc=time.time())))

if __name__=="__main__":
    assert __debug__
    os.umask(0o077)
    run(sys.argv[1],int(sys.argv[2]))
