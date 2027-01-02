"""D19 reads only pre-existing NIGHT18 evidence and the trusted roster."""
import os,sys,time
from collections import Counter
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parent))
from blind19 import H,P,np,read,seal,sha,config
from freeze19 import OLD,LEDGER,m,Batch
from blind18 import rank17
from alarm18 import restore


def membership(x,order):
    k=max(1,len(x)//100)
    z=-np.sort(-x)
    threshold=z[k-1]
    above=x>threshold
    ties=np.flatnonzero(x==threshold)
    take=k-int(above.sum())
    mass=above.astype(float)
    if order=="share":
        mass[ties]=take/len(ties)
    else:
        mass[(ties if order=="early" else ties[::-1])[:take]]=1.
    assert abs(mass.sum()-k)<1e-7
    thresholds=-np.sort(-m.normalized(x))[np.linspace(0,len(x)-1,250).astype(int)]
    return mass,threshold,thresholds,dict(top=k,top_values=len(np.unique(z[:k])),boundary=len(ties),
        split=int(take<len(ties)),slots=take,thresholds=250,distinct=len(np.unique(thresholds)))


def ties(curves,y):
    result={}
    for order in ("early","late","share"):
        old,_,base,_=membership(curves["J14"],order)
        for a,x in curves.items():
            now,cut,t,r=membership(x,order)
            drop=np.maximum(old-now,0)
            add=np.maximum(now-old,0)
            r.update(exits=drop.sum(),below=drop[x<cut].sum(),tied=drop[x==cut].sum(),
                     normal_entry=add[~y].sum(),normal_exit=drop[~y].sum(),
                     changed_thresholds=int((base!=t).sum()))
            assert abs(r["exits"]-r["below"]-r["tied"])<1e-7 and abs(add.sum()-drop.sum())<1e-7
            result[order+"/"+a]=r
    return result


def transfer(meta,y):
    lo,hi=rank17.runs(y).T
    out={}
    for mode in ("Bi","CAP240"):
        for policy in ("0.1","points"):
            def mask(a):
                return restore(meta["alarm"][mode+"/"+policy+"/"+a]["boxes"],len(y))
            ref,j,r=map(mask,("M2","J14","R18"))
            for unit in ("event","edge"):
                cells=Counter({f"m{a}_j{b}_r{c}":0 for a in range(2) for b in range(2) for c in range(2)})
                parents=rank17.runs(ref) if unit=="edge" else [(0,len(y))]
                for l,u in parents:
                    for i in range(hi.searchsorted(l,side="right"),lo.searchsorted(u)):
                        if hi[i]-lo[i]<61:
                            continue
                        s=slice(max(l,lo[i]),min(u,hi[i]))
                        a,b,c=(int(z[s].any()) for z in (ref,j,r))
                        cells[f"m{a}_j{b}_r{c}"]+=1
                cells["lost"]=cells["m1_j1_r0"]+cells["m0_j1_r0"]
                cells["gain"]=cells["m1_j0_r1"]+cells["m0_j0_r1"]
                out[f"{mode}/{policy}/{unit}"]=cells
    return out


def old_receipt(batch,ledger,k,job):
    r=read(P/"night18"/job/(k+".json"),ledger["files"][job][k])
    assert r["key"]==k and r["pin"]==OLD and r["truth"]==batch.items[k]["truth"]
    assert r["meta"]==batch.files[k]["meta"]
    return r["data"]


def inspect(k):
    start=time.monotonic()
    rank=old_receipt(batch,ledger,k,"rank")
    outside=old_receipt(batch,ledger,k,"loc")["outside"]["W0_M0"]["metrics"]
    y,w=batch.labels(k)
    y=y.astype(bool)
    n=len(y)
    runs=rank17.runs(y)
    sizes=runs[:,1]-runs[:,0]
    group=rank["group"]
    if group=="long":
        group="long1_5" if len(sizes)<=5 else "long6plus"
    binning=dict(length="large" if n>=50000 else "middle" if n>=2640 else "small",
        events=group,positive="p"+str(np.searchsorted([.001,.01,.1],y.mean(),side="right")),
        ratio="r"+str(np.searchsorted([.5,1,2,10],w/np.median(sizes),side="right")),
        target=int(outside["targets"]>0),scales=1+int(n>=3000)+int(n>=12000))
    with np.load(H/"input"/(k+".npz"),allow_pickle=False) as data:
        j=data["J14"]
    assert m.cache.digest(j)==batch.previous(k)["data"]["J14"]["curve"]
    new=batch.new(k)
    test=ties(dict(J14=j,**{a:new[a] for a in ("R18","R18_BAND","R18_WRONG")}),y)
    for a in ("R18","R18_BAND","R18_WRONG"):
        assert test["early/"+a]["exits"]==rank["changes"][a]["top_lost"]
    return dict(bins=binning,ties=test,transfer=transfer(batch.meta(k),y),seconds=time.monotonic()-start,
                base=rank["values"]["J14"]["VUS-PR"],events=len(runs))


def run(pin,workers):
    global batch,ledger
    cfg=config(pin)
    assert cfg["old"]==OLD and cfg["ledger"]==LEDGER
    batch=Batch(OLD)
    ledger=read(P/"night18/public1_ledger.json",LEDGER)
    with ProcessPoolExecutor(int(workers)) as pool:
        data=dict(zip(batch.keys,pool.map(inspect,batch.keys),strict=True))
    for p,v in (("Full822",.66713333),("U350",.69484963),("New472",.64658099)):
        rows=[data[batch.keys[i]] for i in batch.panels[p]]
        score=np.mean([r["base"] for r in rows])
        assert abs(score-v)<5.1e-9
        print(p,len(rows),score)
        if p=="Full822":
            counts=Counter((r["bins"]["length"]=="large",r["bins"]["target"]) for r in rows)
            assert counts[1,1]+counts[1,0]==counts[1,1]+counts[0,1]==125
            print("LONG x OUTSIDE",counts)
    print("D19",seal(H/"d19.json",dict(s0=pin,code=sha(__file__),files=data,utc=time.time())))


if __name__=="__main__":
    assert __debug__
    os.umask(0o077)
    run(*sys.argv[1:])
