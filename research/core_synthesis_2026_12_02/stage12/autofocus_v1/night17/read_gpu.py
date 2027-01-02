"""Blind G17 readout. Only lock() joins already sealed development decisions to case types."""
from gpu17 import WORK,g,load,save,probe,code,now,RULES,plateau,P,np,sys,time
from scipy.stats import rankdata

PLAN="04015868186396b9b9fa880faf4b56b2c0d8cfab8f55ef9d4c166c27428fd749"
SMOKE="536c389f41f6f36f66c8cdc93f715c21079a2774dbeb10f047a9523cd893ef47"


def choose(m,u,start):
    ids=np.arange(start,start+61)
    top=ids[m[ids]==m[ids].max()]
    isolated=top[-1]-top[0]<=2 and len(top)==top[-1]-top[0]+1
    def first(pool,mean):
        best=pool[m[pool]==m[pool].max()]
        return int(best[u[best].argmax()] if mean else best[0])
    def greedy(mean):
        i=first(ids,mean)
        return [i,first(ids[abs(ids-i)>=3],mean)]
    early,mean=greedy(False),greedy(True)
    one=mean if isolated else early
    def merit(t):
        i,j=t
        return min(m[i],m[j]),u[i]+u[j],-i,-j
    best=max((tuple(sorted((int(i),first(ids[abs(ids-i)>=3],True)))) for i in top),key=merit)
    pair=sorted(best,key=lambda t:(-m[t],-u[t],t))
    ans={}
    second=g.shared.select(m,np.flatnonzero(abs(np.arange(len(m)-60)-start)>=61),1)[0][0]
    for rule,pts in zip(RULES,(early,mean,one,pair)):
        p=one[0] if rule=="pair" else pts[0]
        alt=np.arange(second,second+61)
        alt=alt[abs(alt-p)>=3]
        t=alt[m[alt]==m[alt].max()]
        tie=t[-1]-t[0]<=2 and len(t)==t[-1]-t[0]+1
        q=first(alt,rule=="mean" or (rule in ("isolated","pair") and tie))
        ans[rule]=[[p+3],[a+3 for a in pts],[p+3,q+3]]
    return dict(start=int(start+3),second=int(second+3),strength=float(m[early[0]]),
                peak=int(m.argmax()+3),choices=ans)


def decisions(maps,test):
    base=g.readout(maps["G16"])["G16"]["start"]-3
    out={}
    for a,v in maps.items():
        ranks=rankdata(v,axis=-1)/v.shape[-1]
        ref=g.readout(v)
        for j,name in enumerate(("G16","L8","L12")):
            m,u=np.median(ranks[:,j],axis=0),ranks[:,j].mean(0)
            for window,start in (("fixed",base),("own",ref[name]["start"]-3)):
                row=choose(m,u,start)
                if window=="own":
                    assert row["choices"]["early"][0]==[ref[name]["point"]] and row["strength"]==ref[name]["strength"]
                if test:
                    for rule in RULES:
                        for count in (1,2):
                            assert plateau(v[None,:,j:j+1],start+3,count,rule)==row["choices"][rule][count-1]
                out[f"{a}/L{4*j+4}/{window}"]=row
    assert len(out)==30
    return out


def blind(panel,pin,lockpin=None):
    cfg=load(WORK/"gpu_plan.json",PLAN)
    assert cfg["code"]==code()
    if panel=="holdout":
        lockrow=load(WORK/"dev_lock.json",lockpin)
        assert lockrow["reader"]==g.digest(P(__file__))
    folder=WORK/panel
    seal=load(folder/"sealed.json",pin)
    assert seal["plan"]==PLAN and seal["files"].keys()==cfg["jobs"][panel].keys()
    dest=folder/"decisions"
    dest.mkdir()
    start=time.monotonic()
    refs={}
    for rev in (False,True):
        for i,k in enumerate(sorted(seal["files"],reverse=rev)):
            path=folder/"maps"/(k+".npz")
            assert g.digest(path)==seal["files"][k]
            with np.load(path) as z:
                data=decisions(dict(z),panel=="smoke" and not rev and i<2)
            target=dest/(k+".json")
            if rev:
                assert data==load(target,refs[k])
            else:
                refs[k]=save(target,data)
    print("READ",panel,save(folder/"read.json",dict(files=refs,seal=pin,reader=g.digest(P(__file__)),
          lock=lockpin,utc=now(),seconds=time.monotonic()-start)))


def lock(smoke,dev):
    cfg=load(WORK/"gpu_plan.json",PLAN)
    reg=load(WORK/"registry.json",cfg["registry"])
    negatives=[]
    for panel,h in (("smoke",smoke),("dev",dev)):
        folder=WORK/panel
        book=load(folder/"read.json",h)
        assert book["reader"]==g.digest(P(__file__)) and book["files"].keys()==cfg["jobs"][panel].keys()
        if panel=="smoke":
            assert book["seal"]==SMOKE
        for k,pin in book["files"].items():
            row=load(folder/"decisions"/(k+".json"),pin)
            if panel=="dev" and reg[k][-1] in ("clean","drift","repeat"):
                negatives.append(row)
    assert len(negatives)==96
    threshold={a:float(np.quantile([v[a]["strength"] for v in negatives],.95,method="higher")) for a in negatives[0]}
    print("LOCK",save(WORK/"dev_lock.json",dict(smoke=smoke,dev=dev,reader=g.digest(P(__file__)),
        plan=PLAN,threshold=threshold,utc=now())))


if __name__=="__main__":
    assert __debug__
    {"blind":blind,"lock":lock}[sys.argv[1]](*sys.argv[2:])
