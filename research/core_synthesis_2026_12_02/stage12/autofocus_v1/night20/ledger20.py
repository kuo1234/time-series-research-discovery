"""Join score receipts by file and curve before any panel aggregation."""
import sys,time,resource
from pathlib import Path
from collections import defaultdict,Counter
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parent))
from native20 import H,P,OLD,NEW,CHECK,Batch,rank19,native19,m,np,sha,read,digest,seal,allocation,load_work,env
from shadow20 import legacy,LEVELS,POOLS,ARMS
from blind20 import check_keys
import shadow20,d20


def score_receipt(root,k,a,op,work,truth,h):
    tag=k+"-"+a
    path=root/"scores"/(tag+".json")
    pin=sha(path)
    r=read(path,pin)
    assert (r["tag"],r["pin"],r["work"],r["truth"],r["curve"])==(tag,op,work,truth,h)
    assert max(r["errors"])<=1e-9 and set(r["metrics"])==m.cache.native_keys
    assert np.isfinite(list(r["metrics"].values())).all()
    return r,pin


def match(ref,curve,other):
    assert curve.dtype==other.dtype==np.float64 and curve.tobytes()==other.tobytes()
    assert ref["curve"]==digest(curve)


def library(values,proof,prior):
    out={}
    for name,add in POOLS.items():
        arms=rank19.BEFORE+add
        previous=set(arms)
        for j,level in enumerate(LEVELS):
            ok=[a for a in arms if proof[a][j]]
            assert "M2" in ok and set(ok)<=previous
            previous=set(ok)
            a=max(ok,key=lambda u:values[u]["VUS-PR"])
            key=name+"/"+level
            out[key]=dict(winner=a,eligible=len(ok),score=values[a]["VUS-PR"])
            if j<5 and name in ("old20","add_six"):
                assert out[key]==prior[key],(key,out[key],prior[key])
    return out


def inspect(k):
    start=time.process_time()
    truth=b.items[k]["truth"]
    y,w,x=b.all_old(k)
    curves={legacy(a):v for a,v in x.items()}
    curves.update(b.fresh(k)[0])
    assert list(curves)==ARMS and len(curves)==46
    original=b.previous(k)["data"]
    older=b.previous_rank(k)["source"]
    prior=b.rank19(k)["data"]
    known={}
    values,errors,status,shared,constant,receipts,replay={},{},{},{},{},{},{}
    assert jobs[k]==list(allocation(b,k))
    old_work="aac8a1ec177a2710cff24dfbd7db04c339c82726baa012ffabf3fe4a3e4ddd78"
    costs=Counter()
    peak=0
    for a,v in curves.items():
        oldname="R_SHIFT" if a=="R_SHIFT_legacy" else a
        h=digest(v)
        if a not in NEW:
            if oldname in original:
                r=original[oldname]
            elif oldname in native19.NEW:
                r,_=score_receipt(OLD,k,oldname,b.audit["s2"],b.audit["work"],truth,h)
            elif older[oldname]=="fresh":
                r,_=score_receipt(P/"night18",k,oldname,native19.OLD,old_work,truth,h)
            else:
                other,r=known[h]
                match(r,v,curves[other])
            status[a]="legacy"
            assert r["curve"]==h and all(r["metrics"][f]==z for f,z in prior["values"][oldname].items())
            errors[a]=prior["errors"][oldname]
            if r["metrics"]["AP"]>1:
                rank19.validate_metrics(r["metrics"],r["opt"],r["metrics"]["Standard-F1"],y,m.normalized(v))
        elif h in known:
            other,r=known[h]
            match(r,v,curves[other])
            status[a]="shared"
            shared[a]=other
            errors[a]=errors[other]
        else:
            r,receipts[a]=score_receipt(H,k,a,b.pin,work,truth,h)
            status[a]="fresh"
            z=m.normalized(v)
            point=m.cache.basic_metrics.basic_metricor().metric_PointF1(y,z,preds=None)
            errors[a]=max(rank19.validate_metrics(r["metrics"],r["opt"],point,y,z))
        known.setdefault(h,(a,r))
        values[a]={f:r["metrics"][f] for f in ("VUS-PR","AP","Standard-F1")}
        constant[a]=int(not np.ptp(v))
    if k in b.repeat:
        for a in reversed(CHECK):
            name="repeat-"+a
            h=digest(curves[a])
            ref=known[h][1]
            r,receipts[name]=score_receipt(H,k,name,b.pin,work,truth,h)
            errors_again={f:abs(r["metrics"][f]-z) for f,z in ref["metrics"].items()}
            errors_again["opt"]=abs(r["opt"]-ref["opt"])
            assert max(errors_again.values())<=1e-9
            replay[a]=errors_again
    assert set(receipts)=={a for a,_ in jobs[k]} and max(errors.values())<=1e-9
    for a,pin in receipts.items():
        r=read(H/"scores"/(k+"-"+a+".json"),pin)
        i=r["peer"]
        assert i==2 or i in b.owners[k]
        assert r["env"]==b.audit["environments"][str(i)]
        costs[f"{i}_seconds"]+=r["seconds"]
        costs[f"{i}_"+("repeat" if a.startswith("repeat-") else "fresh")]+=1
        peak=max(peak,r["rss"])
    al=read(H/"alarm"/(k+".json"),books["alarm"]["files"][k])
    assert al["key"]==k and al["production"]==b.files[k]["meta"] and al["pred"]==b.v20[k]["pred"]
    oracle=library(values,al["proof"],prior["oracle"])
    ed=read(H/"d_new"/(k+".json"),books["d_new"]["files"][k])["data"]["edits"]
    for a in NEW:
        if not ed[a]["changed"]:
            assert values[a]==values["J14"] and digest(curves[a])==digest(curves["J14"])
    path=H/"rank"/(k+".json")
    data=dict(values=values,errors=errors,status=status,shared=shared,constant=constant,oracle=oracle,
              replay=replay,cost=costs,peak=peak)
    m.prior.write(path,dict(pin=b.pin,work=work,key=k,truth=truth,receipts=receipts,data=data,
        cpu=time.process_time()-start,rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    return k,sha(path)


def run(pin,workpin,workers):
    global b,jobs,work,books
    start=time.time()
    b=Batch(pin)
    work=workpin
    assert sha(P/"night18/work.json")=="aac8a1ec177a2710cff24dfbd7db04c339c82726baa012ffabf3fe4a3e4ddd78"
    jobs=defaultdict(list)
    for k,a,h,_ in load_work(b,work):
        jobs[k].append((a,h))
    expected={k+"-"+a for k,rows in jobs.items() for a,h in rows}
    assert expected=={f.stem for f in (H/"scores").glob("*.json")}
    pins={name:sha(H/(name+".json")) for name in ("d_old","d_new","alarm")}
    books={}
    for name,h in pins.items():
        book=books[name]=read(H/(name+".json"),h)
        assert book["pin"]==(b.audit["s2"] if name=="d_old" else pin)
        assert book["code"]==sha(shadow20.__file__ if name=="alarm" else d20.__file__)
        check_keys(b.keys,book["files"])
        check_keys(b.keys,[f.stem for f in (H/name).glob("*.json")])
    (H/"rank").mkdir()
    with ProcessPoolExecutor(int(workers)) as pool:
        files=dict(pool.map(inspect,sorted(b.keys,key=lambda k:-b.items[k]["n"])))
    print("LEDGER",seal(H/"ledger.json",dict(pin=pin,work=work,code=sha(__file__),books=pins,
          files=files,start=start,utc=time.time())))


if __name__=="__main__":
    env()
    run(*sys.argv[1:])
