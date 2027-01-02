"""Reconstruct the complete per-file ledger, including independently replayed extrema."""
import math,os,sys,time
from collections import Counter,defaultdict
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parent))
from native19 import (Open,H,ARMS,CHECK,LEGACY,NEW,allocation,load_work,
                      old_receipt,read,sha,digest,seal,m,np)
from blind19 import axes,scene
from rankcheck18 import OLDPOOL,ceiling
from blind18 import rank17
from scipy.stats import rankdata
import alarm19

RANK=H/"rank_checked"
BEFORE=OLDPOOL+("R18","R18_BAND")
POOLS=dict(old20=(),add_O=("O19",),add_S=("S19",),add_O_only=("O_ONLY",),
           add_S_only=("S_ONLY19",),add_layers=("O19","O19_L4","O19_L8"),
           add_both=("O19","S19"),add_six=("O19","S19","O_ONLY","S_ONLY19","O19_L4","O19_L8"))


def positions(y,curves):
    runs=rank17.runs(y.astype(bool))
    lo,hi=runs.T
    size=hi-lo
    idx=(lo+hi-1)//2
    checks={}
    j=scene.mid(curves["J14"])
    for a in ("O19","S19","O_ONLY","S_ONLY19","B19","SX19","F19"):
        u=scene.mid(curves[a])
        for w,starts in axes(len(y)):
            boundary=(lo<starts[2]+w//2)|(hi>starts[-3]+w//2)
            ratio=np.searchsorted([1,5,17,65],size/w,side="right")
            for b in (0,1):
                for i in range(5):
                    g=(boundary==b)&(ratio==i)
                    center=idx[g]
                    ends=np.r_[lo[g],hi[g]-1]
                    checks[f"{a}/{w}/{b}/{i}"]=dict(events=int(g.sum()),center=u[center].sum(),
                        ends=u[ends].sum()/2,center_delta=(u[center]-j[center]).sum(),
                        ends_delta=(u[ends]-j[ends]).sum()/2,contains_long=int((g&(size>60)).sum()))
    return checks


def correlations(curves):
    result={}
    for a,b in (("O19_L4","O19"),("O19_L8","O19"),("O19_L4","O19_L8"),("O19","S19")):
        for mixed in (True,False):
            def ranks(arm):
                x=curves[arm]
                if not mixed:
                    x=(x-.75*curves["J_RANK"])*4
                return rankdata(x)
            u,v=ranks(a),ranks(b)
            r=np.corrcoef(u,v)[0,1] if np.ptp(u) and np.ptp(v) else None
            result[f"{a}/{b}/"+("mix" if mixed else "residual")]=r
    return result


def validate_metrics(v,opt,point,y,score):
    if v["AP"]==np.nextafter(1.,2.):
        # A perfect ranking can sum to one ULP above 1 in binary64.
        # Use compensated summation for the bounds check only; keep the receipt.
        from sklearn.metrics import precision_recall_curve
        assert v["AUC-PR"]==v["AP"] and score[y==1].min()>score[y==0].max()
        precision,recall,_=precision_recall_curve(y,score)
        terms=-np.diff(recall)*precision[:-1]
        exact=math.fsum(terms)
        assert np.sum(terms)==v["AP"] and exact==1.
        v=dict(v,AP=exact)
    return m.validate(v,opt,point,m.cache.native_keys)


def inspect(k):
    start=time.monotonic()
    d=batch.items[k]
    prior=batch.previous_rank(k)
    y,w,old=m.arrays(k,d)
    old.update(batch.new(k))
    assert list(old)==LEGACY and all(old[a].shape==y.shape for a in old)
    new=batch.predictions(k)
    j=old["J14"]
    assert digest(j)==batch.cfg["inputs"][k]["j"] and np.array_equal(scene.mid(j),new["J_RANK"])
    assert np.array_equal(scene.mid(new["J_RANK"]),new["J_RANK"])
    values=prior["values"]
    errors=prior["errors"]
    original=batch.previous(k)["data"]
    for a,v in original.items():
        assert digest(old[a])==v["curve"] and all(v["metrics"][f]==s for f,s in values[a].items())
    known={}
    for a,z in old.items():
        known.setdefault(digest(z),a)
    status={a:"legacy" for a in LEGACY}
    assert [(a,h) for a,h,_ in jobs[k]]==list(allocation(batch,k))
    receipts={}
    costs=Counter()
    participants={}
    for a,h,_ in jobs[k]:
        tag=k+"-"+a
        path=H/"scores"/(tag+".json")
        r=read(path,sha(path))
        peer=r["peer"]
        assert r["pin"]==batch.pin and r["work"]==workpin and r["truth"]==d["truth"]
        assert r["tag"]==tag and r["curve"]==h and (peer==2 or peer in batch.owners[k])
        assert max(r["errors"])<=1e-9 and set(r["metrics"])==m.cache.native_keys
        assert np.isfinite(list(r["metrics"].values())).all()
        costs[f"{peer}_seconds"]+=r["seconds"]
        costs[f"{peer}_"+("repeat" if a.startswith("repeat-") else "fresh")]+=1
        participants[peer]=r["env"]
        receipts[a]=r
    replay={}
    for a,x in new.items():
        h=digest(x)
        if h in known:
            other=known[h]
            assert np.array_equal(x,old[other] if other in old else new[other])
            values[a]=values[other]
            errors[a]=errors[other]
            status[a]="shared"
            assert a not in receipts
        else:
            status[a]="fresh"
            r=receipts[a]
            score=m.normalized(x)
            point=m.cache.basic_metrics.basic_metricor().metric_PointF1(y,score,preds=None)
            errors[a]=max(validate_metrics(r["metrics"],r["opt"],point,y,score))
            values[a]={f:r["metrics"][f] for f in values["J14"]}
            known[h]=a
    if k in batch.repeat:
        for a in CHECK:
            other=known[digest(j if a=="J14" else new[a])]
            r=receipts["repeat-"+a]
            ref=original.get(other,receipts.get(other))
            if ref is None:
                h=r["curve"]
                v=next(t for t,x in batch.new(k).items() if digest(x)==h and prior["source"][t]=="fresh")
                path=batch.root.parent/"scores"/(k+"-"+v+".json")
                ref=read(path,sha(path))
                assert ref["truth"]==d["truth"] and ref["curve"]==h
            assert r["curve"]==ref["curve"]
            delta={f:abs(r["metrics"][f]-v) for f,v in ref["metrics"].items()}
            delta["opt"]=abs(r["opt"]-ref["opt"])
            assert max(delta.values())<=1e-9
            replay[a]=delta
    assert set(values)==set(ARMS) and max(errors.values())<=1e-9
    drift={f:abs(values["J_RANK"][f]-v) for f,v in values["J14"].items()}
    if max(drift.values())>1e-9:
        raise ValueError("rank-only metric drift: inspect normalization and threshold ties")
    path=H/"alarm"/(k+".json")
    alarmhash=sha(path)
    al=read(path,alarmhash)
    assert al["pin"]==batch.pin and al["key"]==k and al["pred"]==batch.blind[k]["pred"]
    assert al["code"]==sha(alarm19.__file__)
    proof={**batch.previous(k,"oracle")["data"]["led"],**old_receipt(batch,batch.ledger,k,"alarm")["proof"],
           **al["data"]["proof"]}
    oracle={}
    vus={a:z["VUS-PR"] for a,z in values.items()}
    for name,add in POOLS.items():
        for level,r in ceiling(vus,proof,BEFORE+add).items():
            baseline=prior["oracle"]["both20/"+level]
            assert r["score"]>=baseline["score"] and (add or r==baseline)
            oracle[name+"/"+level]=r
    z=dict(J14=j,**new)
    data=dict(values=values,errors=errors,status=status,replay=replay,oracle=oracle,cost=costs,
              peers=participants,positions=positions(y,z),correlation=correlations(z),drift=drift,
              constant={a:int(not np.ptp(v)) for a,v in new.items()})
    path=RANK/(k+".json")
    m.prior.write(path,dict(pin=batch.pin,key=k,work=workpin,code=sha(__file__),
                  alarm=alarmhash,seconds=time.monotonic()-start,data=data))
    return k,sha(path)


def run(pin,work,workers):
    global batch,workpin,jobs
    batch=Open(pin)
    jobs=defaultdict(list)
    workpin=work
    worklist=load_work(batch,workpin)
    for k,a,h,cost in worklist:
        jobs[k].append((a,h,cost))
    expected={k+"-"+a for k,a,*_ in worklist}
    assert len(expected)==len(worklist) and expected=={p.stem for p in (H/"scores").glob("*.json")}
    assert set(batch.keys)=={p.stem for p in (H/"alarm").glob("*.json")}
    RANK.mkdir()
    with ProcessPoolExecutor(int(workers)) as pool:
        files=dict(pool.map(inspect,sorted(batch.keys,key=lambda k:-batch.items[k]["n"])))
    print("RANK",seal(H/"ledger.json",dict(pin=pin,work=work,code=sha(__file__),files=files,utc=time.time())))


if __name__=="__main__":
    assert __debug__
    os.umask(0o077)
    run(*sys.argv[1:])
