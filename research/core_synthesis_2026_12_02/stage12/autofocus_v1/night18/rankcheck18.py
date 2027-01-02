"""Post-opening checks with no dependence on scheduling or evaluation order."""
import os,sys,time,json,math
from collections import Counter,defaultdict
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from host18 import Batch,H,m,NEW,ARMS,read,s,np
from blind18 import rank18, maps
from native18 import tasks
from post17 import BASE,EXT
from attest17 import ceiling
import rank17

OLDPOOL=tuple(dict.fromkeys(("M2",)+BASE+EXT))+tuple(a for a in m.NEW if a!="R17_SHIFT")
assert len(OLDPOOL)==18

def inspect(batch,k,workpin,jobs):
    d=batch.items[k]
    y,w,orig=m.arrays(k,d)
    new=batch.new(k)
    old=batch.previous(k)["data"]
    curves={**orig,**new}
    assert list(curves)==ARMS and set(old)==set(orig)
    obj=batch.meta(k)
    scores={}
    source={}
    known={}
    for a,x in orig.items():
        r=old[a]
        assert r["curve"]==m.cache.digest(x)
        scores[a]=r
        known[r["curve"]]=r
        source[a]="legacy"
    assert [(a,h) for a,h,_ in jobs]==list(tasks(batch,k))
    extra={}
    cost=Counter()
    for a,h,_ in jobs:
        tag=k+"-"+a
        path=H/"scores"/(tag+".json")
        r=read(path,s.digest(path))
        assert r["pin"]==batch.pin and r["tag"]==tag and r["work"]==workpin and r["curve"]==h
        assert r["truth"]==d["truth"] and (r["peer"]==2 or r["peer"] in batch.owners[k])
        cost["jobs"+str(r["peer"])]+=1
        cost["seconds"+str(r["peer"])]+=r["seconds"]
        assert max(r["errors"])<=1e-9 and set(r["metrics"])==m.cache.native_keys
        assert all(map(math.isfinite,r["metrics"].values()))
        if a in new:
            assert h not in known
            known[h]=r
            source[a]="fresh"
        else:
            extra[a]=r
    errors={}
    replay={}
    for a,x in curves.items():
        if a in new:
            scores[a]=known[m.cache.digest(x)]
            source.setdefault(a,"shared")
        r=scores[a]
        point=m.cache.basic_metrics.basic_metricor().metric_PointF1(y,m.normalized(x),preds=None)
        errors[a]=max(m.validate(r["metrics"],r["opt"],point,m.cache.native_keys))
        if k in batch.repeat:
            check=extra["repeat-"+a]
            assert check["curve"]==r["curve"]
            delta={f:abs(check["metrics"][f]-v) for f,v in r["metrics"].items()}
            delta["opt"]=abs(check["opt"]-r["opt"])
            assert max(delta.values())<=1e-9
            replay[a]=delta
    values={a:{f:r["metrics"][f] for f in ("VUS-PR","AP","Standard-F1")} for a,r in scores.items()}
    vus={a:r["VUS-PR"] for a,r in values.items()}
    al=batch.get("alarm",k)["data"]["proof"]
    prior=batch.previous(k,"oracle")["data"]
    proof={**prior["led"],**al}
    oracle={}
    for pool,arms in (("old18",OLDPOOL),("addR",OLDPOOL+("R18",)),("addB",OLDPOOL+("R18_BAND",)),
                      ("both20",OLDPOOL+("R18","R18_BAND"))):
        rows=ceiling(vus,proof,arms)
        for level,row in rows.items():
            if pool=="old18":
                base=prior["ceilings"]["fixed_points"]["extended"][level]
                assert all(base[f]==row[f] for f in row)
            else:
                assert row["score"]>=oracle["old18/"+level]["score"]
            oracle[pool+"/"+level]=row
    x=maps(k,d)
    j,u,f,wide=rank18.inputs(x,orig["J14"])
    cue,band=rank18.support(f,wide)
    intervals=rank17.runs(y.astype(bool))
    kind=np.zeros(len(y),int)
    sample=defaultdict(list)
    for l,r in intervals:
        group=1 if r-l==1 else 2 if r-l<=60 else 3
        kind[l:r]=group
        if group==3:
            sample["center"].append((l+r-1)//2)
            sample["ends"].extend((l,r-1))
        else:
            sample["short_peak"].append(l+j[l:r].argmax())
    groups=set(kind)-{0}
    mixed="mixed" if 3 in groups and len(groups)>1 else "long" if 3 in groups else "short"
    normal=(np.arange(len(y))>intervals[0,0])&(np.arange(len(y))<intervals[-1,1])&(y==0)
    def top(v):
        return set(np.argsort(-v,kind="stable")[:max(1,len(v)//100)])
    original=top(j)
    changes={}
    undo=[]
    for a,v in new.items():
        delta=rank18.mid(v)-u
        row=Counter(changed=int((j!=v).any()),positions=int((j!=v).sum()),
                    top_lost=len(original-top(v)),top_size=len(original),points=len(v),
                    lowered_long=int(((kind==3)&(v<j)).sum()),gap_points=int(normal.sum()),
                    gap_sum=float(delta[normal].sum()))
        for name in ("center","ends","short_peak"):
            ids=sample[name]
            row[name+"_n"]=len(ids)
            row[name+"_sum"]=float(delta[ids].sum())
            row[name+"_declined"]=int((delta[ids]<0).sum())
        if a in obj["pairs"]:
            width=61 if a=="R18_SMALL" else 241
            lock=(u>=.995)|((band>=.75)&(a!="R18_UNLOCK"))
            pairs=obj["pairs"][a]
            row.update(locked=int(lock.sum()),exchanges=len(pairs),limit=math.ceil(len(v)/width))
            assert np.array_equal(j[lock],v[lock]) and np.array_equal(np.sort(j),np.sort(v))
            assert len(pairs)<=row["limit"] and row["positions"]==2*len(pairs)
            assert np.array_equal(rank18.exchange(j,pairs),v)
            for i,(t,q) in enumerate(pairs):
                assert t//width==q//width and 0<u[q]-u[t]<=.04+1e-12
                row[f"up{kind[t]}_down{kind[q]}"]+=1
                row["distance"]+=abs(t-q)
                row["across_event"]+=int((not y[t] or not y[q]) or not y[min(t,q):max(t,q)+1].all())
                if a=="R18" and len(pairs)<=8:
                    undo.append(vus[a]-extra["undo-"+str(i)]["metrics"]["VUS-PR"])
        else:
            lock=(u>=.995)|((f>=.975)&(f==rank18.maximum_filter1d(f,9,mode="nearest")))
            assert (v>=j).all() and np.array_equal(j[lock],v[lock])
            row["locked"]=int(lock.sum())
        row["declined_without_long_cut"]=int(not row["lowered_long"] and vus[a]<vus["J14"])
        changes[a]=row
    return dict(values=values,source=source,errors=errors,replay=replay,oracle=oracle,cost=cost,
                changes=changes,undo=undo,duplicate=obj["duplicate"],group=mixed,n=len(y),
                long_events=int(sum(r-l>60 for l,r in intervals)))

def main(pin,workpin):
    batch=Batch(pin)
    work=read(H/"work.json",workpin)
    assert work["pin"]==pin and s.digest(H/"native18.py")==work["worker"]
    jobs=defaultdict(list)
    for k,a,h,cost in work["jobs"]:
        jobs[k].append((a,h,cost))
    expected={k+"-"+a for k,a,_,_ in work["jobs"]}
    assert len(expected)==len(work["jobs"]) and expected=={p.stem for p in (H/"scores").glob("*.json")}
    for k in batch.keys:
        if not (H/"rank"/(k+".json")).exists():
            start=time.monotonic()
            result=inspect(batch,k,workpin,jobs[k])
            batch.write("rank",k,result,start)
    print("RANK CHECK",len(batch.keys),len(expected))

if __name__=="__main__":
    assert __debug__
    os.umask(0o077)
    main(*sys.argv[1:])
