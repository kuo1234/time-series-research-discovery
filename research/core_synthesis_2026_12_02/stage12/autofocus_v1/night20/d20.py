"""Separate old-only point-pair analysis and post-S2 analysis of the six new arms."""
import sys,time,resource
from pathlib import Path
from collections import defaultdict,Counter
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parent))
from native20 import Batch,NEW,native19,m,np,H,P,sha,digest,read,seal,env,AUDIT,OLD
from blind20 import p
from scipy.stats import rankdata
import diagnose19,post20


def pair_rows(y,base,arms):
    rows={}
    for a,v in arms.items():
        parts=post20.pairs(y,base,v)
        assert len(parts)==6 and sum(z["pairs"] for z in parts)==int(y.sum())*int((~y).sum())
        assert all(z["new_cost2"]-z["old_cost2"]==z["tie_delta2"]+z["strict_delta2"] for z in parts)
        if a=="J_RANK":
            assert all(z["tie_delta2"]==z["strict_delta2"]==0 for z in parts)
        rows[a]=parts
    top=diagnose19.ties(dict(J14=base,**arms),y)
    for k,z in top.items():
        z["positive_exit"]=z["exits"]-z["normal_exit"]
        z["positive_entry"]=z["exits"]-z["normal_entry"]
        if k.endswith("/J_RANK"):
            assert z["exits"]==0
    return dict(pairs=rows,top=top)


def edits(y,j,curves,masks):
    out={}
    ranks=rankdata(j)
    conflict=masks["R20"]&masks["C20"]
    for a,v in curves.items():
        u=masks[a]
        changed=j!=v
        shift=ranks!=rankdata(v)
        assert not (changed&~u).any()
        out[a]=dict(points=len(j),masked=u.sum(),changed=changed.sum(),changed_files=int(changed.any()),
            masked_files=int(u.any()),rank_changed=shift.sum(),rank_changed_inside=(shift&u).sum(),
            positive_changed=(y&changed).sum(),normal_changed=(~y&changed).sum(),
            conflict=conflict.sum(),positive_conflict=(conflict&y).sum(),conflict_files=int(conflict.any()),
            changed_conflict=(changed&conflict).sum(),rank_files=int(shift.any()))
    return out


def grid(y,w):
    from blind18 import rank17
    runs=rank17.runs(y)
    m=len(y)//w
    sec,_=p.geometry(m)
    ids=[set() for _ in range(m)]
    lengths={}
    cross=set()
    for i,(l,h) in enumerate(runs):
        lo,hi=l//w,min(m-1,(h-1)//w)
        lengths[i]=h-l
        if lo<=hi and sec[lo]!=sec[hi] and h-l>=61:
            cross.add(i)
        for t in range(lo,hi+1):
            ids[t].add(i)
    return ids,lengths,cross


def triggers(y,j,curves,records):
    out=defaultdict(Counter)
    for w,r in records.items():
        ids,lengths,cross=grid(y,w)
        m=len(ids)
        peaks=j[:m*w].reshape(m,w).max(axis=1)
        bins=np.floor(5*(rankdata(peaks)-.5)/m).astype(int)
        for t in range(1,m-1):
            events=ids[t]
            kinds={"single" if lengths[i]==1 else "short" if lengths[i]<=60 else "long" for i in events}
            kind="normal" if not kinds else next(iter(kinds)) if len(kinds)==1 else "mixed"
            sl=slice(t*w,(t+1)*w)
            interior=int(kind=="long" and len(events)==1 and y[sl].all())
            boundary=int("long" in kinds)-interior
            for col,a in enumerate(NEW[:4]):
                refs=r["ref" if col<2 else "rewired"][t-1]
                same=sum(bool(events & ids[s]) for s in refs)
                normal=sum(not ids[s] for s in refs)
                multi=any(lengths[i]>=61 and sum(i in ids[s] for s in refs)>=2 for i in events)
                trusted=int(r["trust"][t-1])
                hit=int(r["flags"][t,col])
                changed=curves[a][sl]!=j[sl]
                z=out[f"{w}/{a}/{kind}/{bins[t]}"]
                z.update(dict(queries=1,trusted=trusted,triggered=hit,real=hit*int(changed.any()),
                    same=same,other=4-same-normal,normal=normal,
                    same_hit=hit*same,other_hit=hit*(4-same-normal),normal_hit=hit*normal,
                    interior=interior,boundary=boundary,interior_hit=interior*hit,boundary_hit=boundary*hit,
                    cross=int(bool(cross&events)),multi=int(multi),multi_hit=hit*int(multi),
                    positive_changes=hit*int((changed&y[sl]).sum()),normal_changes=hit*int((changed&~y[sl]).sum())))
    return dict(out)


def inspect(k):
    cpu=time.process_time()
    y,_=b.labels(k)
    y=y.astype(bool)
    j=__import__("blind19").inputs(k,b.cfg["inputs"][k])
    if old_only:
        curves=b.predictions(k)
        data=pair_rows(y,j,{a:curves[a] for a in ("O19","S19","J_RANK")})
    else:
        curves,masks,records=b.fresh(k)
        data=pair_rows(y,j,curves)
        data["edits"]=edits(y,j,curves,masks)
        data["trigger"]=triggers(y,j,curves,records)
    path=root/(k+".json")
    m.prior.write(path,dict(key=k,pin=b.pin,code=sha(__file__),data=data,
                  cpu=time.process_time()-cpu,rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    return k,sha(path)


def run(mode,pin,workers):
    global b,old_only,root
    start=time.time()
    assert mode in ("d_old","d_new")
    old_only=mode=="d_old"
    if old_only:
        assert pin==read(OLD/"public1/audit.json",AUDIT)["s2"]
        b=native19.Open(pin)
    else:
        b=Batch(pin)
    root=H/mode
    root.mkdir()
    with ProcessPoolExecutor(int(workers)) as pool:
        files=dict(pool.map(inspect,sorted(b.keys,key=lambda k:-b.items[k]["n"])))
    print(mode,seal(H/(mode+".json"),dict(pin=pin,code=sha(__file__),files=files,start=start,utc=time.time())))


if __name__=="__main__":
    env()
    run(*sys.argv[1:])
