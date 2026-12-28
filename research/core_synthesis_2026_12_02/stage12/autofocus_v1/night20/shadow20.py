"""A20 and per-file evidence for U20. R_SHIFT in the parent is a different experiment."""
import sys,resource,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parent))
from native20 import Batch,NEW,rank19,native19,m,np,H,P,sha,digest,read,seal,env
import blind18,alarm19
from blind18 import rank17,track

LEVELS="free contact smooth raw coverage edges events budget".split()
POOLS=dict(old20=(),add_six=rank19.POOLS["add_six"],
           controls=("J_RANK","F19","B19","SX19","R17_SHIFT","R18_SHIFT"),
           main=tuple(NEW[:2]),broken=tuple(NEW[2:4]),shift=tuple(NEW[4:]))
LIBRARY=rank19.BEFORE+sum(POOLS.values(),())
assert len(set(LIBRARY))==len(LIBRARY)==38


def legacy(a):
    return "R_SHIFT_legacy" if a=="R_SHIFT" else a


ARMS=[legacy(a) for a in native19.ARMS]+NEW
assert len(set(ARMS))==46


def cell(t,base,v):
    d=alarm19.compare(t,base,v)
    g=d["gain_loss"]
    long=[g["lost_"+f+"_long"] for f in ("contact","peak","raw")]
    short=sum(g["lost_"+f+"_short"]+d["dense"][f+"_lost"] for f in ("contact","peak","raw"))
    normal=int((v["mask"]&~t.y).sum())-int((base["mask"]&~t.y).sum())
    empty=int((v["degree"]==0).sum())-int((base["degree"]==0).sum())
    return list(map(int,[0,*long,g["less_long"],d["parent_edges"]["lost_long"],short,max(0,normal,empty)]))


def admissible(cells):
    z=np.asarray(cells)
    assert z.shape==(4,8) and (z>=0).all() and not z[:,0].any()
    return np.logical_and.accumulate(~z.any(axis=0)).tolist()


def proofs(t,x,meta):
    cells={a:[] for a in LIBRARY}
    for cap,mode in enumerate(("Bi","CAP240")):
        b=rank17.smooth(x["M2"],cap)
        mask=b>m.score14.threshold(b)
        base=alarm19.measure(t,x["M2"],b,mask)
        for a in LIBRARY:
            z=rank17.smooth(x[a],cap)
            for policy in ("0.1","points"):
                score,u,info=track(z,(b,mask),policy)
                if a in ("M2","J14"):
                    assert info==meta[f"{mode}/{policy}/{a}"]
                v=alarm19.measure(t,x[a],score,u)
                cells[a].append(cell(t,base,v))
    proof={a:admissible(rows) for a,rows in cells.items()}
    assert all(proof["M2"])
    return proof,digest(blind18.s.encode(cells))


def inspect(k):
    start=time.monotonic()
    cpu=time.process_time()
    y,_,x=b.all_old(k)
    y=y.astype(bool)
    new=b.fresh(k)[0]
    loc=d0[k]
    assert loc["centers"]==b.items[k]["centers"]
    # Rebuild locked CTX, PEAK handoff, P0, M2, D0 and all original alarms from the parent.
    archived=b.meta(k)
    prior,detail=blind18.predict(k,b.items[k],loc)
    assert digest(blind18.s.encode(detail))==b.files[k]["meta"]
    assert all(v.tobytes()==x[a].tobytes() for a,v in prior.items())
    old=native19.old_receipt(b,b.ledger,k,"alarm")["alarm"]
    data=alarm19.analyze(y,loc["centers"],x,new,old)
    t=m.alarm13.Truth(y,loc["centers"])
    curves={**{legacy(a):v for a,v in x.items()},**new}
    proof,ledger=proofs(t,curves,archived["alarm"])
    for a in NEW:
        for i,key in enumerate(("Bi/0.1","Bi/points","CAP240/0.1","CAP240/points")):
            d=data["delta"][key+"/"+a+"/M2"]
            assert d["parent_edges"]["lost_long"]>=d["gain_loss"]["lost_contact_long"]
    data.pop("proof")
    path=H/"alarm"/(k+".json")
    m.prior.write(path,dict(pin=b.pin,key=k,code=sha(__file__),pred=b.v20[k]["pred"],production=b.files[k]["meta"],
        proof=proof,ledger=ledger,data=data,seconds=time.monotonic()-start,cpu=time.process_time()-cpu,
        rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    return k,sha(path)


def run(pin,workers):
    global b,d0
    start=time.time()
    b=Batch(pin)
    d0=read(blind18.H/"d0.json",blind18.D0)
    assert set(d0)==set(b.keys)
    (H/"alarm").mkdir()
    with ProcessPoolExecutor(int(workers)) as pool:
        files=dict(pool.map(inspect,sorted(b.keys,key=lambda k:-b.items[k]["n"])))
    print("A20",seal(H/"alarm.json",dict(pin=pin,code=sha(__file__),start=start,utc=time.time(),files=files)))


if __name__=="__main__":
    env()
    run(*sys.argv[1:])
