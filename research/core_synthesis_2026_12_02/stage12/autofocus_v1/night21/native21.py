"""Post-S2 VP4 scoring. No cross-key lookup and no writes to the parent score cache."""
from pathlib import Path
import sys,fcntl,time,resource
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common21 import H,P,np,s,sha,load,write,env,arrays,digest
from seals21 import S0,TRANSPORT,transport,validate_rank,validate_keys,announcement
from setup21 import prev,shadow20,AUDIT
import native20,blind19

OLD=list(shadow20.ARMS)
NEW=list(s.ARMS)
REPEAT=["J14",*NEW]
METRICS=["VUS-PR","AP","Standard-F1"]
endpoint=native20.endpoint
m=prev.m

def allocation(known,fields,repeat):
    seen={}
    for a,h in known.items():
        seen.setdefault(h,a)
    jobs,shared=[],{}
    for a in NEW:
        h=fields[a]
        if h in seen:
            shared[a]=seen[h]
        else:
            jobs.append((a,h))
            seen[h]=a
    if repeat:
        jobs.extend(("repeat-"+a,known[a] if a=="J14" else fields[a]) for a in reversed(REPEAT))
    return jobs,shared

def check_jobs(jobs,repeat):
    assert len({(k,a) for k,a,*_ in jobs})==len(jobs)
    actual=[(k,a) for k,a,*_ in jobs if a.startswith("repeat-")]
    assert set(actual)=={(k,"repeat-"+a) for k in repeat for a in REPEAT}
    for k in repeat:
        assert [a for key,a in actual if key==k]==["repeat-"+a for a in reversed(REPEAT)]

class Batch(native20.Batch):
    def __init__(self,pin):
        self.op21=op=load(H/"opened.json",pin)
        seal=load(H/"S1.json",op["s1"])
        cfg=load(H/"freeze.json",S0)
        assert cfg["utc"]<seal["start"]<seal["utc"]<op["start"]<op["utc"]<time.time()
        assert all(seal[f]==op[f] for f in ("s0","keys","arms","books","revision","counts","check","transport","adapter"))
        assert op["transport"]==TRANSPORT and op["adapter"]==transport()["revision"]
        assert op["check"]==sha(H/"seals21.py") and op["s0"]==S0 and op["arms"]==NEW
        assert load(H/"announcement.json",op["comment"])["body"].strip()==announcement(seal)
        assert all(sha(P/n)==h for n,h in cfg["code"].items())
        self.host=host=load(H/"host.json",cfg["host"])
        self.a20=audit=load(prev.H/"public2/audit.json",AUDIT)
        super().__init__(audit["s2"])
        assert self.pin==host["parent"] and self.cfg["evaluator"]==host["evaluator"]==cfg["evaluator"]
        self.ledger20=load(prev.H/"ledger.json",audit["ledger"])
        self.pin=pin
        self.vis=load(H/"g21_read/done.json",op["books"]["g21_read"])["files"]
        validate_keys(self.keys,self.vis)
        validate_keys(self.keys,host["files"])
        assert len(self.keys)==870 and len(self.repeat)==42 and len(OLD)==46

    def scores20(self,k):
        r=load(prev.H/"rank"/(k+".json"),self.ledger20["files"][k])
        assert (r["key"],r["truth"],r["pin"],r["work"])==(k,self.items[k]["truth"],self.a20["s2"],self.a20["work"])
        assert set(r["data"]["values"])==set(OLD) and max(r["data"]["errors"].values())<=1e-9
        return r["data"]

    def ranks(self,k):
        r=self.vis[k]
        d=arrays(H/"g21_read"/(k+".npz"),r["output"])
        validate_rank(d,self.items[k]["n"])
        assert all(digest(d[a])==r["fields"][a] for a in NEW)
        return d

    def previous_curves(self,k):
        y,w,x=self.all_old(k)
        z={shadow20.legacy(a):v for a,v in x.items()}
        z.update(self.fresh(k)[0])
        assert list(z)==OLD and self.host["files"][k]["pins"]=={a:digest(v) for a,v in z.items()}
        return y,w,z

    def jobs(self,k):
        pins=self.host["files"][k]["pins"]
        return allocation({a:pins[a] for a in OLD},self.vis[k]["fields"],k in self.repeat)

def prepare(b):
    jobs=[]
    shared={}
    for k in b.keys:
        b.scores20(k)
        cost=b.previous(k)["seconds"]
        rows,shared[k]=b.jobs(k)
        jobs.extend((k,a,h,cost) for a,h in rows)
    jobs.sort(key=lambda r:-r[-1])
    check_jobs(jobs,b.repeat)
    assert len(jobs)+sum(map(len,shared.values()))==12180+630
    (H/"scores").mkdir()
    print("WORK",write(H/"work.json",dict(pin=b.pin,worker=sha(__file__),endpoint=endpoint.PEER,
          jobs=jobs,shared=shared,utc=time.time())),len(jobs),630)

def score(i):
    peer=None
    if i<2:
        with endpoint.START:
            peer=endpoint.connect(i,b.pin)
    else:
        fn=m.rankwork.evaluator(m.cache)
    count=0
    try:
        for k,name,h,_ in jobs:
            if i<2 and i not in b.owners[k]:
                continue
            tag=k+"-"+name
            path=H/"scores"/(tag+".json")
            if path.exists():
                continue
            with path.with_suffix(".lock").open("a") as lock:
                try:
                    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if path.exists():
                    continue
                start=time.monotonic()
                a=name.removeprefix("repeat-")
                if a=="J14":
                    x=blind19.inputs(k,b.cfg["inputs"][k])
                else:
                    with np.load(H/"g21_read"/(k+".npz"),allow_pickle=False) as z:
                        x=z[a]
                assert x.dtype==np.float64 and x.shape==(b.items[k]["n"],) and digest(x)==h
                r=endpoint.remote(peer,b,k,x,h) if peer else native20.local(b,k,x,h,fn)
                assert r["curve"]==h and max(r["errors"])<=1e-9 and set(r["metrics"])==m.cache.native_keys
                assert np.isfinite(list(r["metrics"].values())).all() and r["env"]==b.a20["environments"][str(i)]
                m.prior.write(path,dict(tag=tag,pin=b.pin,work=workpin,truth=b.items[k]["truth"],
                    seconds=time.monotonic()-start,peer=i,rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,**r))
                count+=1
    finally:
        if peer:
            peer.stdin.close()
            assert peer.wait()==0
    print("DONE",i,count,flush=True)

def reconcile(k):
    t0=time.process_time()
    y,w,x=b.previous_curves(k)
    scores=b.ranks(k)
    old=b.scores20(k)
    known={a:dict(curve=digest(v),metrics=old["values"][a]) for a,v in x.items()}
    known["J14"]=b.previous(k)["data"]["J14"]
    assert known["J14"]["curve"]==digest(x["J14"])
    assert all(known["J14"]["metrics"][f]==old["values"]["J14"][f] for f in METRICS)
    values=old["values"].copy()
    errors=old["errors"].copy()
    constant=old["constant"].copy()
    states=dict.fromkeys(OLD,"legacy")
    receipts,checks,costs={},{},Counter()
    def receipt(name,h):
        r,pin=prev.score_receipt(H,k,name,b.pin,workpin,b.items[k]["truth"],h)
        i=r["peer"]
        assert (i==2 or i in b.owners[k]) and r["env"]==b.a20["environments"][str(i)]
        receipts[name]=pin
        costs[f"{i}_seconds"]+=r["seconds"]
        costs[f"{i}_"+("repeat" if name.startswith("repeat-") else "fresh")]+=1
        return r
    rows,shared=b.jobs(k)
    assert shared==work["shared"][k]
    for a in NEW:
        v=x[a]=scores[a]
        h=digest(v)
        if a in shared:
            ref=shared[a]
            r=known[ref]
            prev.match(r,v,x[ref])
            errors[a]=errors[ref]
            states[a]="shared"
        else:
            r=receipt(a,h)
            z=m.normalized(v)
            point=m.cache.basic_metrics.basic_metricor().metric_PointF1(y,z,preds=None)
            errors[a]=max(prev.rank19.validate_metrics(r["metrics"],r["opt"],point,y,z))
            states[a]="fresh"
        values[a]={f:r["metrics"][f] for f in METRICS}
        constant[a]=int(not np.ptp(v))
        known[a]=r
    if k in b.repeat:
        for a in reversed(REPEAT):
            ref=known[a]
            r=receipt("repeat-"+a,digest(x[a]))
            err={f:abs(r["metrics"][f]-v) for f,v in ref["metrics"].items()}
            if "opt" in ref:
                err["opt"]=abs(r["opt"]-ref["opt"])
            else:
                err["opt"]=abs(r["opt"]-ref["metrics"]["VUS-PR"])
            assert max(err.values())<=1e-9
            checks[a]=err
    assert set(receipts)=={a for a,h in rows} and max(errors.values())<=1e-9
    data=dict(values=values,status=states,errors=errors,constant=constant,replay=checks,shared=shared,cost=costs)
    path=H/"rank"/(k+".json")
    if path.exists():
        prior=load(path,sha(path))
        assert (prior["pin"],prior["work"],prior["truth"],prior["key"])==(b.pin,workpin,b.items[k]["truth"],k)
        assert prior["receipts"]==receipts and prior["data"]==data
    else:
        m.prior.write(path,dict(key=k,pin=b.pin,work=workpin,truth=b.items[k]["truth"],receipts=receipts,
                      data=data,cpu=time.process_time()-t0,rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    return k,sha(path)

def main(action,pin,*args):
    global b,workpin,work,jobs
    env()
    b=Batch(pin)
    if action=="prepare":
        return prepare(b)
    workpin=args[0]
    work=load(H/"work.json",workpin)
    assert work["worker"]==sha(__file__) and work["pin"]==pin and work["endpoint"]==endpoint.PEER
    jobs=work["jobs"]
    check_jobs(jobs,b.repeat)
    if action=="peers":
        a,c=map(int,args[1:])
        assert 0<a<=24 and 0<c<=20
        with ThreadPoolExecutor(a+c) as pool:
            list(pool.map(score,[0]*a+[1]*c))
    elif action=="local":
        score(2)
    else:
        assert action=="ledger"
        start=time.time()
        validate_keys([k+"-"+a for k,a,*_ in jobs],[f.stem for f in (H/"scores").glob("*.json")])
        assert not (H/"ledger.json").exists()
        (H/"rank").mkdir(exist_ok=True)
        with ProcessPoolExecutor(int(args[1])) as pool:
            files=dict(pool.map(reconcile,sorted(b.keys,key=lambda k:-b.items[k]["n"])))
        print("LEDGER",write(H/"ledger.json",dict(pin=b.pin,work=workpin,code=sha(__file__),files=files,
            start=start,utc=time.time())))

if __name__=="__main__":
    main(*sys.argv[1:])
