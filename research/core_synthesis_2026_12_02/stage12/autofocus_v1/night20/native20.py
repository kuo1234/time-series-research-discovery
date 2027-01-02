"""N20. Central write-once receipts, VP4 local/remote endpoints and same-file sharing."""
import fcntl,sys,time,resource
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parent))
from blind20 import H,P,env,sha,seal,read,digest,check_time,check_keys,unpack,np,NEW
from open20 import chain,OLD,AUDIT
import native19,rank19
from native19 import m,endpoint

ARMS=native19.ARMS+NEW
CHECK=["J14"]+NEW


class Batch(native19.Open):
    def __init__(self,pin):
        op=read(H/"opened.json",pin)
        cfg,ex,r=chain(op["s0"],op["s1"])
        check_time(r["utc"],op["utc"])
        assert op["keys"]==870 and op["arms"]==NEW
        self.audit=read(OLD/"public1/audit.json",AUDIT)
        assert (ex["parent"],ex["ledger"])==(self.audit["s2"],self.audit["ledger"])
        super().__init__(ex["parent"])
        self.l19=read(OLD/"ledger.json",ex["ledger"])
        check_keys(self.keys,r["files"])
        assert self.cfg["roster"]==cfg["roster"] and self.cfg["evaluator"]==cfg["evaluator"]
        self.pin,self.open20,self.export,self.v20=pin,op,ex,r["files"]

    def rank19(self,k):
        r=read(OLD/"rank_checked"/(k+".json"),self.l19["files"][k])
        assert (r["key"],r["pin"],r["work"])==(k,self.audit["s2"],self.audit["work"])
        return r

    def all_old(self,k):
        y,w,x=m.arrays(k,self.items[k])
        x.update(self.new(k))
        x.update(self.predictions(k))
        assert list(x)==native19.ARMS and all(v.dtype==np.float64 and v.shape==y.shape for v in x.values())
        assert digest(x["J14"])==self.cfg["inputs"][k]["j"]
        return y,w,x

    def fresh(self,k):
        return unpack(k,self.v20[k])


def allocation(b,k):
    known={v["curve"] for v in b.previous(k)["data"].values()}
    known.update(digest(x) for x in b.new(k).values())
    known.update(b.blind[k]["digest"][a] for a in native19.NEW)
    curves=b.v20[k]["digest"]
    for a in NEW:
        h=curves[a]
        if h not in known:
            yield a,h
            known.add(h)
    if k in b.repeat:
        for a in reversed(CHECK):
            yield "repeat-"+a,b.cfg["inputs"][k]["j"] if a=="J14" else curves[a]


def check_jobs(b,jobs):
    assert len({(k,a) for k,a,*_ in jobs})==len(jobs)
    assert sum(a.startswith("repeat-") for k,a,*_ in jobs)==len(b.repeat)*7==294


def prepare(b):
    jobs=[]
    for k in b.keys:
        prior=b.rank19(k)["data"]
        assert set(prior["values"])==set(native19.ARMS) and max(prior["errors"].values())<=1e-9
        cost=b.previous(k)["seconds"]
        jobs.extend((k,a,h,cost) for a,h in allocation(b,k))
    jobs.sort(key=lambda r:-r[-1])
    check_jobs(b,jobs)
    (H/"scores").mkdir()
    print("WORK",seal(H/"work.json",dict(pin=b.pin,worker=sha(__file__),endpoint=endpoint.PEER,
          jobs=jobs,utc=time.time())),len(jobs),294)


def load_work(b,pin):
    work=read(H/"work.json",pin)
    assert work["worker"]==sha(__file__) and work["endpoint"]==endpoint.PEER and work["pin"]==b.pin
    check_jobs(b,work["jobs"])
    return work["jobs"]


def local(b,k,x,h,fn):
    y,w=b.labels(k)
    v=fn(x,y,w,False)
    assert v["status"]=="OK"
    values={f:v[f] for f in m.cache.native_keys}
    opt=m.native(y,x,w,m.cache.basic_metrics.generate_curve)
    score=m.normalized(x)
    point=m.cache.basic_metrics.basic_metricor().metric_PointF1(y,score,preds=None)
    err=rank19.validate_metrics(values,opt,point,y,score)
    return dict(metrics=values,opt=opt,curve=h,errors=err,env="central")


def process(i):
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
                with np.load(H/("input" if a=="J14" else "curves")/(k+".npz"),allow_pickle=False) as data:
                    x=data[a]
                assert digest(x)==h and x.shape==(b.items[k]["n"],) and x.dtype==np.float64
                r=endpoint.remote(peer,b,k,x,h) if peer else local(b,k,x,h,fn)
                assert r["curve"]==h and max(r["errors"])<=1e-9 and set(r["metrics"])==m.cache.native_keys
                assert np.isfinite(list(r["metrics"].values())).all()
                m.prior.write(path,dict(tag=tag,pin=b.pin,work=workpin,truth=b.items[k]["truth"],
                    seconds=time.monotonic()-start,peer=i,rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,**r))
                count+=1
    finally:
        if peer:
            peer.stdin.close()
            peer.wait()
    print("DONE",i,count,flush=True)


if __name__=="__main__":
    env()
    b=Batch(sys.argv[2])
    if sys.argv[1]=="prepare":
        prepare(b)
    else:
        workpin=sys.argv[3]
        jobs=load_work(b,workpin)
        if sys.argv[1]=="local":
            process(2)
        else:
            assert sys.argv[1]=="peers"
            a,c=map(int,sys.argv[4:])
            assert 0<=a<=24 and 0<=c<=20
            with ThreadPoolExecutor(a+c) as pool:
                list(pool.map(process,[0]*a+[1]*c))
