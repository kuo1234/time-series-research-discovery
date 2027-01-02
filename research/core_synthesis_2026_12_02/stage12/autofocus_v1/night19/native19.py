"""Post-S2 only. Reuse NIGHT18's validated VP4 transport, evaluator and quota."""
import fcntl,os,sys,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parent))
from blind19 import H,P,config,read,seal,digest,sha,check_time,validate,NEW,np
from diagnose19 import Batch,OLD,LEDGER,m,old_receipt
import native18 as endpoint
from host18 import ARMS as LEGACY

ARMS=LEGACY+NEW
CHECK=["J14"]+NEW


class Open(Batch):
    def __init__(self,pin):
        op=read(H/"opened.json",pin)
        cfg=config(op["s0"])
        blind=read(H/"blind.json",op["s1"])
        assert op["arms"]==NEW and op["keys"]==870 and blind["s0"]==op["s0"]
        assert op["check"]==sha(H/"open19.py") and op["isolation"]==sha(H/"isolated19.py")
        check_time(cfg["utc"],blind["utc"],op["utc"])
        assert cfg["old"]==OLD and cfg["ledger"]==LEDGER
        assert cfg["evaluator"]==dict(cache=sha(m.cache.__file__),metrics=sha(m.cache.basic_metrics.__file__),
                                      native=sha(P/"vit_parallel4/post/native4.py"))
        super().__init__(OLD)
        self.pin=pin
        self.op,self.cfg,self.blind=op,cfg,blind["files"]
        self.ledger=read(P/"night18/public1_ledger.json",LEDGER)
        roster=read(H/"roster.json",cfg["roster"])
        assert roster["truth"]=={k:r["truth"] for k,r in self.items.items()}
        assert roster["panels"]=={p:[self.keys[i] for i in ix] for p,ix in self.panels.items()}
        assert self.items.keys()==self.blind.keys()==cfg["inputs"].keys()
        self.repeat=set(roster["sample"])
        assert self.repeat=={sorted((self.items[self.keys[i]]["n"],self.keys[i])
            for i in np.flatnonzero(self.src==s))[end][1] for s in set(self.src) for end in (0,-1)}

    def predictions(self,k):
        path=H/"curves"/(k+".npz")
        assert sha(path)==self.blind[k]["pred"]
        with np.load(path,allow_pickle=False) as z:
            arrays=dict(z)
        support=arrays.pop("support")
        validate(arrays,support,self.items[k]["n"])
        assert all(digest(v)==self.blind[k]["digest"][a] for a,v in arrays.items())
        return arrays

    def previous_rank(self,k):
        return old_receipt(self,self.ledger,k,"rank")


def allocation(b,k):
    known={v["curve"] for v in b.previous(k)["data"].values()}
    known.update(digest(z) for z in b.new(k).values())
    curves=b.blind[k]["digest"]
    for a in NEW:
        h=curves[a]
        if h not in known:
            yield a,h
            known.add(h)
    if k in b.repeat:
        for a in reversed(CHECK):
            yield "repeat-"+a,b.cfg["inputs"][k]["j"] if a=="J14" else curves[a]


def prepare(b):
    jobs=[]
    for k in b.keys:
        rank=b.previous_rank(k)
        assert set(rank["values"])==set(LEGACY) and max(rank["errors"].values())<=1e-9
        cost=b.previous(k)["seconds"]
        jobs.extend((k,a,h,cost) for a,h in allocation(b,k))
    jobs.sort(key=lambda r:-r[-1])
    assert len({(k,a) for k,a,*_ in jobs})==len(jobs)
    repeats=sum(a.startswith("repeat-") for k,a,*_ in jobs)
    assert repeats==len(b.repeat)*len(CHECK)
    (H/"scores").mkdir(exist_ok=True)
    print("WORK",seal(H/"work.json",dict(pin=b.pin,worker=sha(__file__),endpoint=endpoint.PEER,jobs=jobs)),
          len(jobs),repeats)


def load_work(b,pin):
    work=read(H/"work.json",pin)
    assert work["worker"]==sha(__file__) and work["endpoint"]==endpoint.PEER and work["pin"]==b.pin
    return work["jobs"]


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
                assert digest(x)==h and x.shape==(b.items[k]["n"],)
                r=endpoint.remote(peer,b,k,x,h) if peer else endpoint.local(b,k,x,h,fn)
                assert r["curve"]==h and max(r["errors"])<=1e-9 and set(r["metrics"])==m.cache.native_keys
                assert np.isfinite(list(r["metrics"].values())).all()
                m.prior.write(path,dict(tag=tag,pin=b.pin,work=workpin,truth=b.items[k]["truth"],
                                      seconds=time.monotonic()-start,peer=i,**r))
                count+=1
    finally:
        if peer:
            peer.stdin.close()
            peer.wait()
    print("DONE",i,count,flush=True)


if __name__=="__main__":
    assert __debug__
    os.umask(0o077)
    b=Open(sys.argv[2])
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
