"""Schedule distinct curves, uncached source checks and single-swap reversals."""
import fcntl, io, json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Semaphore
sys.path.insert(0,str(Path(__file__).resolve().parent))
from host18 import Batch,H,m,s,sha,NEW,ARMS,np
from peer17 import digest

START=Semaphore(5)
PEER=digest(H/"peer18.py")

def tasks(batch,k):
    d=batch.items[k]
    old=batch.previous(k)["data"]
    new=batch.new(k)
    assert set(old)==set(m.ARMS) and list(new)==NEW
    known={r["curve"] for r in old.values()}
    for a,x in new.items():
        h=m.cache.digest(x)
        if h not in known:
            yield a,h
            known.add(h)
    if k in batch.repeat:
        for a in reversed(ARMS):
            yield "repeat-"+a,m.cache.digest(new[a]) if a in new else old[a]["curve"]
    pairs=batch.meta(k)["pairs"]["R18"]
    if 1<=len(pairs)<=8:
        for i,(a,b) in enumerate(pairs):
            x=new["R18"].copy()
            x[a],x[b]=x[b],x[a]
            yield "undo-"+str(i),m.cache.digest(x)

def curve(batch,k,a):
    d=batch.items[k]
    if a.startswith("undo-"):
        i,j=batch.meta(k)["pairs"]["R18"][int(a[5:])]
        with np.load(batch.root/(k+".npz")) as z:
            x=z["R18"]
        x[i],x[j]=x[j],x[i]
        return x
    a=a.removeprefix("repeat-")
    root=batch.root if a in NEW else m.H/"rank" if a in m.NEW else m.B/d["lane"]
    with np.load(root/(k+".npz")) as z:
        return z[a]

def prepare(batch):
    jobs=[]
    for k in batch.keys:
        cost=batch.previous(k)["seconds"]
        for a,h in tasks(batch,k):
            jobs.append((k,a,h,cost))
    jobs.sort(key=lambda v:-v[3])
    print("PREP",len(batch.repeat),len(jobs),sum(a.startswith("undo-") for _,a,*_ in jobs),
          s.save(H/"work.json",dict(pin=batch.pin,jobs=jobs,peer=PEER,worker=s.digest(Path(__file__)))))

def connect(i,pin):
    host,slots=(("lab",24),("lab2",20))[i]
    cmd=("cd vit_parallel4 && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "
         "NUMEXPR_NUM_THREADS=1 NUMPY_MADVISE_HUGEPAGE=0 CUDA_VISIBLE_DEVICES='' "
         f"python3 -I post/budget.py 1 {slots} ionice -c3 nice -n18 ../s12-tsb-env/venv/bin/python "
         f"-IBu ../night17_score/peer18.py {i} {PEER} {pin}")
    p=subprocess.Popen(["ssh","-qT","-oBatchMode=yes","-oServerAliveInterval=20",host,cmd],
                       stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    for line in p.stdout:
        if line.strip()==b"READY17 "+digest(m.H/"peer17.py").encode():
            return p
    raise RuntimeError("endpoint unavailable")

def remote(p,batch,k,x,h):
    d=batch.items[k]
    buf=io.BytesIO()
    np.savez(buf,curve=x)
    blob=buf.getvalue()
    req=dict(open=batch.pin,pred=sha(blob),n=d["n"],truth=d["truth"],bytes=len(blob),known=[])
    p.stdin.write(json.dumps(req).encode()+b"\n"+blob)
    p.stdin.flush()
    line=p.stdout.readline()
    assert line.startswith(b"RESULT17 ")
    reply=json.loads(line[9:])
    assert reply["req"]==req and list(reply["result"])==[h]
    return dict(reply["result"][h],env=reply["env"])

def local(batch,k,x,h,fn):
    y,w=batch.labels(k)
    v=fn(x,y,w,False)
    assert v["status"]=="OK"
    values={f:v[f] for f in m.cache.native_keys}
    opt=m.native(y,x,w,m.cache.basic_metrics.generate_curve)
    point=m.cache.basic_metrics.basic_metricor().metric_PointF1(y,m.normalized(x),preds=None)
    err=m.validate(values,opt,point,m.cache.native_keys)
    return dict(metrics=values,opt=opt,curve=h,errors=err,env="central")

def process(i):
    if i<2:
        with START:
            p=connect(i,batch.pin)
    else:
        p=None
        s.check(Path(m.cache.__file__),m.rankwork.CACHE)
        s.check(Path(m.cache.basic_metrics.__file__),m.score14.UPSTREAM)
        fn=m.rankwork.evaluator(m.cache)
    count=0
    try:
        for k,a,h,_ in work["jobs"]:
            if i<2 and i not in batch.owners[k]:
                continue
            tag=k+"-"+a
            path=H/"scores"/(tag+".json")
            if path.exists():
                continue
            with path.with_suffix(".lock").open("a") as fd:
                try:
                    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if path.exists():
                    continue
                start=time.monotonic()
                x=curve(batch,k,a)
                assert m.cache.digest(x)==h and x.shape==(batch.items[k]["n"],)
                r=remote(p,batch,k,x,h) if p else local(batch,k,x,h,fn)
                assert r["curve"]==h and max(r["errors"])<=1e-9
                assert set(r["metrics"])==m.cache.native_keys and all(np.isfinite(list(r["metrics"].values())))
                m.prior.write(path,dict(pin=batch.pin,work=pin,tag=tag,seconds=time.monotonic()-start,
                                         peer=i,truth=batch.items[k]["truth"],**r))
                count+=1
    finally:
        if p:
            p.stdin.close()
            p.wait()
    print("DONE",i,count,flush=True)

if __name__=="__main__":
    assert __debug__
    os.umask(0o077)
    batch=Batch(sys.argv[2])
    if sys.argv[1]=="prepare":
        prepare(batch)
    else:
        pin=sys.argv[3]
        work=m.read(H/"work.json",pin)
        assert work["pin"]==batch.pin and work["worker"]==s.digest(Path(__file__)) and work["peer"]==PEER
        (H/"scores").mkdir(exist_ok=True)
        if sys.argv[1]=="local":
            process(2)
        else:
            assert sys.argv[1]=="peers"
            workers=[0,1]*20+[0]*4
            with ThreadPoolExecutor(len(workers)) as pool:
                list(pool.map(process,workers))
