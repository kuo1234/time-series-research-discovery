"""Overlap uncached replay of completed long files with scoring other files."""
import os,sys,fcntl,time,resource
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import score17 as m


def replay(pin):
    start=time.monotonic()
    items=m.setup(pin)
    dest=m.H/"repeat"
    dest.mkdir(exist_ok=True)
    m.s.check(Path(m.cache.__file__),m.rankwork.CACHE)
    m.s.check(Path(m.cache.basic_metrics.__file__),m.score14.UPSTREAM)
    store,fn=m.cache.Store("native"),m.rankwork.evaluator(m.cache)
    count=0
    for k in sorted(items,key=lambda k:(-items[k]["n"],k)):
        d=items[k]
        if "repeat" not in d or not (m.H/"native"/(k+".json")).is_file():
            continue
        path=dest/(k+".json")
        with path.with_suffix(".lock").open("a") as lock:
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if path.exists():
                continue
            t=time.monotonic()
            y,w,curves=m.arrays(k,d)
            data=m.metrics(k,d,y,w,curves,store,fn,pin,repeat=True)
            assert list(data)==list(reversed(m.ARMS))
            m.prior.write(path,dict(pin=pin,job="repeat",key=k,truth=d["truth"],rank=d["rank"],
                loc=d["loc"],seconds=time.monotonic()-t,data=data))
            count+=1
    store.close()
    print("DONE early repeat",count,time.monotonic()-start,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__=="__main__":
    assert __debug__ and Path.cwd()==m.R/"night14"
    os.umask(0o077)
    replay(sys.argv[1])
