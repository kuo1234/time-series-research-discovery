"""Independent uncached arm replay for a remaining slow stratum. No score cache writes."""
import sys,time,fcntl,resource,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import score17 as m


def main(pin):
    start=time.monotonic()
    items=m.setup(pin)
    (k,d),=[(k,d) for k,d in items.items() if "repeat" in d and d["n"]==20000]
    path=m.H/"repeat"/(k+".json")
    with path.with_suffix(".lock").open("a") as fd:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not path.exists()
        y,w,curves=m.arrays(k,d)
        m.s.check(Path(m.cache.__file__),m.rankwork.CACHE)
        m.s.check(Path(m.cache.basic_metrics.__file__),m.score14.UPSTREAM)
        fn=m.rankwork.evaluator(m.cache)
        from concurrent.futures import ProcessPoolExecutor
        import multiprocessing
        global inputs
        inputs=(y,w,curves,fn)
        with ProcessPoolExecutor(8,mp_context=multiprocessing.get_context("fork")) as pool:
            raw=dict(pool.map(evaluate,reversed(m.ARMS)))
        assert list(raw)==list(reversed(m.ARMS))
        m.prior.write(m.H/"split_raw.json",dict(pin=pin,rank=d["rank"],truth=d["truth"],raw=raw))
        print("SEALED",m.s.digest(m.H/"split_raw.json"),time.monotonic()-start,flush=True)
        target=m.H/"native"/(k+".json")
        if not target.exists():
            import ctypes
            lib=ctypes.CDLL(None)
            watch=lib.inotify_init1(os.O_CLOEXEC)
            assert watch>=0 and lib.inotify_add_watch(watch,os.fsencode(target.parent),0x100|0x80)>0
            while not target.exists():
                os.read(watch,65536)
            os.close(watch)
        original=m.record("native",k,pin)["data"]
        data={}
        for a,r in raw.items():
            old=original[a]
            assert r["curve"]==old["curve"]
            e={f:abs(r["metrics"][f]-old["metrics"][f]) for f in m.cache.native_keys}
            e["independent"]=abs(r["opt"]-old["opt"])
            assert max(e.values())<=1e-9
            data[a]=e
        m.prior.write(path,dict(pin=pin,job="repeat",key=k,truth=d["truth"],rank=d["rank"],loc=d["loc"],
                                seconds=time.monotonic()-start,data=data))
        print("DONE split",len(data),resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)


def evaluate(a):
    y,w,curves,fn=inputs
    x=curves[a]
    v=fn(x,y,w,False)
    assert v["status"]=="OK"
    metrics={f:v[f] for f in m.cache.native_keys}
    m.cache.validate("native",metrics)
    opt=m.native(y,x,w,m.cache.basic_metrics.generate_curve)
    return a,dict(metrics=metrics,opt=opt,curve=m.cache.digest(x))


if __name__=="__main__":
    assert __debug__
    os.umask(0o077)
    main(sys.argv[1])
