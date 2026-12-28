"""Keyed private ledgers for the post-opening jobs."""
import sys,time,resource
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parent))
from native21 import Batch,H,m,load,sha,write,env,validate_keys

def get(k):
    start=time.process_time()
    dest=root/(k+".json")
    if dest.exists():
        pin=sha(dest)
        r=load(dest,pin)
        assert (r["key"],r["pin"],r["code"],r["truth"])==(k,b.pin,code,b.items[k]["truth"])
        return k,pin
    result=inspect(b,k)
    m.prior.write(dest,dict(key=k,pin=b.pin,code=code,truth=b.items[k]["truth"],data=result,
                 rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,cpu=time.process_time()-start))
    return k,sha(dest)

def run(name,fn,pin,workers,setup=None):
    global b,root,inspect,code
    env()
    start=time.time()
    b=Batch(pin)
    root=H/name
    root.mkdir(exist_ok=True)
    assert not (root/"done.json").exists()
    inspect=fn
    code=sha(fn.__code__.co_filename)
    if setup:
        setup(b)
    with ProcessPoolExecutor(int(workers)) as pool:
        files=dict(pool.map(get,sorted(b.keys,key=lambda k:-b.items[k]["n"])))
    validate_keys(b.keys,[f.stem for f in root.glob("*.json")])
    print(name,write(root/"done.json",dict(files=files,pin=pin,code=code,driver=sha(__file__),
                                         start=start,utc=time.time())),flush=True)

def decisions(b):
    b.decisions={n:load(H/n/"done.json",b.op21["books"][n])["files"] for n in ("supply","fixed","transfer")}

def read_slates(b,k):
    v=load(H/"geometry"/(k+".json"),b.host["files"][k]["geometry"])
    assert b.meta(k)["h"]["case"]==v["case"]
    return v,*(load(H/n/(k+".json"),b.decisions[n][k]) for n in ("supply","fixed","transfer"))
