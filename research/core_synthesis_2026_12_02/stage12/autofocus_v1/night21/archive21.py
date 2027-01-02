"""Real NPZ transport for the frozen reader. No label, renderer or geometry access."""
from pathlib import Path
import resource,sys,time
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common21 import H,P,s,np,sha,digest,load,arrays,save,write,restrict,env
import read21

STAGES={"g21":"global","base21":"z0","extra21":"z1"}

class RealBank(dict):
    """Keep the canonical fields and resolve only the frozen reader's short lookups."""
    aliases={f"w{w}_{l}":f"w{w}_l{l}" for w in s.GLOBAL+s.ZOOM for l in s.LAYERS}

    def __init__(self,data,local):
        widths=s.ZOOM if local else s.GLOBAL
        keys={f"t{w}" for w in widths}|{f"w{w}_l{l}" for w in widths for l in s.LAYERS}
        if local:
            keys.update(f"dup{l}" for l in s.LAYERS)
        s.check(set(data)==keys,"unexpected real bank fields")
        super().__init__(data)

    def __missing__(self,key):
        return self[self.aliases[key]]

def compute(stage,rec,data):
    assert stage in STAGES.values()
    return read21.compute(stage,rec,RealBank(data,stage!="global"))

def item(job):
    k,h,reverse=job
    start=time.process_time()
    rec=load(src/(k+".json"),h)
    assert rec["unit"]==k and rec["pin"]==recipe
    out=compute(stage,rec,arrays(src/(k+".npz"),rec["out"]))
    assert all(np.isfinite(v).all() for v in out.values())
    path=dest/(k+".npz")
    if not reverse and not path.exists():
        save(path,out)
    pin=sha(path)
    old=arrays(path,pin)
    assert old.keys()==out.keys()
    for name,v in out.items():
        u=old[name]
        assert u.shape==v.shape and u.dtype==v.dtype and u.tobytes()==v.tobytes()
    fields={a:digest(np.ascontiguousarray(v)) for a,v in out.items()}
    return k,dict(output=pin,input=h,fields=fields),time.process_time()-start,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

def run(folder,pin,addendum,workers):
    global src,dest,recipe,stage
    env()
    ext=load(H/"transport.json",addendum)
    assert all(sha(H/n)==h for n,h in ext["code"].items())
    s0=ext["s0"]
    assert all(sha(P/n)==h for n,h in load(H/"freeze.json",s0)["code"].items())
    stage=STAGES[folder]
    src,dest=H/folder,H/(folder+"_read")
    dest.mkdir(exist_ok=True)
    assert not (dest/"done.json").exists()
    restrict([src,dest],[H/"render",H/"geometry",H/"historical",H/"history"])
    start=time.time()
    book=load(src/"done.json",pin)
    recipe=book["recipe"]
    cfg=load(src/"recipe.json",recipe)
    files=book["files"]
    assert cfg["stage"]==stage and cfg["s0"]==s0 and cfg["count"]==len(files)
    assert set(files)=={p.stem for p in src.glob("*.npz")}
    with ProcessPoolExecutor(int(workers)) as pool:
        def replay(reverse):
            result=list(pool.map(item,((k,files[k],reverse) for k in sorted(files,reverse=reverse))))
            print(stage,"reverse" if reverse else "forward",len(result),time.time()-start,flush=True)
            return result
        forward,back=replay(False),replay(True)
    assert [v[:2] for v in forward]==[v[:2] for v in reversed(back)]
    assert set(files)=={p.stem for p in dest.glob("*.npz")}
    print("READ",stage,write(dest/"done.json",dict(s0=s0,transport=addendum,gpu=pin,stage=stage,
          files={k:r for k,r,*_ in forward},cpu=sum(v[2] for v in forward+back),
          rss=max(v[3] for v in forward+back),start=start,utc=time.time())))

if __name__=="__main__":
    run(*sys.argv[1:])
