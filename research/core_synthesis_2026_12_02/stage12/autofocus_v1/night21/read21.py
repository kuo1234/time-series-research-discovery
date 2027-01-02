"""CPU only. Read descriptor banks without original samples, proposals, controls or truth."""
import sys,time,resource
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common21 import H,s,loc,np,digest,sha,arrays,load,save,write,restrict,env,check_bank,encode
import phase21

def bank(data,n,tag=""):
    widths=s.ZOOM if n==120 else s.GLOBAL
    return {w:(data[tag+f"t{w}"],{l:data[tag+f"w{w}_{l}"] for l in s.LAYERS}) for w in widths if w<=n}

def readout(b,n,detail=False):
    local=n==120
    curves,masks=s.read(n,b,local)
    result={**curves,**{f"dual{w}":v for w,v in masks.items()}}
    for w,(t,z) in b.items():
        _,a,j=s.geometry(n,w)
        visible=np.zeros(n,bool)
        for start in t[j]:
            visible[start:start+w]=True
        assert np.array_equal(visible,masks[w])
        if not detail:
            continue
        for arm in s.MAIN:
            shape=s.profile(z[4],arm=="T21")
            first=s.paint(n,w,t,a,s.depth(shape[a]))
            second=s.paint(n,w,t,j,s.depth(shape[j])) if len(j) else np.full(n,np.nan)
            value=np.fmin(first,second)
            result[f"{arm}_{w}_both"]=value
            result[f"{arm}_{w}_a"]=first
            result[f"{arm}_{w}_b"]=np.where(visible,second,0.)
            if w==60:
                assert np.array_equal(value,curves[arm+"_60"])
    if detail:
        for arm in s.MAIN:
            v=np.stack([result[f"{arm}_{w}_both"] for w in b])
            assert np.array_equal(v.max(0),curves[arm])
            result[arm+"_winner"]=np.array(list(b),np.int16)[v.argmax(0)]
    return result

def zoom_control(out,dup):
    assert dup.shape==(25,15,30)
    # Use the same three W60 frames on each redraw. Repeated slots never gain extra votes.
    repeat=np.stack([dup[i::3].mean(0,dtype=np.float64) for i in range(3)])
    out["Z60_REPEAT"]=s.views(120,60,repeat)[0]
    out["Z60_REPEAT_MAX"]=np.asarray(max(abs(dup[j]-dup[j%3]).max() for j in range(25)))

def phased(data):
    ret={}
    rng=np.random.Generator(np.random.PCG64(2102))
    for w in s.GLOBAL:
        ids,col=phase21.aligned(w)
        ret[f"t{w}"]=data[f"t{w}"]
        ret[f"ids{w}"]=ids
        ret[f"cols{w}"]=col
        for l in s.LAYERS:
            views={u:data[f"{u}{w}_{l}"] for u in ("base","dup","left","right")}
            assert np.array_equal(views["dup"],views["base"])
            base=views["base"]
            perm=rng.random((*base.shape[:2],15)).argsort(axis=-1)
            views["shuffle"]=np.take_along_axis(base,np.concatenate([perm,perm+15],axis=-1),axis=-1)
            for u,d in views.items():
                c=col[0 if u=="left" else 2 if u=="right" else 1]
                ret[f"mae_{w}_{l}_{u}"]=np.mean(np.abs(d[:,c]-base[:,col[1]]),axis=(1,2),dtype=float)
            for arm in s.MAIN:
                key=f"{arm}_{w}_{l}_"
                scores={u:s.depth(s.profile(z,arm=="T21")) for u,z in views.items()}
                for name,j in (("left",0),("base",1),("right",2),("dup",1),("shuffle",1)):
                    ret[key+name]=scores[name][:,col[j]]
                ret[key+"aligned"]=np.minimum(ret[key+"left"],ret[key+"right"])
                ret[key+"wrong"]=np.minimum(scores["left"][:,col[1]],scores["right"][:,col[1]])
                ret[key+"repeat"]=np.minimum(ret[key+"base"],ret[key+"dup"])
    return ret

def synth_one(data,i):
    def part(tag,n):
        return bank({k:(v if v.ndim==1 else v[i]) for k,v in data.items() if k.startswith(tag)},n,tag)
    result=readout(part("",1440),1440)
    for a in (540,600,660):
        tag=f"z{a}"
        local=readout(part(tag,120),120)
        zoom_control(local,data[tag+"dup_4"][i])
        result.update({tag+k:v for k,v in local.items()})
    for tag in ("pixel","direct"):
        for l in s.LAYERS:
            x=data[f"{tag}_{l}"][i]
            result[f"{tag}_{l}"]=s.depth(x)[:,s.columns(15)]
    return result

def compute(stage,rec,data):
    if stage=="global":
        n=int(data["t60"][-1])+60
        b=bank(data,n)
        check_bank(b,n,False,rec["log"]["bank"])
        assert set(data)=={f"t{w}" for w in b}|{f"w{w}_l{l}" for w in b for l in s.LAYERS}
        return readout(b,n,True)
    if stage in ("z0","z1"):
        b=bank(data,120)
        check_bank(b,120,True,rec["log"]["bank"])
        out=readout(b,120)
        zoom_control(out,data["dup4"])
        return out
    if stage=="phase":
        return phased(data)
    assert stage.startswith("synth_")
    parts=[synth_one(data,i) for i in range(rec["job"]["n"])]
    return {k:np.stack([p[k] for p in parts]) for k in parts[0]}

def item(job):
    k,h,reverse=job
    start=time.process_time()
    r=load(root/(k+".json"),h)
    assert r["unit"]==k and r["pin"]==recipe
    data=arrays(root/(k+".npz"),r["out"])
    out=compute(stage,r,data)
    assert all(np.isfinite(v).all() for v in out.values())
    path=dest/(k+".npz")
    if not reverse and not path.exists():
        save(path,out)
    pin=sha(path)
    old=arrays(path,pin)
    assert old.keys()==out.keys() and all(v.dtype==old[name].dtype and v.shape==old[name].shape and
         v.tobytes()==old[name].tobytes() for name,v in out.items())
    fields={a:digest(np.ascontiguousarray(v)) for a,v in out.items()}
    return k,dict(output=pin,input=h,fields=fields),time.process_time()-start,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

def main(folder,pin,s0,workers):
    global root,dest,recipe,stage
    env()
    root=H/folder
    dest=H/(folder+"_read")
    dest.mkdir(exist_ok=True)
    assert not (dest/"done.json").exists()
    restrict([root,dest],[H/"render",H/"geometry",H/"historical"])
    start=time.time()
    meta=load(root/"done.json",pin)
    recipe=meta["recipe"]
    cfg=load(root/"recipe.json",recipe)
    stage=cfg["stage"]
    files=meta["files"]
    assert len(files)==cfg["count"] and cfg["s0"]==s0 and set(files)=={q.stem for q in root.glob("*.npz")}
    with ProcessPoolExecutor(int(workers)) as pool:
        def replay(reverse):
            jobs=((k,files[k],reverse) for k in sorted(files,reverse=reverse))
            out=list(pool.map(item,jobs))
            print(stage,"reverse" if reverse else "forward",len(out),round(time.time()-start,2),flush=True)
            return out
        forward=replay(False)
        back=replay(True)
    assert [x[:2] for x in forward]==[x[:2] for x in reversed(back)]
    assert set(files)=={q.stem for q in dest.glob("*.npz")}
    print("READ",stage,write(dest/"done.json",dict(s0=s0,gpu=pin,stage=stage,files={k:r for k,r,*_ in forward},
          cpu=sum(v[2] for v in forward+back),rss=max(v[3] for v in forward+back),start=start,utc=time.time())))

if __name__=="__main__":
    main(*sys.argv[1:])
