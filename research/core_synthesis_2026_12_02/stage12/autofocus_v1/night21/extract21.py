"""G21, Z0/Z1, F21. Per-unit restartable archives, including synthetic controls."""
import os,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from device21 import H,P,init,Device,render,g,s,np,PEER,digest,fp
from common21 import load,write,arrays,save,check_bank,sha,encode
import phase21

CROPS=(540,600,660)

def put(bank,tag=""):
    out={}
    for w,(t,arr) in bank.items():
        out[tag+f"t{w}"]=t
        out.update({tag+f"w{w}_l{l}":v for l,v in arr.items()})
    return out

def zoom(dev,x):
    t={w:s.starts(120,w) for w in s.ZOOM}
    images=g.torch.cat([render(x,w,q) for w,q in t.items()])
    assert len(images)==25
    layers,r=dev.batch(images)
    bank={}
    offset=0
    for w,q in t.items():
        bank[w]=(q,{l:z[offset:offset+len(q)] for l,z in layers.items()})
        offset+=len(q)
    # Same number of forward slots as the three-width zoom, all spent on W60.
    q=np.resize(t[60],25)
    dup,control=dev.batch(render(x,60,q))
    return {**put(bank),**{f"dup{l}":v for l,v in dup.items()}},dict(
        bank=check_bank(bank,120,True),real=r,control=control,order=digest(q))

def phase(dev,x):
    out,log={},{}
    for w in s.GLOBAL:
        t=s.starts(len(x),w)
        q=t[sorted(set([0,len(t)//2,len(t)-1]))]
        im=render(x,w,q)
        out[f"t{w}"]=q
        for name,delta in (("left",-8),("right",8),("base",0),("dup",0)):
            z,r=dev.batch(phase21.shift(im,delta,g.torch))
            log[f"{w}/{name}"]=dict(r,axis=digest(q))
            for l,v in z.items():
                out[f"{name}{w}_{l}"]=v
                if name=="dup":
                    assert np.array_equal(v,out[f"base{w}_{l}"])
    return out,log

def synthetic(dev,x):
    """The same row always occupies the same slot; no cross-row calibration."""
    assert x.ndim==2 and x.shape[1]==1440 and 0<len(x)<=32
    out,log={},{}
    def image(j,w):
        return g.eng.raster(g.torch.as_tensor(x[:,j:j+w].astype("f"),device="cuda"))
    def record(name,frames):
        rows=[]
        desc={l:[] for l in s.LAYERS}
        for frame in frames:
            a,r=dev.batch(frame)
            rows.append(r)
            for l,z in a.items():
                desc[l].append(z)
        log[name]=rows
        for l,ls in desc.items():
            out[name+f"_{l}"]=np.stack(ls,axis=1)
    for w in s.GLOBAL:
        t=s.starts(1440,w)
        out[f"t{w}"]=t
        record(f"w{w}",(image(j,w) for j in t))
    for a in CROPS:
        for w in s.ZOOM:
            t=s.starts(120,w)
            out[f"z{a}t{w}"]=t
            record(f"z{a}w{w}",(image(a+j,w) for j in t))
        record(f"z{a}dup",(image(a+j,60) for j in np.resize(s.starts(120,60),25)))
    def enlarged(j):
        left,right=240*22//59,240*36//59
        im=image(j,60)[:,:,left:right+1]
        return g.F.interpolate(im[:,None],size=(240,240),mode="bilinear",align_corners=False)[:,0]
    record("pixel",(enlarged(j) for j in out["t60"]))
    record("direct",(image(j+22,15) for j in out["t60"]))
    assert sum(map(len,log.values()))==304
    return out,log

def plan(stage,index,extra):
    if stage.startswith("synth_"):
        assert stage in ("synth_local","synth_peer","synth_probe")
        assert stage=="synth_probe" or PEER==(stage=="synth_peer")
        source=H/stage
        jobs=load(source/"index.json",index)
        return source,jobs
    assert not PEER
    source=H/"render"
    data=load(source/"index.json",index)
    assert len(data)==870
    if stage=="global":
        return source,{k:[k,None] for k in sorted(data,key=lambda k:(-data[k]["n"],k))}
    if stage=="phase":
        sample=load(source/"sample.json",extra)
        assert len(sample)==len(set(sample))==42
        return source,{k:[k,None] for k in sample}
    assert stage in ("z0","z1")
    crops=load(H/(stage+"_crops.json"),extra)
    assert set(crops)==set(data)
    return source,{f"{k}_{a}":[k,a] for k,starts in crops.items() for a in sorted(set(starts))}

def run(stage,name,s0,index,extra=None):
    start=time.time()
    root=H/name
    root.mkdir(exist_ok=True)
    assert not (root/"done.json").exists()
    source,jobs=plan(stage,index,extra)
    fixture=stage.startswith("synth_")
    data=load(source/"index.json",index)
    paths=[source,root]
    device=init(paths)
    with g.torch.inference_mode():
        dev=Device()
        recipe=dict(s0=s0,stage=stage,index=index,extra=extra,device=device,blank=dev.blank,
                    jobs=digest(encode(jobs)),count=len(jobs))
        rec=root/"recipe.json"
        if not rec.exists():
            write(rec,recipe)
        pin=sha(rec)
        assert load(rec,pin)==recipe
        receipts={}
        last=None
        for unit,job in jobs.items():
            receipt=root/(unit+".json")
            target=root/(unit+".npz")
            if receipt.exists():
                h=sha(receipt)
                r=load(receipt,h)
                assert r["unit"]==unit and r["job"]==job and r["pin"]==pin and r["out"]==sha(target)
                receipts[unit]=h
                continue
            t0=time.monotonic()
            cpu=time.process_time()
            if fixture:
                x=arrays(source/(unit+".npz"),job["h"])["x"]
                assert x.shape==(job["n"],1440)
                out,log=synthetic(dev,x)
                parent=job["h"]
            else:
                k,a=job
                row=data[k]
                if k!=last:
                    signal=arrays(source/(k+".npz"),row["raster"])["x"]
                    assert digest(signal)==row["signal"] and len(signal)==row["n"]
                    last=k
                x=signal if a is None else signal[a:a+120]
                parent=row["signal"]
                if stage=="global":
                    bank,log=dev.bank(x)
                    log["bank"]=check_bank(bank,len(x))
                    out=put(bank)
                elif stage=="phase":
                    out,log=phase(dev,x)
                else:
                    assert len(x)==120
                    out,log=zoom(dev,x)
            if not receipts:
                # Draw the same images again, on the same device, and verify slot identity.
                if fixture:
                    q=x[:,0:60].astype("f")
                    im=g.eng.raster(g.torch.as_tensor(q,device="cuda"))
                    assert dev.batch(im)[1]==log["w60"][0]
                elif stage=="global":
                    q=s.starts(len(x),60)[:32]
                    assert dict(dev.batch(render(x,60,q))[1],axis=digest(q))==log["60"]["blocks"][0]
                elif stage!="phase":
                    ref=s.extract(g,x,s.ZOOM)
                    assert all(np.array_equal(v,out[f]) for f,v in put(ref).items())
            if target.exists():
                # A process interruption between linking the archive and its receipt.
                h=sha(target)
                other=arrays(target,h)
                assert set(other)==set(out) and all(digest(other[f])==digest(v) for f,v in out.items())
            else:
                h=save(target,out)
            receipts[unit]=write(receipt,dict(unit=unit,job=job,pin=pin,parent=parent,input=digest(x),
                out=h,size=target.stat().st_size,log=log,seconds=time.monotonic()-t0,cpu=time.process_time()-cpu,
                utc=time.time(),vram=g.torch.cuda.max_memory_allocated()))
            del out,log
            if len(receipts)==1 or len(receipts)%(5 if fixture else 25)==0:
                print(stage,len(receipts),len(jobs),round(time.time()-start,2),flush=True)
        assert set(receipts)==set(jobs)=={p.stem for p in root.glob("*.npz")}
        print("GPU",stage,write(root/"done.json",dict(recipe=pin,files=receipts,start=start,utc=time.time())))

if __name__=="__main__":
    run(*sys.argv[1:])
