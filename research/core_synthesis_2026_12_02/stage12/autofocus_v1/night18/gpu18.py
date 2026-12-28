"""Synthetic only. Fixed image axis, nine preassigned sites, 28 views per case."""
import sys,time,json,hashlib
from pathlib import Path
from collections import defaultdict,Counter
P=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(P/"night16/gpu"))
from run_gpu import g,idle,now,save,np
G=P/"g18"
KINDS=["clean","repeat","single","pair2","pair3","pair6","pair16","pair59","long","mixed"]
FAMILIES=["periodic","trend","noise","step","variance","mixed_freq"]

def fixtures():
    rng=np.random.default_rng(18)
    t=np.arange(960)
    for f,bg in enumerate(FAMILIES):
        for i in range(16):
            phase=rng.random()*6.28
            z=rng.normal(size=len(t)).clip(-3,3)
            wave=np.sin(t*2*np.pi/(49+i)+phase)
            baseline=(.09*wave,.22*(t/960-.5)+.025*wave,.035*z,
                      .12*(t>=470)-.06+.02*wave,z*np.where(t<465,.01,.047),
                      .07*wave+.05*np.cos(t*.235+phase))[f]
            base=.5+baseline+.003*z
            sign=(-1)**i
            amp=sign*(.18 if (i//2)%2 else .29)
            center=30+(i%3-1)
            sites=np.arange(-4,5)*6+center
            p=16*center+(i*7+f*3)%16
            for kind in KINDS:
                x=base.copy()
                singles=[]
                long=[]
                if kind=="repeat":
                    x[t%80==p%80]+=amp
                if kind in ("single","mixed") or kind.startswith("pair"):
                    singles=[p]
                    if kind.startswith("pair"):
                        singles.append(p+int(kind[4:]))
                    x[singles]+=amp
                if kind in ("long","mixed"):
                    start=p-124 if kind=="mixed" else p-60
                    long=list(range(start,start+121))
                    x[long]+=amp*.65
                assert x.min()>=0 and x.max()<=1
                yield bg,i,kind,x.astype("float32"),sites,singles,long

def views(img,sites):
    out=[img]
    for mode in ("neighbor","blank","identity"):
        for c in sites:
            v=img.clone()
            a=4*c
            if mode=="blank":
                v[:,a:a+4]=1.
            else:
                b=a-4 if mode=="neighbor" else a
                v[:,a:a+4]=img[:,b:b+4]
            out.append(v)
    return out

def readout(layers,im,sites):
    # Full-image ink load, using the original 3..8 flank median on the 60-cell axis.
    load=(1-im).sum(0)
    cells=load.reshape(60,4).sum(1)
    ink=[]
    for c in sites:
        d=abs(np.arange(60)-c)
        ink.append(cells[c]-np.median(cells[(d>=3)&(d<=8)]))
    scores={"ink":np.array(ink)}
    for tag,z in zip(("L4","L12"),layers):
        cols=sites//4
        neighbors=cols[:,None]+np.array([-1,1])
        assert np.all((neighbors>=0)&(neighbors<15))
        original=z[0].mean(0)
        def unit(t):
            return t/np.maximum(1e-12,np.linalg.norm(t,axis=-1,keepdims=True))
        scores[tag+"_original"]=1-(unit(original[cols])*unit(original.mean(0))).sum(-1)
        for j,mode in enumerate(("neighbor","blank","identity")):
            a=z[1+j*9:10+j*9]
            diff=(1-(a*z[0]).sum(-1)).mean(1)
            change=diff[np.arange(9)[:,None],neighbors].mean(1)
            if mode=="identity":
                assert np.array_equal(a,np.broadcast_to(z[0],a.shape))
            scores[tag+"_"+mode]=change-np.median(change)
            if mode!="identity":
                scores[tag+"_"+mode+"_shift"]=np.roll(scores[tag+"_"+mode],1)
    out={}
    for name,v in scores.items():
        order=np.argsort(-v,kind="stable")[:2]
        for policy in ("early","ink"):
            pts=[]
            for t in sites[order]:
                px=4*t
                dx=int(load[px:px+4].argmax()) if policy=="ink" else 0
                pts.append(int(16*t+4*dx))
            out[name+"/"+policy]=dict(score=float(v.max()),marks=pts,cells=sites[order].tolist())
    return out

def run(engine,weights):
    import torch
    idle()
    G.mkdir()
    started=now()
    code=g.digest(Path(__file__))
    manifest=[]
    for bg,i,kind,x,sites,singles,long in fixtures():
        manifest.append([bg,i,kind,hashlib.sha256(x.tobytes()).hexdigest(),sites.tolist(),singles,long])
    freeze=save(G/"design.json",dict(start=started,code=code,manifest=manifest))
    eng,encode=g.setup(Path(engine).resolve(),Path(weights).resolve(),"cuda")
    t=time.monotonic()
    for block in ("dev","holdout"):
        jobs=[(j,x,sites) for j,(_,i,_,x,sites,*_) in enumerate(fixtures()) if (i<8)==(block=="dev")]
        assert len(jobs)==480
        outputs={}
        with torch.inference_mode():
            for offset in range(0,480,2):
                part=jobs[offset:offset+2]
                image=eng.raster(torch.tensor(np.stack([x for _,x,_ in part]),device="cuda"))
                stack=torch.stack([v for img,(_,_,sites) in zip(image,part) for v in views(img,sites)])
                features=[encode(chunk) for chunk in stack.split(8)]
                layers=[torch.cat([f[layer] for f in features]).cpu().numpy() for layer in (0,2)]
                for r,(j,_,sites) in enumerate(part):
                    outputs[j]=readout([a[r*28:r*28+28] for a in layers],image[r].cpu().numpy(),sites)
        assert g.digest(Path(__file__))==code
        pin=save(G/(block+".json"),dict(freeze=freeze,outputs=outputs,utc=now()))
        print(block,pin,time.monotonic()-t,flush=True)
        if block=="dev":
            dev=pin
            normal=[v for j,v in outputs.items() if manifest[j][2] in ("clean","repeat")]
            assert len(normal)==96
            thresholds={a:float(np.quantile([r[a]["score"] for r in normal],.95,method="higher")) for a in normal[0]}
            lock=save(G/"lock.json",dict(dev=dev,thresholds=thresholds,utc=now()))
    print("GPU",save(G/"receipt.json",dict(freeze=freeze,code=code,dev=dev,lock=lock,holdout=pin,
          elapsed=time.monotonic()-t,peak_bytes=torch.cuda.max_memory_allocated(),images=26880,utc=now())))

if __name__=="__main__":
    assert __debug__
    run(*sys.argv[1:])
