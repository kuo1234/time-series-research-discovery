"""One on-site FP32 pass over complete frames, restartable at file boundaries."""
import os,sys,time,subprocess
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from blind19 import H,P,LAYERS,scene,np,g,config,axes,sha,digest,read,seal,export_npz,features,inputs


def layout(images):
    other={}
    def capture(layer):
        def check(module,args,out):
            assert out.ndim==3 and out.shape[2]==896
            axis=list(out.shape[:2]).index(226)
            other[layer]=out.select(axis,0).detach().cpu().numpy().copy()
        return check
    blocks=g.net.visual.transformer.resblocks
    hooks=[blocks[l-1].register_forward_hook(capture(l)) for l in LAYERS]
    ref=scene.cls_batch(g,images)
    for h in hooks:
        h.remove()
    assert all(np.array_equal(ref[l],other[l]) for l in LAYERS) and not g.hidden
    split=[scene.cls_batch(g,m) for m in images.split(7)]
    diff={}
    for l,z in ref.items():
        v=np.concatenate([a[l] for a in split])
        def order(x):
            u=x.astype(float)
            return scene.mid(scene.transitions(scene.states(u/np.linalg.norm(u,axis=1,keepdims=True)))[0])
        a,b=order(z),order(v)
        diff[l]=dict(max_abs=float(np.abs(z-v).max()),mean_abs=float(np.abs(z-v).mean()),
                     rank_changes=int((a!=b).sum()),max_rank=float(np.abs(a-b).max()),centers=len(a))
    return diff


def render(x,w,t):
    pixels=x[t[:,None]+np.arange(w)].astype("f")
    return g.eng.raster(g.torch.as_tensor(pixels,device="cuda"))


def extract(k,d,pin):
    path=H/"input"/(k+".npz")
    assert sha(path)==d["bundle"]
    with np.load(path,allow_pickle=False) as data:
        x=data["x"]
    assert digest(x)==d["x"] and x.shape==(d["n"],)
    arrays,scales={},{}
    for w,t in axes(len(x)):
        start=time.monotonic()
        images=[]
        layers={l:np.empty((len(t),896),dtype="f") for l in LAYERS}
        for i in range(0,len(t),32):
            im=render(x,w,t[i:i+32])
            images.append(digest(im.cpu().numpy()))
            tokens=scene.cls_batch(g,im)
            for l in LAYERS:
                layers[l][i:i+32]=tokens[l]
        arrays[f"t{w}"]=t
        for l in LAYERS:
            arrays[f"w{w}_l{l}"]=layers[l]
        scales[w]=dict(count=len(t),axis=digest(t),images=images,raster=digest("".join(images).encode()),
                       cls={l:digest(z) for l,z in layers.items()},seconds=time.monotonic()-start)
    output=export_npz(H/"frames"/(k+".npz"),arrays)
    return seal(H/"receipts"/(k+".json"),dict(s0=pin,key=k,input=d,scales=scales,output=output))


def run(pin,engine,weights):
    cfg=config(pin)
    assert sha(Path(engine)/"eng.py")==cfg["engine"] and sha(Path(engine)/"frame.npy")==cfg["frame"]
    assert sha(weights)==cfg["weights"] and not (H/"gpu.json").exists()
    for name in ("frames","receipts","samples"):
        (H/name).mkdir(exist_ok=True)
    os.environ.update(NX_DEV="cuda",HF_HUB_OFFLINE="1",CUDA_CACHE_DISABLE="1")
    g.setup(dict(engine=engine,weights=weights))
    import open_clip
    assert sha(g.eng.__file__)==cfg["engine"] and not g.net.training
    g.net.requires_grad_(False)
    items=cfg["inputs"]
    smoke=cfg["smoke"]
    start=time.time()
    done={}
    restored=0
    with g.torch.inference_mode():
        with np.load(H/"input"/(smoke[0]+".npz"),allow_pickle=False) as data:
            x=data["x"]
        assert digest(x)==items[smoke[0]]["x"]
        check=layout(render(x,60,scene.schedule(len(x),60)[:32]))
        print("HOOK",check)
        order=smoke+sorted(items.keys()-set(smoke),key=lambda k:(-items[k]["n"],k))
        for k in order:
            d=items[k]
            path=H/"receipts"/(k+".json")
            if path.exists():
                done[k]=sha(path)
                features(k,d,pin,done[k])
                restored+=1
            else:
                done[k]=extract(k,d,pin)
            if len(done)==2:
                for l in LAYERS:
                    examples=[]
                    for q in smoke:
                        layers=features(q,items[q],pin,done[q])
                        sample=H/"samples"/f"{q}-{l}.npz"
                        if not sample.exists():
                            export_npz(sample,dict(j14=inputs(q,items[q]),**{f"w{w}":z for w,z in layers[l].items()}))
                        examples.append(sample)
                    subprocess.run([sys.executable,"-B","check_host.py",*examples],cwd=P/"night19_plan",check=True)
                print("SMOKE",len(done))
            if len(done)%25==0:
                print("FILES",len(done),round(time.time()-start,2))
    assert cfg==config(pin) and done.keys()==items.keys()
    print("GPU",seal(H/"gpu.json",dict(s0=pin,start=start,utc=time.time(),receipts=done,
        restored=restored,check=check,device=g.torch.cuda.get_device_name(),torch=str(g.torch.__version__),
        clip=open_clip.__version__,peak=g.torch.cuda.max_memory_allocated())))


if __name__=="__main__":
    assert __debug__ and all(os.environ[k]=="1" for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"))
    os.umask(0o077)
    run(*sys.argv[1:])
