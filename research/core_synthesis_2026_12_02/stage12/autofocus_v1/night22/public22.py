"""GPU on a pre-existing benchmark replica. No host roster, labels or geometry."""
import os,sys,time,hashlib,json,io,tarfile
from pathlib import Path
os.environ.update(OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",
    NUMEXPR_NUM_THREADS="1",NUMPY_MADVISE_HUGEPAGE="0",CUDA_CACHE_DISABLE="1",
    HF_HUB_OFFLINE="1",NX_DEV="cuda")
H=Path(__file__).resolve().parent
BASE=H.parent
PREV=BASE/"exp21/night21"
sys.path[:0]=[str(H),str(PREV)]
from device21 import Device,init,render,g,fp,s,np,digest,sha,encode
from common21 import load,write,save,arrays
from signed22 import project,layer4
import background22 as bg

ARCHIVES="a7f826abab4ca3939156a96660436a916fbeeab576ce25e39ccc5235c91635eb"
INPUTS="674cb131112487fc1394579dd3551f9c6d6cf2394040b5b5209cf2b35df03c4d"
PROBE="0384073bc6700f47fbb1242e97387708dcfff32dec597796434615b533162a2e"
S0="f0bbf60ab8097029c83e2eca58201737447b7b4054108950b09af7d8736566a9"

def signals():
    paths={k:BASE/"vit_parallel2/data"/k/"x.tar" for k in ("NEW","TUNE","EXTRA","OLD","OVER","REST")}
    assert digest(json.dumps({k:sha(p) for k,p in paths.items()},sort_keys=True).encode())==ARCHIVES
    data={}
    count=0
    for p in paths.values():
        with tarfile.open(p,"r:") as stream:
            for m in stream:
                if m.isfile() and m.name.endswith(".npy"):
                    x=np.load(io.BytesIO(stream.extractfile(m).read()),allow_pickle=False)
                    assert x.ndim==1 and x.dtype==np.float64 and np.isfinite(x).all()
                    data[digest(x)]=x
                    count+=1
    assert (count,len(data))==(870,852)
    assert digest(encode({k:len(x) for k,x in data.items()}))==INPUTS
    return data

def batch(dev,x,w,q,repeat,full):
    m=len(q)
    def raster():
        return g.torch.cat([render(x,w,q),dev.white[m:]])
    im=raster()
    z=layer4(g,im)
    e=s.describe(z[:m],dev.ref[0],g.torch).cpu().numpy()
    raw=z[:m].contiguous().cpu().numpy()
    u,v=project(raw,dev.blank_cpu)
    row=dict(image=fp(im),real=m,pad=32-m,axis=digest(q),token=digest(raw),
             energy=digest(e),main=digest(u),second=digest(v),repeat=repeat,full=full)
    if repeat:
        im2=raster()
        assert g.torch.equal(im,im2)
        z2=g.encode(im2)[0] if full else layer4(g,im2)
        assert g.torch.equal(z,z2)
        assert np.array_equal(e,s.describe(z2[:m],dev.ref[0],g.torch).cpu().numpy())
        if full:
            assert np.array_equal(u,bg.signed30(raw,dev.blank_cpu))
    return (e,u,v),row

def collect(dev,x,full=False,probe=False):
    outputs,logs={},{}
    for w in s.GLOBAL:
        t=s.starts(len(x),w).astype('<i8',copy=False)
        assert np.array_equal(t,bg.axes(len(x),w)[0])
        frames=(len(t)+31)//32
        reps={0,frames//2,frames-1}
        use=sorted(reps) if probe else range(frames)
        parts,blocks=[],[]
        for j in use:
            q=t[32*j:32*j+32]
            result,rec=batch(dev,x,w,q,j in reps,full and j in reps)
            parts.append(result)
            blocks.append(rec)
        outputs[f't{w}']=np.concatenate([t[32*j:32*j+32] for j in use])
        for field,values in zip(('energy','signed','second'),zip(*parts)):
            outputs[f'{field}{w}']=np.concatenate(values)
        logs[str(w)]=blocks
    return outputs,logs

def run(mode,add):
    assert os.name=="nt" and __debug__ and mode in ("probe","bank")
    start=time.time()
    data=signals()
    keys=sorted(data,key=lambda k:(-len(data[k]),k))
    prev=load(PREV/"smoke1/done.json",PROBE)
    device=init([])
    assert device==prev["device"]
    code={p:sha(H/p) for p in ("signed22.py","public22.py","background22.py")}
    root=H/mode
    root.mkdir(exist_ok=True)
    assert not (root/"done.json").exists()
    with g.torch.inference_mode():
        dev=Device()
        assert dev.blank==prev["blank"]
        dev.blank_cpu=dev.ref[0].contiguous().cpu().numpy()
        recipe=dict(s0=S0,add=add,code=code,device=device,blank=dev.blank,inputs=INPUTS,
                    archive=ARCHIVES,mode=mode,seeds=[2207,2209],order=digest(encode(keys)))
        path=root/"recipe.json"
        if not path.exists():
            write(path,recipe)
        pin=sha(path)
        assert load(path,pin)==recipe
        receipt={}
        units=[0,len(keys)//2,len(keys)-1] if mode=="probe" else range(len(keys))
        if mode=="bank":
            probe=load(H/"probe/recipe.json",sha(H/"probe/recipe.json"))
            assert probe["code"]==code and probe["device"]==device
        for i in units:
            k=keys[i]
            p=root/f"{i:04}.npz"
            r=root/f"{i:04}.json"
            if r.exists():
                rec=load(r,sha(r))
                assert rec["pin"]==pin and rec["signal"]==k and rec["output"]==sha(p)
            else:
                t0=time.monotonic()
                cpu=time.process_time()
                x=data[k]
                values,logs=collect(dev,x,i in (0,len(keys)//2,len(keys)-1),mode=="probe")
                if p.exists():
                    old=arrays(p,sha(p))
                    assert old.keys()==values.keys() and all(digest(old[f])==digest(v) for f,v in values.items())
                else:
                    save(p,values)
                write(r,dict(pin=pin,signal=k,n=len(x),output=sha(p),blocks=logs,utc=time.time(),
                             cpu=time.process_time()-cpu,wall=time.monotonic()-t0,vram=g.torch.cuda.max_memory_allocated()))
            receipt[f"{i:04}"]=sha(r)
            if len(receipt)<5 or len(receipt)%10==0:
                print(mode,len(receipt),len(units),round(time.time()-start,2),flush=True)
        assert len(receipt)==len(units)
        print("DONE",write(root/"done.json",dict(pin=pin,start=start,utc=time.time(),files=receipt)))

if __name__=="__main__":run(*sys.argv[1:])
