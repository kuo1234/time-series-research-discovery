"""Pinned device adapter for the renderer only. No series features or answer files."""
import sys,os,time,subprocess
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common21 import H,P,sha,s,np,digest,env,restrict,encode

MODEL=dict(engine="e094cead6ac3a0bba3a764b2433219b34688133d61d85bf688bf9fa83b748bee",
           frame="276b3d28a66870ae179373a3cb4f602c1a9fe638b6f2722756e4f4e51a3b4ae9",
           weights="f65b63daa30d38e9c4afe87ebd40140cee700cf0a1091711248f512f48706840",
           hook="b936a00618e674ff5eac15be8f510c159a2afeb3ab625a30a929f7f4338a2ee2")
PEER=os.name=="nt"
if PEER:
    os.environ.update(OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",NUMPY_MADVISE_HUGEPAGE="0",CUDA_CACHE_DISABLE="1",
        HF_HUB_OFFLINE="1",NX_DEV="cuda")
    engine=P.parent/"vec870/code"
    weights=P.parent/"clip.safetensors"
    sys.path.insert(0,str(P.parent/"scene19/night16_all870"))
else:
    engine=Path(os.environ["ENGINE"])
    weights=Path(os.environ["WEIGHTS"])
    sys.path.insert(0,str(P/"night16_all870"))
import gcache as g

def init(allow):
    global lock
    env(True)
    if PEER:
        import msvcrt
        lock=(H/"gpu.lock").open("a+b")
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    assert dict(engine=sha(engine/"eng.py"),frame=sha(engine/"frame.npy"),weights=sha(weights),
                hook=sha(g.__file__))==MODEL
    g.setup(dict(engine=str(engine),weights=str(weights)))
    import open_clip
    t=g.torch
    g.net.requires_grad_(False)
    assert sha(g.eng.__file__)==MODEL["engine"] and not g.net.training
    assert not t.backends.cuda.matmul.allow_tf32 and not t.backends.cudnn.allow_tf32
    assert not t.is_autocast_enabled() and not g.hidden and not any(p.requires_grad for p in g.net.parameters())
    assert all(p.dtype==t.float32 for p in g.net.parameters())
    driver=subprocess.check_output(["nvidia-smi","--query-gpu=driver_version","--format=csv,noheader"],text=True).strip()
    dev=dict(gpu=t.cuda.get_device_name(),driver=driver,torch=str(t.__version__),cuda=t.version.cuda,
             clip=open_clip.__version__,python=sys.version.split()[0],numpy=np.__version__,
             model=MODEL,batch=32,tf32=False,autocast=False,dtype="float32",shape=[15,15,896])
    with t.inference_mode():
        g.eng.frame()
        g.encode(t.ones((32,240,240),device="cuda"))
    if not PEER:
        # CUDA reopens the control device when a kernel is loaded lazily.
        nodes=[Path("/dev")/n for n in ("nvidiactl","nvidia0","nvidia-uvm")]
        restrict([*allow,*nodes],[H/"geometry",H/"historical"])
    return dev

def render(x,w,t):
    samples=x[t[:,None]+np.arange(w)].astype("f")
    return g.eng.raster(g.torch.as_tensor(samples,device="cuda"))

def fp(z):
    return digest(z.contiguous().cpu().numpy())

class Device:
    """Fixed 32 slots. Share the identical slot-zero white reference between calls."""
    def __init__(self):
        t=g.torch
        self.white=t.ones((32,240,240),device="cuda",dtype=t.float32)
        self.ref=[z[:1].clone() for z in g.encode(self.white)]
        self.blank=[fp(b) for b in self.ref]
        assert len(self.ref)==3 and not g.hidden

    def batch(self,im):
        m=len(im)
        t=g.torch
        assert 0<m<=32 and im.shape==(m,240,240) and im.dtype==t.float32
        images=t.cat((im,self.white[m:]))
        layers=g.encode(images)
        assert len(layers)==3 and not g.hidden
        out={l:s.describe(z[:m],b,t).cpu().numpy() for l,z,b in zip(s.LAYERS,layers,self.ref)}
        rec=dict(real=m,pad=32-m,image=fp(images),token=[fp(z) for z in layers],
                 descriptor=[digest(v) for v in out.values()])
        return out,rec

    def bank(self,x,local=False):
        bank,log={},{}
        for w in s.ZOOM if local else s.GLOBAL:
            if w>len(x):
                continue
            start=time.monotonic()
            t=s.starts(len(x),w)
            blocks=[]
            z={l:np.empty((len(t),15,30),np.float32) for l in s.LAYERS}
            for j in range(0,len(t),32):
                q=t[j:j+32]
                d,row=self.batch(render(x,w,q))
                for l,v in d.items():
                    z[l][j:j+len(q)]=v
                blocks.append(dict(row,axis=digest(q)))
            bank[w]=(t,z)
            log[str(w)]=dict(blocks=blocks,seconds=time.monotonic()-start,
                             peak=g.torch.cuda.max_memory_allocated())
        return bank,log
