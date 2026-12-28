"""GPU helper: local normalized benchmark archives only, in-memory framed replies."""
import contextlib,hashlib,io,json,os,sys,tarfile,time
from pathlib import Path
os.environ.update(OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",
                  NUMEXPR_NUM_THREADS="1",HF_HUB_OFFLINE="1",NX_DEV="cuda",CUDA_CACHE_DISABLE="1")
sys.path.insert(0,str(Path(__file__).resolve().parent))
from gpu19 import H,LAYERS,axes,scene,np,g,sha,digest,render,layout

ARCHIVES="a7f826abab4ca3939156a96660436a916fbeeab576ce25e39ccc5235c91635eb"


def inputs(root):
    paths={k:root/k/"x.tar" for k in ("NEW","TUNE","EXTRA","OLD","OVER","REST")}
    pins={k:sha(p) for k,p in paths.items()}
    assert digest(json.dumps(pins,sort_keys=True).encode())==ARCHIVES
    signals={}
    total=0
    for path in paths.values():
        with tarfile.open(path,"r:") as stream:
            for member in stream:
                if not member.isfile() or not member.name.endswith(".npy"):
                    continue
                z=np.load(io.BytesIO(stream.extractfile(member).read()),allow_pickle=False)
                assert z.ndim==1 and z.dtype==np.float64 and np.isfinite(z).all()
                total+=1
                signals[digest(z)]=z
    assert total==870 and len(signals)==852
    return signals


def emit(header,data=b""):
    out=sys.__stdout__.buffer
    out.write(json.dumps(dict(header,bytes=len(data),hash=digest(data)),allow_nan=False).encode()+b"\n")
    out.write(data)
    out.flush()


def encode(x,test):
    arrays={}
    scales={}
    for w,t in axes(len(x)):
        # NumPy 1.x defaults to int32 on Windows; host time indices are int64.
        t=t.astype("<i8",copy=False)
        if test:
            t=t[:32]
        start=time.monotonic()
        images=[]
        blocks={l:[] for l in LAYERS}
        for i in range(0,len(t),32):
            im=render(x,w,t[i:i+32])
            images.append(digest(im.cpu().numpy()))
            z=scene.cls_batch(g,im)
            for l in LAYERS:
                blocks[l].append(z[l])
        arrays[f"t{w}"]=t
        for l in LAYERS:
            arrays[f"w{w}_l{l}"]=np.concatenate(blocks[l])
        scales[w]=dict(count=len(t),axis=digest(t),images=images,raster=digest("".join(images).encode()),
            cls={l:digest(arrays[f"w{w}_l{l}"]) for l in LAYERS},seconds=time.monotonic()-start)
    buf=io.BytesIO()
    np.savez(buf,**arrays)
    return scales,buf.getvalue()


def main():
    root=H.parents[1]
    engine=root/"vec870/code"
    weights=root/"clip.safetensors"
    signals=inputs(root/"vit_parallel2/data")
    files={"engine":sha(engine/"eng.py"),"frame":sha(engine/"frame.npy"),"weights":sha(weights)}
    code={f.name:sha(f) for f in (H/"gpu19.py",H/"blind19.py",Path(g.__file__),Path(scene.__file__),Path(__file__))}
    emit(dict(code=code,files=files,archives=ARCHIVES,signals=len(signals)))
    first=json.loads(sys.stdin.buffer.readline())
    assert first["code"]==code and first["files"]==files
    g.setup(dict(engine=str(engine),weights=str(weights)))
    import open_clip
    assert sha(g.eng.__file__)==files["engine"] and not g.net.training
    g.net.requires_grad_(False)
    with g.torch.inference_mode():
        x=signals[first["sample"]]
        check=layout(render(x,60,scene.schedule(len(x),60)[:32]))
        emit(dict(device=g.torch.cuda.get_device_name(),torch=str(g.torch.__version__),clip=open_clip.__version__,
                  python=sys.version.split()[0],numpy=np.__version__,check=check))
        for line in sys.stdin.buffer:
            job=json.loads(line)
            x=signals[job["input"]]
            assert digest(x)==job["input"] and len(x)==job["n"]
            scales,payload=encode(x,job["test"])
            emit(dict(job=job,scales=scales,peak=g.torch.cuda.max_memory_allocated()),payload)


if __name__=="__main__":
    assert __debug__
    with contextlib.redirect_stdout(sys.stderr):
        main()
