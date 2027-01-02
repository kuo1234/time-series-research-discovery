"""V20: exact input allowlist, unmodified predictor and reverse-order replay."""
import ctypes as c
import os,sys,time,resource
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

H=Path(__file__).resolve().parent
P=H.parent
sys.path[:0]=[str(H),str(P/"night20_plan"),str(P/"night19")]
import rank20 as p
from blind19 import digest,sha,read,seal,export_npz,check_time

NEW=list(p.ARMS)
FIELDS=("ref","rewired","trust","fourth","typical","flags","high")


def env():
    if not __debug__ or os.getenv("CUDA_VISIBLE_DEVICES")!="" or os.getenv("NUMPY_MADVISE_HUGEPAGE")!="0":
        raise RuntimeError("CPU-only, no huge pages, assertions required")
    assert all(os.environ[k]=="1" for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"))
    os.umask(0o077)
    return dict(python=sys.version.split()[0],numpy=np.__version__,threads=1,cuda=False)


def check_keys(expected,found):
    assert len(found)==len(expected)==870 and set(expected)==set(found)


def split(data,pins):
    j=data["J14"]
    assert j.dtype==np.float64 and j.ndim==1 and np.isfinite(j).all()
    frames={l:{w:data[f"w{w}_l{l}"] for w in p.WIDTHS if len(j)//(w//2)-1>=24} for l in (4,8,12)}
    assert len(data)==1+sum(map(len,frames.values()))
    assert pins=={a:digest(v) for a,v in data.items()}
    return j,frames


def inputs(k,d):
    path=H/"input"/(k+".npz")
    assert sha(path)==d["bundle"]
    with np.load(path,allow_pickle=False) as z:
        assert len(z.files)==len(d["pins"])
        return split(dict(z),d["pins"])


def validate(j,y,masks,records):
    assert list(y)==list(masks)==NEW
    n=len(j)
    assert list(records)==[w for w in p.WIDTHS if n//w>=48]
    union=np.zeros((4,n),bool)
    for w,r in records.items():
        m=n//w
        s,anc=p.geometry(m)
        assert set(r)==set(FIELDS)
        q=np.arange(1,m-1)
        ref=r["ref"]
        assert ref.shape==(len(q),4) and ref.dtype==np.int64
        assert (abs(s[ref]-s[q,None])>=2).all() and (np.diff(np.sort(s[ref]),axis=1)>0).all()
        shift=np.full(m,-1)
        for a in anc:
            shift[a]=np.roll(a,-(len(a)//2))
        assert (shift[ref]>=0).all() and np.array_equal(shift[ref],r["rewired"])
        d,f=r["typical"],r["fourth"]
        assert all(z.shape==q.shape and ((z>=0)&(z<=2)).all() for z in (d,f))
        assert np.array_equal(r["trust"],(d>p.EPS)&(f<=.75*d))
        peaks=j[:m*w].reshape(m,w).max(axis=1)
        assert np.array_equal(r["high"],peaks>np.median(peaks))
        flags=r["flags"]
        assert flags.dtype==bool and flags.shape==(m,4) and not flags[[0,-1]].any()
        assert not flags[q[~r["trust"]]].any() and not (flags[:,::2]&flags[:,1::2]).any()
        union[:,:m*w]|=np.repeat(flags.T,w,axis=1)
    for i,a in enumerate(NEW):
        v,u=y[a],masks[a]
        assert v.dtype==np.float64 and v.shape==j.shape and np.isfinite(v).all()
        assert u.dtype==bool and np.array_equal(u,union[i] if i<4 else np.roll(union[i-4],n//2))
        assert np.array_equal(j[~u],v[~u]) and j.min()<=v.min()<=v.max()<=j.max()
        assert (v<=j).all() if a[0]=="R" else (v>=j).all()


def unpack(k,r):
    path=H/"curves"/(k+".npz")
    assert sha(path)==r["pred"]
    with np.load(path,allow_pickle=False) as z:
        assert z.files==NEW+["mask_"+a for a in NEW]+[f"{w}_{a}" for w in r["widths"] for a in FIELDS]
        arr=dict(z)
    assert {a:digest(x) for a,x in arr.items()}==r["digest"]
    return ({a:arr[a] for a in NEW},{a:arr["mask_"+a] for a in NEW},
            {w:{a:arr[f"{w}_{a}"] for a in FIELDS} for w in r["widths"]})


def predict(job):
    k,d,reverse=job
    start=time.process_time()
    j,frames=inputs(k,d)
    y,m,r=p.predict(j,frames)
    validate(j,y,m,r)
    arr={**y,**{"mask_"+a:u for a,u in m.items()},**{f"{w}_{a}":z[a] for w,z in r.items() for a in FIELDS}}
    path=H/"curves"/(k+".npz")
    if not reverse:
        export_npz(path,arr)
    rec=dict(pred=sha(path),digest={a:digest(v) for a,v in arr.items()},widths=list(r),bundle=d["bundle"])
    unpack(k,rec)
    return k,rec,time.process_time()-start,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def isolate():
    lib=c.CDLL(None,use_errno=True)
    def checked(rc):
        if rc<0:
            raise OSError(c.get_errno(),os.strerror(c.get_errno()))
        return rc
    assert checked(lib.syscall(444,0,0,1))>=1
    mask=c.c_uint64(12)
    fd=checked(lib.syscall(444,c.byref(mask),8,0))
    class Rule(c.Structure):
        _pack_=1
        _fields_=[("access",c.c_uint64),("parent",c.c_int)]
    for path in (H/"input",H/"curves",H/"blind_inputs.json",Path("/usr"),Path("/dev/null"),
                 Path("/dev/urandom"),Path("/dev/shm"),Path(sys.prefix)/"lib",
                 Path.home()/".local/lib/python3.12/site-packages"):
        child=os.open(path,os.O_PATH|os.O_CLOEXEC)
        rule=Rule(12 if path.is_dir() else 4,child)
        checked(lib.syscall(445,fd,1,c.byref(rule),0))
        os.close(child)
    checked(lib.prctl(38,1,0,0,0))
    checked(lib.syscall(446,fd,0))
    os.close(fd)
    for path in ("vit_parallel4/private/REAL/labels","night16_all870/registry.json","night19/roster.json",
                 "night19/ledger.json","night19/input","night19/frames","night20/freeze.json","night20_plan/post20.py"):
        try:
            os.close(os.open(P/path,os.O_RDONLY))
        except PermissionError:
            continue
        raise RuntimeError("read isolation failed")
    print("DENIED labels including window, registry, roster, ledger, old input, frames, S0, post20")


def run(s0,index,workers):
    env()
    (H/"curves").mkdir()
    isolate()
    start=time.time()
    keys=read(H/"blind_inputs.json",index)
    check_keys(keys,[f.stem for f in (H/"input").iterdir()])
    with ProcessPoolExecutor(int(workers)) as pool:
        def replay(reverse):
            jobs=((k,keys[k],reverse) for k in sorted(keys,reverse=reverse))
            return list(pool.map(predict,jobs))
        fwd=replay(False)
        back=replay(True)
    assert [x[:2] for x in fwd]==[x[:2] for x in reversed(back)]
    print("S1",seal(H/"curves/blind.json",dict(s0=s0,index=index,start=start,utc=time.time(),
          files={k:r for k,r,*_ in fwd},cpu=sum(x[2] for x in fwd+back),rss=max(x[3] for x in fwd+back))))


if __name__=="__main__":
    run(*sys.argv[1:])
