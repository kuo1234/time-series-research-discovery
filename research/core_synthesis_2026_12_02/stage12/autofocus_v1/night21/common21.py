"""Shared private-file contracts. No evaluation imports."""
import ctypes as c
import hashlib,json,os,sys,time,uuid
from pathlib import Path
import numpy as np

H=Path(__file__).resolve().parent
P=H.parent
PLAN=P/"night21_plan"
sys.path.insert(0,str(PLAN))
import space21 as s
import locate21 as loc

def digest(x):
    return hashlib.sha256(x).hexdigest()

def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def unique(items):
    d=dict(items)
    s.check(len(d)==len(items),"duplicate key")
    return d

def load(p,h):
    raw=Path(p).read_bytes()
    s.check(digest(raw)==h,"receipt mismatch")
    return json.loads(raw,object_pairs_hook=unique)

def encode(obj):
    return json.dumps(obj,sort_keys=True,allow_nan=False,separators=(",",":")).encode()

def write(p,obj):
    p=Path(p)
    tmp=p.with_name(uuid.uuid4().hex+".pending")
    with tmp.open("xb") as f:
        if callable(obj):
            obj(f)
        else:
            f.write(encode(obj))
        f.flush()
        os.fsync(f.fileno())
    os.link(tmp,p)
    tmp.unlink()
    return sha(p)

def save(p,arrays):
    return write(p,lambda f:np.savez(f,**arrays))

def arrays(p,h):
    s.check(sha(p)==h,"wrong archive")
    with np.load(p,allow_pickle=False) as z:
        s.check(len(set(z.files))==len(z.files),"duplicate arrays")
        return dict(z)

def axis(n,w):
    a=set(range(0,n-w+1,w))|{n-w}
    b=set(range(w//2,n-w+1,w))-a
    t=sorted(a|b)
    return tuple(np.array(x,np.int64) for x in (t,[i for i,j in enumerate(t) if j in a],
                                                [i for i,j in enumerate(t) if j in b]))

def legal(n,boxes,first,ctx):
    valid=np.ones(n-60,bool)
    for l,r in list(boxes)+[(i,i+61) for i in [first,*ctx]]:
        valid[max(0,l-60):r]=False
    return np.flatnonzero(valid)

def check_bank(b,n,local=False,pin=None):
    widths=s.ZOOM if local else s.GLOBAL
    s.check(set(b)=={w for w in widths if w<=n},"missing scale")
    out={}
    for w,(t,z) in b.items():
        u,a,v=axis(n,w)
        s.check(t.dtype==np.int64 and np.array_equal(t,u) and set(z)==set(s.LAYERS),"axis")
        h=dict(t=digest(t),a=digest(a),b=digest(v),frames=len(t))
        for l,x in z.items():
            s.check(x.dtype==np.float32 and x.shape==(len(t),15,30) and
                    np.isfinite(x).all() and x.min()>=0 and x.max()<=4.001,"tensor")
            h[str(l)]=digest(x)
        out[str(w)]=h
    s.check(pin is None or out==pin,"layer or content mismatch")
    return out

def restrict(allow,extra=()):
    """Linux Landlock. Allow reads only within the current stage and runtime."""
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
    for path in [*allow,Path("/usr"),Path("/dev/null"),Path("/dev/urandom"),Path("/dev/shm"),
                 Path(sys.prefix)/"lib",Path.home()/".local/lib/python3.12/site-packages"]:
        child=os.open(path,os.O_PATH|os.O_CLOEXEC)
        rule=Rule(12 if path.is_dir() else 4,child)
        checked(lib.syscall(445,fd,1,c.byref(rule),0))
        os.close(child)
    checked(lib.prctl(38,1,0,0,0))
    checked(lib.syscall(446,fd,0))
    os.close(fd)
    tests=[P/k for k in ("vit_parallel4/private/REAL/labels","night16_all870/registry.json",
            "night19/roster.json","night20/ledger.json","night19/input","night21_plan/post21.py")]
    for path in tests+list(extra):
        try:
            os.close(os.open(path,os.O_RDONLY))
        except PermissionError:
            continue
        raise RuntimeError("read isolation failed")
    print("DENIED",len(tests)+len(extra),flush=True)

def env(gpu=False):
    if not __debug__ or os.getenv("NUMPY_MADVISE_HUGEPAGE")!="0":
        raise RuntimeError("check interpreter or memory settings")
    assert gpu or os.getenv("CUDA_VISIBLE_DEVICES")==""
    assert all(os.environ[k]=="1" for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"))
    os.umask(0o077)
