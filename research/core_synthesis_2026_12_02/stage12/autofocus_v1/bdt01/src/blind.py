"""Linux prediction worker: only framed bytes (frozen ordinal + numeric NPZ) on stdin."""
import sys,os,ctypes,io,struct,json,resource,time,hashlib,zipfile
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import selector
if not __debug__:raise RuntimeError('assertions required')

def restrict():
    # Linux arm64 and x86_64. Deny all filesystem access rights, no allow rules.
    c=ctypes.CDLL(None,use_errno=True);abi=c.syscall(444,0,0,1);assert abi>=3
    mask=(1<< (16 if abi>=5 else 15))-1
    attr=ctypes.c_uint64(mask);fd=c.syscall(444,ctypes.byref(attr),8,0);assert fd>=0
    assert c.prctl(38,1,0,0,0)==0 and c.syscall(446,fd,0)==0;os.close(fd)
    try:os.open(__file__,os.O_RDONLY)
    except PermissionError:pass
    else:raise AssertionError('filesystem not restricted')
    attempts=[]
    def hook(event,args):
        if event in ('open','os.listdir','os.scandir','socket.__new__','subprocess.Popen'):
            attempts.append(event);raise PermissionError(event)
    sys.addaudithook(hook)
    for name in ('labels','alarm','before','certificate'):
        try:open(name,'rb')
        except PermissionError:pass
        else:raise AssertionError('forbidden')
    assert attempts==['open']*4
    return abi,attempts

def decode(b):
    with np.load(io.BytesIO(b),allow_pickle=False) as f:
        assert len(f.files)==7 and set(f.files)=={'s60','dual','slots','ref4','ref12','refconv','neg'}
        return dict(f)

def encode(x):return json.dumps(x,default=lambda v:v.tolist(),sort_keys=True,allow_nan=False,separators=(',',':')).encode()
if __name__=='__main__':
    # Warm standard modules and NumPy internal lazy imports before restriction.
    b=io.BytesIO();np.savez(b,**{k:np.arange(3) for k in ['s60','dual','slots','ref4','ref12','refconv','neg']});decode(b.getvalue());np.median(np.arange(4));np.random.default_rng(8).choice([1,2]);encode({})
    abi,traps=restrict();stream=sys.stdin.buffer
    while True:
        head=stream.read(16)
        if not head:break
        ordinal,n=struct.unpack('>QQ',head);assert 0<=ordinal<350 and n<2**30
        raw=stream.read(n);assert len(raw)==n
        begin=time.monotonic();cpu=time.process_time();data=decode(raw);result=selector.select(data,ordinal)
        assert len(traps)==4
        result['stats']=dict(abi=abi,denied=len(traps),wall=time.monotonic()-begin,cpu=time.process_time()-cpu,rss=resource.getrusage(0).ru_maxrss,bytes=n)
        sys.stdout.buffer.write(encode(result)+b'\n');sys.stdout.buffer.flush()
