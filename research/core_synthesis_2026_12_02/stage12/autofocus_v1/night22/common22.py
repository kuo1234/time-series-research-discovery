"""NIGHT22: sealed inputs and write-once outputs. No evaluator imports."""
import sys,time,os,resource
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

H=Path(__file__).resolve().parent
P=H.parent
OLD=P/"night21"
PLAN=P/"night22_plan"
R=H/"run_record_v1"
sys.path[:0]=[str(PLAN),str(OLD)]
from common21 import sha,load,digest,encode,env,write,arrays,save,np,loc,s,restrict
import background22 as bg

REV="c3959bd8d3b3471dd8795da650c5c1d9c4cc7d69"
PARENT="cc18a6a9a0b956ba30fc3a2661c3d462977dcae3"
AUDIT="a9f1209670e3fafbba7664ea1ed1b6fc7f114ea9220546729358d54622487822"
ARCHIVE="ecfc13c7f56d2aa4fc1adc314db075016ed074e3c364e5d75ff42d8d0fb9103e"
ZIP="0d016badb2b156ae68c28c52d4d163f7b33eb3aba7bada4b4186bb778dfef2e9"

def frozen(pin):
    obj=load(H/"freeze.json",pin)
    assert obj["plan"]==REV and all(sha(H/f)==v for f,v in obj["code"].items())
    assert all(sha(PLAN/f)==v for f,v in obj["prototype"].items())
    return obj

def roster(cfg):
    return load(H/"blind/index.json",cfg["index"])

def check(path,obj):
    if not path.exists():
        return write(path,obj)
    assert path.read_bytes()==encode(obj),path.parent.name
    return sha(path)

def stash(path,data):
    if not path.exists():
        return save(path,data)
    h=sha(path)
    old=arrays(path,h)
    assert data.keys()==old.keys() and all(
        x.dtype==old[k].dtype and x.shape==old[k].shape and x.tobytes()==old[k].tobytes()
        for k,x in data.items())
    return h

def batch(folder,pin,ids,workers,fn,reverse=True):
    dest=H/folder
    dest.mkdir(exist_ok=True)
    assert not (dest/"done.json").exists()
    start=time.time()
    ids=list(ids)
    assert ids and len(ids)==len(set(ids))
    with ProcessPoolExecutor(int(workers)) as pool:
        rows={}
        for k,item in zip(ids,pool.map(fn,ids)):
            rows[k]=item
            if len(rows)%100==0:
                print(folder,len(rows),round(time.time()-start,2),flush=True)
        if reverse:
            for k,item in zip(reversed(ids),pool.map(fn,reversed(ids))):
                assert item==rows[k]
    usage=resource.getrusage(resource.RUSAGE_CHILDREN)
    book=dict(pin=pin,files=rows,reverse=reverse,start=start,utc=time.time(),
              cpu=usage.ru_utime+usage.ru_stime,rss=usage.ru_maxrss,
              code=sha(fn.__code__.co_filename))
    result=write(dest/"done.json",book)
    print(folder,len(ids),result,flush=True)
    return result
