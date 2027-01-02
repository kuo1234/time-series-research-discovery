"""On-site only. Replay NIGHT16 ALL870 inputs and seal NIGHT17, no scoring access."""
from pathlib import Path
import hashlib
import json
import os
import sys
import time
import numpy as np
import rank17
import locate17
from rank17 import need

HERE=Path(__file__).resolve().parent
PINS=dict(visual="c03f96392b7a4b9e16e20241fa8d1063d1aef511c1d3131ce975a59b77f01e84",
          deep="d61546c6c8291cc214e07fa8090bfe8666d3b20c62c0d132ce275fb5e909c803",
          overlap="03088c57067794ea871ebbd51cefca81946ebdb7c75ce60da5ae7d8d262ea75b",
          new="f8a9d1bf6c0356e7eedd00316cabff4d21d690ec6d217b27dfe19c0979c336ac")


def digest(p):
    with p.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def check(p,pin):
    need(digest(p)==pin,"seal mismatch "+p.name)
    return p


def read(path,pin):
    return json.loads(check(path,pin).read_bytes())


def encode(x):
    return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


def save(path,x):
    with path.open("xb") as f:
        f.write(encode(x))
    return digest(path)


def code():
    return {p.name:digest(p) for p in HERE.iterdir() if p.suffix in (".py",".md",".csv",".json")}


def project(n,w,grid):
    # Same placement and accumulation order as night08/routes.py backproject.
    starts=np.arange(0,n-w+1,w//4)
    need(len(starts)>0,"short visual series")
    if starts[-1]!=n-w:
        starts=np.r_[starts,n-w]
    need(grid.shape==(len(starts),15) and np.isfinite(grid).all(),"deep grid")
    col=np.minimum(14,np.arange(w)*15//(w-1))
    y=np.zeros(n)
    count=np.zeros(n)
    for l,line in zip(starts,grid):
        y[l:l+w]+=line[col]
        count[l:l+w]+=1
    need(count.min()>0,"hole")
    return y/count


def roster(base):
    visual=read(base/"visual.json",PINS["visual"])["files"]
    deep=read(base/"deep_seal.json",PINS["deep"])["files"]
    items={}
    for lane,n in (("overlap",350),("new",520)):
        rows=read(base/lane/"sealed.json",PINS[lane])["files"]
        need(len(rows)==n and not rows.keys()&items.keys(),"cohort")
        if lane=="new":
            need(deep.keys()==rows.keys(),"maps")
        for k,r in rows.items():
            items[k]=dict(lane=lane,pred=r["pred"],meta=r["meta"],visual=visual[k],
                          maps=deep.get(k))
    need(visual.keys()==items.keys() and len(items)==870,"roster")
    return items


def one(base,k,item,task):
    root=base/item["lane"]
    with np.load(check(base/"visual"/(k+".npz"),item["visual"]),allow_pickle=False) as f:
        x=dict(f)
    curves,details={},{}
    if task in ("rank","both"):
        if item["maps"]:
            with np.load(check(base/"maps"/(k+".npz"),item["maps"]),allow_pickle=False) as f:
                n=len(x["d"])
                need(set(f.files)==({"w240","w480"} if n>=2640 else {"w240"}),"scales")
                x["deep"]=np.minimum.reduce([project(n,int(t[1:]),f[t]) for t in f.files])
        with np.load(check(root/(k+".npz"),item["pred"]),allow_pickle=False) as f:
            old={a:f[a] for a in ("M2","J14","R_TAPER")}
        curves,details["rank"]=rank17.predict(x,old)
    if task in ("loc","both"):
        meta=read(root/(k+".json"),item["meta"])
        details["outside"]=locate17.review(x,meta)
    return curves,details


def run(base,out,task,smoke):
    need(task in ("rank","loc","both"),"task")
    items=roster(base)
    keys=sorted(items)
    if smoke:
        keys=[]
        for lane in ("overlap","new"):
            keys+=sorted(k for k in items if items[k]["lane"]==lane)[:2]
    out.mkdir(mode=0o700,parents=True,exist_ok=False)
    spec=dict(task=task,smoke=smoke,inputs=PINS,code=code(),utc=time.time())
    cfg=save(out/"freeze.json",spec)
    records={}
    for reverse in (False,True):
        for k in reversed(keys) if reverse else keys:
            curves,meta=one(base,k,items[k],task)
            npz=out/(k+".npz")
            js=out/(k+".json")
            if reverse:
                need(check(js,records[k]["meta"]).read_bytes()==encode(meta),"metadata drift")
                if curves:
                    with np.load(check(npz,records[k]["pred"]),allow_pickle=False) as f:
                        need(tuple(f.files)==tuple(curves) and all(f[a].shape==v.shape and
                             f[a].dtype==v.dtype and f[a].tobytes()==v.tobytes()
                             for a,v in curves.items()),"prediction drift")
            else:
                records[k]=dict(meta=save(js,meta))
                if curves:
                    with npz.open("xb") as file:
                        np.savez(file,**curves)
                    records[k]["pred"]=digest(npz)
    need(code()==spec["code"] and digest(out/"freeze.json")==cfg,"changed during run")
    print("SMOKE" if smoke else "SEALED",task,len(records),
          save(out/"sealed.json",dict(freeze=cfg,files=records,replayed=len(keys),utc=time.time())))


if __name__=="__main__":
    os.umask(0o077)
    base,out,task,mode=sys.argv[1:]
    need(mode in ("smoke","full"),"mode")
    run(Path(base),Path(out),task,mode=="smoke")
