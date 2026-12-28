"""F21 scoring on isolated fixtures. Pair each anonymous row to its own receipt."""
import sys,time,resource
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common21 import H,s,np,env,load,sha,arrays,digest,write
from native21 import Batch,m
from freeze21 import SYN

CROPS=(540,600,660)

def pick(x,abstain,gap,axis=None):
    pos=np.arange(len(x)) if axis is None else axis
    if abstain:
        peaks=(x>np.r_[-np.inf,x[:-1]])&(x>=np.r_[x[1:],-np.inf])
        ix=np.flatnonzero(peaks&(x>np.partition(x,math95(len(x)))[math95(len(x))]))
    else:
        ix=np.arange(len(x))
    paid=[]
    for i in ix[np.argsort(-x[ix],kind="stable")]:
        if all(abs(pos[i]-pos[j])>=gap for j in paid):
            paid.append(int(i))
            if len(paid)==2:
                break
    return paid

def math95(n):
    return (95*(n-1)+99)//100

def stitch(crops):
    # Half-open 120-point crop midpoint a+60, central payment window [a+30,a+91).
    pts={}
    for a,x in crops:
        for j in range(30,91):
            t=a+j
            pts[t]=min(pts.get(t,(np.inf,)),(abs(j-60),a,x[j]))
    return np.array(sorted(pts)),np.array([pts[i][2] for i in sorted(pts)])

def summary(v,axis,spans,abstain,gap):
    idx=pick(v,abstain,gap,axis)
    pts=axis[idx]
    assert len(pts)<=2 and (abstain or len(pts)==2)
    present=[(l,h) for l,h in spans if axis.searchsorted(h)>axis.searchsorted(l)]
    singles=[l for l,h in present if h==l+1]
    def hit(l,h):
        return bool(((l<=pts)&(pts<h)).any())
    found=sum(hit(l,h) for l,h in present)
    pair=len(singles)==2
    exact=sum(t in pts for t in singles)
    return dict(cases=1,points=len(axis),positive=len(present),hits=found,
        submitted=int(bool(idx)),paid=len(idx),peak=float(v.max()),
        normal=sum(not any(l<=p<h for l,h in present) for p in pts),
        singles=len(singles),exact=exact,within1=sum(hit(t-1,t+2) for t in singles),
        within2=sum(hit(t-2,t+3) for t in singles),long_inner=sum(hit(l+30,h-30) for l,h in present if h-l>60),
        pairs=int(pair),impossible=int(pair and abs(singles[0]-singles[1])<gap),double=int(pair and exact==2),
        cross=int(len(spans)==2 and all(h==l+1 for l,h in spans) and len(singles)==1))

def evaluate(x,spans):
    out={}
    def add(group,a,t,v):
        assert np.all(np.diff(t)>0) and len(v)==len(t)
        for policy,abstain,gap in (("pay",False,3),("offer",True,3),("recognition",False,1)):
            out[f"{group}/{a}/{policy}"]=summary(v,t,spans,abstain,gap)
    for a in s.ARMS:
        add("global",a,np.arange(1440),x[a])
    for a in (*s.MICRO,"Z60_REPEAT"):
        crops=[(i,x[f"z{i}{a}"]) for i in CROPS]
        for i,v in crops:
            add("crop"+str(i),a,np.arange(i+30,i+91),v[30:91])
        add("overlap",a,*stitch(crops))
    pts=(s.starts(1440,60)[:,None]+np.arange(22,37)).ravel()
    for l in s.LAYERS:
        for tag in ("pixel","direct"):
            add("magnify",f"{tag}{l}",pts,x[f"{tag}_{l}"].ravel())
    assert len(out)==180
    return out

def score(job):
    lane,key=job
    path=H/"synthetic"/(lane+key+".json")
    if path.exists():
        h=sha(path)
        r=load(path,h)
        assert r["pin"]==pin and r["code"]==sha(__file__) and r["unit"]==[lane,key]
        return lane+key,h
    t=time.process_time()
    d=read[lane][key]
    raw=arrays(H/("synth_"+lane)/(key+".npz"),index[lane][key]["h"])["x"]
    x=arrays(H/(lane+"21_read")/(key+".npz"),d["output"])
    rows=[]
    for i,record in enumerate(truth[lane][key]):
        assert record["row"]==i and record["x"]==digest(raw[i])
        rows.append(dict(key=record["key"],cells=evaluate({k:v[i] for k,v in x.items()},record["spans"])))
    assert len(rows)==len(raw)
    m.prior.write(path,dict(pin=pin,unit=job,code=sha(__file__),pred=d["output"],data=rows,
        cpu=time.process_time()-t,rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    return lane+key,sha(path)

def run(opened,workers):
    global pin,truth,read,index
    env()
    start=time.time()
    pin=opened
    b=Batch(pin)
    cfg=load(H/"fixtures.json",SYN)
    read,truth,index={},{},{}
    ids=[]
    jobs=[]
    for lane in ("peer","local"):
        name=lane+"21_read"
        read[lane]=load(H/name/"done.json",b.op21["books"][name])["files"]
        index[lane]=load(H/("synth_"+lane)/"index.json",cfg[lane]["index"])
        assert index[lane].keys()==read[lane].keys()
        truth[lane]={k:[] for k in read[lane]}
        for r in load(H/("synth_"+lane+"_truth.json"),cfg[lane]["truth"]):
            ids.append(tuple(r["key"]))
            truth[lane][r["shard"]].append(r)
        jobs.extend((lane,k) for k in read[lane])
    assert len(jobs)==395 and len(ids)==len(set(ids))==12600
    assert set(ids)=={(i,z,a) for i in range(21000,21600) for z in ("wave","step","drift")
                     for a in ("clean","periodic","single","pair","short","long","mixed")}
    root=H/"synthetic"
    root.mkdir(exist_ok=True)
    assert not (root/"done.json").exists()
    with ProcessPoolExecutor(int(workers)) as pool:
        files=dict(pool.map(score,jobs))
    assert set(files)=={f.stem for f in root.glob("*.json")}
    print("synthetic",write(root/"done.json",dict(pin=pin,code=sha(__file__),files=files,
                                                 start=start,utc=time.time())))

if __name__=="__main__":
    run(*sys.argv[1:])
