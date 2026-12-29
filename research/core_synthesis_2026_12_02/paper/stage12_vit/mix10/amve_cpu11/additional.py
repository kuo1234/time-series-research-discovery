"""Post-primary independent falsification. Prior thresholds and feature extraction stay locked."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import generate as gen
from vision import np,POS,VALLEY,NEAR,REGION,B,STEP,WIDTH,CUT,OUT,ROOT,prev,digest,pack,atomic,candidate
from generate import world,disturb,concurrent,gzip,io,os,time
from scipy.ndimage import uniform_filter1d

PANELS=dict(null=(216,47104,4096,0),nominal=(214,45056,256,0),scale=(214,45056,128,1),
            broad=(214,45056,128,2),decoy=(214,45056,128,3),inverted=(214,45056,128,4),
            unknown=(214,45056,128,5),twins2=(215,46080,128,0),twins2gain=(215,46080,128,1))


def make(stage,r,b,t,pair,clean):
    stream=gen.twins(stage,r,b) if pair else world.views(stage,r,b,clean)
    ref=[]
    for i,x in enumerate(stream):
        n=x.shape[1]
        if t<3:
            yield disturb(x,r,b,t)
        elif t<5:
            if i<2:
                ref.append(x)
            y=disturb(x,r,b,1)
            if t==4 and i>=2:
                y[:4]=ref[i%2][:4]
            rng=np.random.default_rng([10190102,r,b])
            p=int(rng.integers(68,n-180))
            y[:4,p:p+150]+=.22*rng.uniform(4.,7.)
            yield y
        else:
            # Independent of target. Intentionally overlapping cues and various lengths.
            rng=np.random.default_rng([110021,stage,r,b])
            w=int(rng.integers(70,min(n//2,900)))
            left=int(rng.integers(65,n-w))
            amp=rng.uniform(3.4,8.)
            x[4:]*=rng.uniform(.95,1.45)
            x[4:]+=np.linspace(*rng.uniform(-1.3,1.6,2),n)
            x[4:,left:left+w]+=amp
            x[:4,left:left+w]+=amp*rng.uniform(0.,.32)
            yield x


def continuity(x,points,c):
    # Short box averages along the same long visual trace. Larger means no return to background.
    if not points:
        return [-10.,-10.]
    y=x[4:].mean(0)
    vals=[]
    for size in (3,7):
        curve=uniform_filter1d(y,size)
        denom=max(2.,float(y[c-18:c+19].mean()))
        low=-10.
        for p in points:
            l,r=sorted((c,p))
            low=max(low,float(curve[l:r+1].min())/denom)
        vals.append(low)
    return vals


def shard(path,name,start,pin):
    stage,first,n,t=PANELS[name]
    clean=name=="null"
    heads,z=[],[]
    for r in range(start,start+(256 if clean else 16)):
        for b in ([(r//8+3*r)%16] if clean else range(16)):
            nuisance=(r//1024)%4 if clean else t
            if clean and nuisance==3:
                nuisance=5
            for j,x in enumerate(make(stage,r,b,nuisance,name.startswith("twins"),clean)):
                h,s=candidate(x,not heads)
                p=int(s[0,POS])
                a=continuity(x,h[4:4+h[3]],p)
                heads.append([r,4*b+j,*h])
                z.append(np.column_stack((s,np.tile(a,(len(s),1)))))
    f=io.BytesIO()
    f.write(pack([pin,name,start])+b"\n")
    for a in (np.asarray(heads,dtype="<i4"),np.asarray(z,dtype="<f8")):
        np.save(f,a,allow_pickle=False)
    payload=gzip.compress(f.getvalue(),compresslevel=2,mtime=0)
    atomic(path,digest(payload).encode()+b"\n"+payload)
    return start


def load(work,name,pool=None):
    pin=digest(pack([gen.lock(),digest(Path(__file__).read_bytes()),digest((ROOT/"SECOND.md").read_bytes())]))
    stage,start,n,t=PANELS[name]
    folder=work/name
    files={i:folder/f"{i}.gz" for i in range(start,start+n,256 if name=="null" else 16)}
    if pool:
        folder.mkdir(parents=True,exist_ok=True)
        tasks=[pool.submit(shard,f,name,i,pin) for i,f in files.items() if not f.exists()]
        for task in concurrent.futures.as_completed(tasks):
            print(name,task.result(),flush=True)
    assert set(files.values())==set(folder.glob("*.gz"))
    a,b,pins=[],[],{}
    for i,f in files.items():
        raw=f.read_bytes()
        assert raw[:65]==digest(raw[65:]).encode()+b"\n"
        pins[f.name]=digest(raw)
        stream=io.BytesIO(gzip.decompress(raw[65:]))
        assert prev.load(stream.readline())==[pin,name,i]
        h,z=[np.load(stream,allow_pickle=False) for k in range(2)]
        assert len(h)==(256 if name=="null" else 1024)
        assert not stream.read() and np.isfinite(z).all()
        assert z.shape==(len(h),6,13)
        a.append(h)
        b.append(z)
    h,z=np.concatenate(a),np.concatenate(b)
    expected=[[r,4*((r//8+3*r)%16) if name=="null" else v] for r in range(start,start+n)
              for v in range(1 if name=="null" else 64)]
    assert h[:,:2].tolist()==expected
    record=pack(dict(code=pin,shards=pins))+b"\n"
    seal=OUT/(name+".json")
    if pool:
        atomic(seal,record)
    assert record==seal.read_bytes()
    return h,z


if __name__=="__main__":
    cp,u=Path("/sys/fs/cgroup/cpu.max").read_text().split()
    jobs=min(4,len(os.sched_getaffinity(0)),4 if cp=="max" else max(1,int(cp)//int(u)))
    with concurrent.futures.ProcessPoolExecutor(jobs) as pool:
        for name in PANELS:
            start=time.monotonic()
            h,z=load(Path(sys.argv[1]),name,pool)
            print("sealed",name,len(h),round(time.monotonic()-start,3),flush=True)
