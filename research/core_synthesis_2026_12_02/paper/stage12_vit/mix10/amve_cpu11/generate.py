"""Synthetic views and sealed feature extraction. Training-free, CPU only."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from vision import (candidate,ten,prev,digest,pack,atomic,OUT,ROOT,np,COUNT,POS,B,CUT)
from predict import world
from shift_trial import disturb
import concurrent.futures
import gzip
import io
import os
import time

# stage, root start, count, nuisance. Paired panels use the same base images.
SETS=dict(cal=(210,32768,4096,0),dev=(211,38016,128,0),devgain=(211,38016,128,1),
          prior=(103,5120,512,0),fresh=(212,38912,512,0),gain=(212,38912,128,1),
          wide=(212,38912,128,2),echo=(212,38912,128,3),reverse=(212,38912,128,4),
          twins=(213,40960,128,0),twinsgain=(213,40960,128,1))


def pair_layout(root,block):
    rng=np.random.default_rng([110011,root,block])
    n=(3000,12000)[(root//8+block//4)%2]
    gap=(4,15,60,240)[(block+root//8)%4]
    w=int(rng.integers(85,n//4))
    v=int(rng.integers(65,n//4))
    p=int(rng.integers(250,n-w-v-gap))
    a,b=(p,p+w),(p+w+gap,p+w+gap+v)
    h=int(rng.integers(75,175))
    return n,a,b,(h,h+(1,4,12,30)[(root+block)%4])


def twins(stage,r,b):
    n,a,d,small=pair_layout(r,b)
    # Reuse an independent CPU09 normal image of the requested size.
    k=next(i for i in range(3) if world.layout(r,i)[0]==n)
    x=next(world.views(stage+20+b,r,k,True))
    rng=np.random.default_rng([110012,r,b])
    order=rng.permutation([0,1])
    sizes=rng.choice([3.5,4.7,6.3,8.1],2)
    for j in range(4):
        z=x.copy()
        if j:
            for idx,(l,h) in enumerate((a,d)):
                amp=sizes[idx]
                z[4:,l:h]+=amp
                z[:4,l:h]+=.22*amp
                if order[idx]==0 or j==3:
                    z[:4,(l+h)//2]+=8
            if j in (2,3):
                z[:4,small[0]:small[1]]+=6.
        yield z


def images(panel,r,b):
    stage,begin,count,t=SETS[panel]
    if panel=="cal":
        t=int(r>=begin+count//2)
    raw=twins(stage,r,b) if panel.startswith("twins") else world.views(stage,r,b,panel=="cal")
    for i,x in enumerate(raw):
        if t<3:
            yield disturb(x,r,b,t)
        else:
            z=disturb(x,r,b,1)
            n=x.shape[1]
            rng=np.random.default_rng([10190102,r,b])
            p=int(rng.integers(68,n-180))
            amp=rng.uniform(4.,7.)
            z[:4,p:p+150]+=.22*amp
            if t==4 and i>=2:
                # Stress only. Remove the implicit long-to-short cue, keep injected short strokes.
                ref=base[i%2]
                z[:4]=ref[:4]
                z[:4,p:p+150]+=.22*amp
            if i==0:
                base=[]
            if i<2:
                base.append(x)
            yield z


def lock():
    return digest(pack([ten.validate(),{f:digest((ROOT/f).read_bytes()) for f in
                    ("PLAN.md","vision.py","generate.py")},
                    {f:digest((ten.HERE/f).read_bytes()) for f in
                    ("results/thresholds.json","results/cal.json","shift_trial.py")}]))


def piece(panel,start):
    stride=256 if panel=="cal" else 16
    return [(r,(r//8+3*r)%16 if panel=="cal" else b)
            for r in range(start,start+stride) for b in range(1 if panel=="cal" else 16)]


def shard(path,panel,start,token):
    t=time.process_time()
    keys,arrays=[],[]
    for r,b in piece(panel,start):
        for j,x in enumerate(images(panel,r,b)):
            header,data=candidate(x,not keys)
            keys.append([r,4*b+j,*header])
            arrays.append(data)
    fp=io.BytesIO()
    fp.write(pack([token,panel,start])+b"\n")
    for arr in (np.array(keys,dtype="<i4"),np.array(arrays,dtype="<f8")):
        np.save(fp,arr,allow_pickle=False)
    payload=gzip.compress(fp.getvalue(),compresslevel=2,mtime=0)
    atomic(path,digest(payload).encode()+b"\n"+payload)
    return path.name,round(time.process_time()-t,2)


def paths(work,panel):
    _,start,n,_=SETS[panel]
    return {i:work/panel/f"{i}.gz" for i in range(start,start+n,256 if panel=="cal" else 16)}


def read(path,panel,start,token,expected):
    raw=path.read_bytes()
    sha=digest(raw)
    assert expected is None or sha==expected
    assert raw[:65]==digest(raw[65:]).encode()+b"\n"
    buf=io.BytesIO(gzip.decompress(raw[65:]))
    assert prev.load(buf.readline())==[token,panel,start]
    h,z=[np.load(buf,allow_pickle=False) for _ in range(2)]
    assert not buf.read() and np.isfinite(z).all()
    assert h[:,0:2].tolist()==[[r,b*4+i] for r,b in piece(panel,start) for i in range(1 if panel=="cal" else 4)]
    assert z.shape==(len(h),COUNT,11) and h.shape==(len(h),8)
    assert (z[:,0,POS]>=0).all() and (z[:,-1,POS]>=0).all()
    assert np.array_equal(z[:,:,POS]==-1,z[:,:,B]==-1)
    return sha,h,z


def panel_data(work,panel,create=False):
    token=lock()
    out=OUT/(panel+".json")
    seal=prev.load(out.read_bytes()) if out.exists() else {}
    if not create:
        assert seal["token"]==token
    files=paths(work,panel)
    assert set((work/panel).glob("*.gz"))==set(files.values())
    pins,headers,table={},[],[]
    for start,path in files.items():
        sha,h,z=read(path,panel,start,token,seal.get("pins",{}).get(path.name))
        pins[path.name]=sha
        headers.append(h)
        table.append(z)
    payload=pack(dict(pins=pins,token=token))+b"\n"
    if create:
        atomic(out,payload)
    else:
        assert payload==out.read_bytes()
    return np.concatenate(headers),np.concatenate(table)


def run(work,panels):
    token=lock()
    cp,u=Path("/sys/fs/cgroup/cpu.max").read_text().split()
    jobs=min(4,len(os.sched_getaffinity(0)),4 if cp=="max" else max(1,int(cp)//int(u)))
    with concurrent.futures.ProcessPoolExecutor(jobs) as pool:
        for panel in panels:
            start=time.monotonic()
            (work/panel).mkdir(exist_ok=True,parents=True)
            tasks=[pool.submit(shard,p,panel,i,token) for i,p in paths(work,panel).items() if not p.exists()]
            for f in concurrent.futures.as_completed(tasks):
                print(panel,*f.result(),flush=True)
            h,z=panel_data(work,panel,True)
            print("sealed",panel,len(h),len(tasks),round(time.monotonic()-start,2),flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2:])
