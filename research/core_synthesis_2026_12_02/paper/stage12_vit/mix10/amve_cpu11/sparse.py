"""Falsification on independent low-rate synthetic workloads."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import additional as ad
from vision import np,prev,digest,pack,atomic,OUT,ROOT,candidate
from generate import os,time,concurrent,gzip,io
import policy as pol

CASES={"plain":0,"gain":1,"echo":3,"random":5}
RATES=(0,1,4,8,16,64)


def worker(path,token,kind,first):
    records,values=[],[]
    for r in range(first,first+16):
        for b in range(16):
            for i,x in enumerate(ad.make(217,r,b,CASES[kind],False,False)):
                if i not in (0,2+(r//8+b)%2):
                    continue
                h,z=candidate(x,not records)
                records.append([r,4*b+i,*h])
                values.append(z)
    f=io.BytesIO()
    f.write(pack([token,kind,first])+b"\n")
    for a in (np.array(records,dtype="<i4"),np.array(values,dtype="<f8")):
        np.save(f,a,allow_pickle=False)
    data=gzip.compress(f.getvalue(),compresslevel=2,mtime=0)
    atomic(path,digest(data).encode()+b"\n"+data)
    return first


def compose(work,kind,pool=None):
    token=digest(pack([ad.gen.lock(),*[digest((ROOT/t).read_bytes()) for t in
                ("sparse.py","additional.py","policy.py","SPARSE.md","results/cuts.json","results/extra_cuts.json")]]))
    folder=work/"sparse"/kind
    paths={i:folder/f"{i}.gz" for i in range(53248,53504,16)}
    if pool:
        folder.mkdir(exist_ok=True,parents=True)
        jobs=[pool.submit(worker,path,token,kind,i) for i,path in paths.items() if not path.exists()]
        for job in concurrent.futures.as_completed(jobs):
            print(kind,job.result(),flush=True)
    hh,zz,pins=[],[],{}
    assert set(folder.glob("*.gz"))==set(paths.values())
    for i,path in paths.items():
        raw=path.read_bytes()
        assert raw[:65]==digest(raw[65:]).encode()+b"\n"
        pins[path.name]=digest(raw)
        f=io.BytesIO(gzip.decompress(raw[65:]))
        assert prev.load(f.readline())==[token,kind,i]
        h,z=[np.load(f,allow_pickle=False) for k in range(2)]
        assert not f.read() and z.shape==(512,6,11)
        assert h[:,:2].tolist()==[[r,4*b+j] for r in range(i,i+16) for b in range(16)
                                  for j in (0,2+(r//8+b)%2)]
        hh.append(h)
        zz.append(z)
    h,z=np.concatenate(hh),np.concatenate(zz)
    allrows={}
    rng=np.random.default_rng(110024)
    roots=rng.permutation(256)
    ix=(16*roots[:,None]+rng.permuted(np.tile(np.arange(16),(256,1)),axis=1))
    order=ix.reshape(2,128,16).transpose(0,2,1).reshape(-1,128)
    order=rng.permuted(order,axis=1)
    switches=rng.permuted(np.tile(np.arange(128),(32,1)),axis=1)
    ids=np.arange(4096).reshape(32,128)
    signatures={}
    _,null=ad.load(work,"null")
    peak=pol.scores(null,"region","area",0)[:,:5].max()
    for n in RATES:
        selected=(order*2+(switches<n)).ravel()
        x,y=h[selected],z[selected]
        assert all(len(set(q))==128 for q in x[:,0].reshape(-1,128))
        cap=pol.quota(x[:,5],ids)*5//100
        actions=decisions(x[:,3],y,ids,cap,peak)
        allrows[n]=(x,y,actions,cap)
        signatures[str(n)]=digest(pack([selected.tolist(),cap.tolist(),{k:v.tolist() for k,v in actions.items()}]))
    out=OUT/("sparse_"+kind+".json")
    record=pack(dict(code=token,pins=pins,actions=signatures))+b"\n"
    if pool:
        atomic(out,record)
    assert out.read_bytes()==record
    return allrows


def decisions(noise,z,ids,cap,peak):
    normal=prev.load((OUT/"extra_cuts.json").read_bytes())
    fixed=prev.load((OUT/"cuts.json").read_bytes())
    _,m=pol.probe(noise,z)
    both=pol.table(z,"region.both.0.20",fixed)[:,:5]
    val=np.round(pol.scores(z,"region","area",0)[:,:5],8)
    return {"BANK_paid":pol.allocate(m[:,None],ids,cap,True),
            "BANK":pol.allocate(m[:,None],ids,cap),
            "primary":pol.allocate(both,ids,cap),
            "area_paid":pol.allocate(val,ids,cap,True),
            "area20":pol.allocate(val-normal["region.area.20"][0],ids,cap),
            "area5":pol.allocate(val-normal["region.area.5"][0],ids,cap),
            "area_max":pol.allocate(val-round(float(peak),8),ids,cap)}


if __name__=="__main__":
    start=time.monotonic()
    cp,u=Path("/sys/fs/cgroup/cpu.max").read_text().split()
    jobs=min(4,len(os.sched_getaffinity(0)),4 if cp=="max" else max(1,int(cp)//int(u)))
    with concurrent.futures.ProcessPoolExecutor(jobs) as pool:
        for kind in CASES:
            compose(Path(sys.argv[1]),kind,pool)
            print("sealed",kind,round(time.monotonic()-start,3),flush=True)
