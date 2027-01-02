"""Run from a fresh private tree, containing the pinned plans and this directory."""
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

if not __debug__:
    raise RuntimeError("requires assertions")
os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                  CUDA_CACHE_DISABLE="1", HF_HUB_OFFLINE="1", CUDA_VISIBLE_DEVICES="0")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PLAN = ROOT/"night16_plan"
sys.path.insert(0, str(PLAN))
import numpy as np
from scipy.stats import rankdata
import gpu16 as g
from gpu14 import PINS

SEEDS = dict(smoke=[16000], dev=range(16001,16009), holdout=range(16101,16121))
ARMS = ("G16","zero","phase_mean","wrong_offset","L8","L12","redraw")
REFS = ("zero","wrong_offset","redraw")

def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()

def save(path, data):
    with path.open("x", encoding="ascii") as f:
        json.dump(data, f, sort_keys=True, allow_nan=False)
    return g.digest(path)

def code():
    return {p.name:g.digest(p) for p in [HERE/"run_gpu.py", HERE/"protocol.md",
            PLAN/"gpu16.py", PLAN/"base16.py", PLAN/"parents.sha256", PLAN/"GPU.md", PLAN/"RETURN.md"]}

def idle():
    def query(arg):
        return subprocess.check_output(["nvidia-smi","--query-"+arg,"--format=csv,noheader,nounits"],text=True).strip()
    for app in query("compute-apps=process_name").splitlines():
        assert Path(app).name in {"dwm.exe","explorer.exe","LogonUI.exe","TextInputHost.exe","ShellExperienceHost.exe"}
    name, util, mem = query("gpu=name,utilization.gpu,memory.used").split(",")
    assert "3070" in name and int(util)<5 and int(mem)<800

def geometry(eng, torch):
    # Analytic distance to the two adjacent segments at all pixels, including caps.
    y, x = np.mgrid[:240,:240]+.5
    spans = []
    for height in (0.,1.):
        a = np.full((61,60),.5,np.float32)
        np.fill_diagonal(a,height)
        z = torch.tensor(a,device="cuda")
        im = eng.raster(z).cpu().numpy()
        raw = eng.raster(z,box=False).cpu().numpy()
        assert raw.dtype==np.float32 and np.allclose(raw[-1,119:121],.25)
        assert np.all(raw[-1,[118,121]]==1)
        for i in range(60):
            c = min(14,int(240*i/59)//16)
            assert g.cf.column(i,60)==c
            mask = np.any(abs(im[i]-im[-1])>1e-4,axis=0)
            assert mask[16*c:16*c+16].any()
            spans.append(len(set(np.flatnonzero(mask)//16)))
            d = np.full(x.shape,1000.)
            for j in (i-1,i+1):
                if 0<=j<60:
                    dx,dy = (j-i)*240/59,(height-.5)*240
                    u,v = x-i*240/59,y-(1-height)*240
                    t = np.clip((u*dx+v*dy)/(dx*dx+dy*dy),0,1)
                    d = np.minimum(d,np.hypot(u-t*dx,v-t*dy))
            side = y<118 if height else y>122
            assert np.max(abs(raw[i][side]-(1-np.clip(1.25-d[side],0,1))))<5e-5
    return dict(renders=244,cross=sum(n>1 for n in spans),max_columns=max(spans))

def redraw(x, eng, encode, torch):
    starts = np.arange(0,2880,60)
    banks = []
    for a in range(0,48,8):
        crop = x[starts[a:a+8,None]+np.arange(60)]
        layers = encode(eng.raster(torch.as_tensor(crop,dtype=torch.float32,device="cuda")))
        banks.append(torch.stack([v.mean(1) for v in layers]))
    raw = torch.cat(banks,dim=1)
    row = torch.arange(48,device="cuda")
    ref = torch.einsum("ij,ljcd->licd",((row[:,None]-row[None,:]).abs()>=2).float(),raw)
    dist = (1-torch.nn.functional.cosine_similarity(raw,ref,dim=-1)).cpu().numpy()
    return np.asarray([g.project(starts,v,len(x))[3:2880] for v in dist])

def pick(v, offset):
    s,p = g.shared.select(v,np.arange(len(v)-60),1)[0]
    order = s+np.argsort(-v[s:s+61],kind="stable")
    assert p==order[0]
    equal = v==v[p]
    width = 1+sum(int(np.cumprod(side).sum()) for side in (equal[:p][::-1],equal[p+1:]))
    return dict(start=s+offset,point=p+offset,strength=float(v[p]),width=width,
                **{f"extra{k}":int(order[abs(order-p)>=k][0])+offset for k in (1,3)})

def read(stack, repeat, trim):
    cut = slice(trim,-trim or None)
    r = rankdata(stack[:,:,cut],axis=-1)/(stack.shape[-1]-2*trim)
    v = r[:,0]
    scores = dict(zero=v[0],phase_mean=v.mean(0),G16=np.median(v,0),
                  wrong_offset=np.median([np.roll(a,i) for i,a in enumerate(v)],0),
                  L8=np.median(r[:,1],0),L12=np.median(r[:,2],0),
                  redraw=np.median(rankdata(repeat[:,0,cut],axis=-1)/v.shape[-1],0))
    out = {k:pick(a,3+trim) for k,a in scores.items()}
    assert out["redraw"]==out["zero"]
    if not trim:
        for k,o in g.readout(stack).items():
            assert o.items()<=out[k].items()
    return out

def panel(name, eng, encode, torch, work):
    folder = work/name
    folder.mkdir()
    jobs = [(str(k),x) for seed in SEEDS[name] for k,x,_,_ in g.fixtures(seed)]
    assert len(jobs)==24*len(SEEDS[name])
    costs = []
    for direction in ("forward","reverse"):
        torch.cuda.reset_peak_memory_stats()
        start, wall, cpu = now(), time.perf_counter(), time.process_time()
        records = {}
        calls = 0
        def counted(images):
            nonlocal calls
            calls += 1
            return encode(images)
        for k,x in jobs if direction=="forward" else reversed(jobs):
            stack = g.infer(x,eng,counted,"cuda")
            repeat = np.array([redraw(x,eng,counted,torch) for _ in range(4)])
            assert np.all(repeat==stack[0])
            raw = np.stack([stack,repeat])
            h = hashlib.sha256(raw.tobytes()).hexdigest()
            if direction=="forward":
                np.save(folder/(hashlib.sha256(k.encode()).hexdigest()+".npy"),raw)
            records[k] = dict(raw=h,full=read(stack,repeat,0),trim=read(stack,repeat,3))
        assert calls==48*len(jobs)
        pin = save(folder/(direction+".json"),records)
        costs.append(dict(start=start,end=now(),wall=time.perf_counter()-wall,cpu=time.process_time()-cpu,
                          calls=calls,peak=torch.cuda.max_memory_allocated(),direction=direction,pin=pin))
        print(name,direction,pin,now(),flush=True)
    assert costs[0]["pin"]==costs[1]["pin"]
    assert set(records)=={str(k) for s in SEEDS[name] for k,*_ in g.fixtures(s)}
    clean = [records[str(k)]["full"] for s in SEEDS[name] for k,*_ in g.fixtures(s) if k[-1]=="clean"]
    thresholds = {a:float(np.quantile([r[a]["strength"] for r in clean],.95,method="higher")) for a in ARMS}
    single = [(records[str(k)]["full"],p) for s in SEEDS[name] for k,_,p,_ in g.fixtures(s) if k[-1]=="single"]
    hits = {a:sum(r[a]["point"]==p for r,p in single) for a in ARMS}
    return dict(costs=costs,hits=hits,thresholds=thresholds if name=="dev" else {})

def main(stage,engine,weights,work,pin=None):
    import torch, scipy, platform
    from importlib.metadata import version
    state = dict(code=code(),pins=PINS,python=platform.python_version(),numpy=np.__version__,
                 scipy=scipy.__version__,torch=torch.__version__,clip=version("open_clip_torch"),
                 cuda=torch.version.cuda,seeds={k:list(v) for k,v in SEEDS.items()})
    if stage=="dev":
        work.mkdir()
    else:
        assert stage=="holdout" and g.digest(work/"lock.json")==pin
        lock = json.loads((work/"lock.json").read_text())
        assert lock["state"]==state
        for n in ("smoke","dev"):
            for item in lock[n]["costs"]:
                assert g.digest(work/n/(item["direction"]+".json"))==item["pin"]
    idle()
    start,wall,cpu = now(),time.perf_counter(),time.process_time()
    eng,encode = g.setup(engine.resolve(),weights.resolve(),"cuda")
    assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
    with torch.inference_mode():
        geo = geometry(eng,torch)
        startup = dict(start=start,end=now(),wall=time.perf_counter()-wall,cpu=time.process_time()-cpu,
                       peak=torch.cuda.max_memory_allocated(),**geo)
        print("geometry",startup,flush=True)
        result = dict(state=state,startup=startup,lock=pin)
        for name in (("smoke","dev") if stage=="dev" else ("holdout",)):
            result[name] = panel(name,eng,encode,torch,work)
            print(name,result[name]["hits"],result[name]["thresholds"],flush=True)
        assert code()==state["code"]
        result["utc"]=now()
        print(result["utc"],save(work/(stage+".json"),result))

if __name__=="__main__":
    main(sys.argv[1],*map(Path,sys.argv[2:5]),*sys.argv[5:])
