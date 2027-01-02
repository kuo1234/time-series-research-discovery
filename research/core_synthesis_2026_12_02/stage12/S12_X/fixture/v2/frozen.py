"""Independent fit/calibration/evaluation. Run on kuo via frozen.sh."""
import hashlib
import json
import os
import sys
from pathlib import Path
from time import monotonic
import numpy as np
from design import series, phases, PERIODS, NOISES, generate

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
OUT = ROOT/"fixed"


def dataset(p, noise):
    for role, base in (("R",1000),("C",2000)):
        for i in range(4):
            cfg = dict(period=p, phase=phases(p)[i%2], noise=noise, seed=base+i)
            yield f"{role}{i}", role, "normal", cfg, generate(control=True, **cfg)
    for n,r,k,c,s in series(p,noise):
        if r=="E" and c["seed"] in (6000,6001,7000,7001) and k!="phasejump":
            yield n,r,k,c,s


def fit(rows):
    x = np.stack([s.x for _,r,_,_,s in rows if r=="R"])
    t = np.arange(x.shape[1])
    beta = np.polyfit(t,x.mean(0),1)
    trend = np.polyval(beta,t)
    lo, hi = (x-trend).min(), (x-trend).max()
    return lambda v: (v-trend-lo)/(hi-lo), dict(beta=beta.tolist(),lo=float(lo),hi=float(hi))


def fingerprint():
    return {f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest()
            for f in ("frozen.py","gpu.py","design.py","../fixture.py")}


def run(model,p,noise):
    from gpu import PCW, sha, s4, b0, H, SCR, columns, ordered, b0_grid, render_spans
    import torch
    from scipy.optimize import linear_sum_assignment
    cfg = f"P{p}_n{noise:.2f}"
    path = OUT/(cfg+".json")
    if path.exists():
        old = json.loads(path.read_text())
        assert old["code"]==fingerprint() and old["weights"]==model.weights
        assert old["points"]==hashlib.sha256(path.with_suffix(".npz").read_bytes()).hexdigest()
        return
    started = monotonic()
    rows = list(dataset(p,noise))
    norm, render = fit(rows)
    starts = np.arange(0,14*p-239,60)
    meta = dict(code=fingerprint(),weights=model.weights,commit=model.commit,render=render,
                starts=starts.tolist(),release=(starts+240).tolist(),coverage=[0,14*p],
                series={},W=240,S=60)
    # Cache exact images by content within a configuration. Only unseen images
    # from paired interventions and control series go through the encoder.
    cache = {}
    def encode(images):
        keys = [sha(im) for im in images]
        missing = {k:i for i,k in enumerate(keys) if k not in cache}
        if missing:
            t = model(images[list(missing.values())])
            for i,k in enumerate(missing):
                cache[k] = t[:,i]
        return np.stack([cache[k] for k in keys],1)

    refs, point, checks, seen = [], {}, {}, {}
    for name,role,kind,c,s in rows:
        z,images = s4.render_views(s.x,norm,model.draw,.1,SCR)
        t = encode(images)
        assert model.dtypes==["torch.float32"]*2 and t.dtype==np.float32
        meta["series"][name] = dict(x=sha(s.x),images=sha(images),tokens=sha(t),
            clipped=int(((z<0)|(z>1)).sum()),role=role,kind=kind,config=c)
        if role=="R":
            refs.append(t)
            continue
        if refs:
            bank = {}
            for li,layer in enumerate((6,12)):
                a = np.concatenate([v[li] for v in refs])
                pcw = PCW(a)
                r = pcw(a)
                bank[li] = pcw,r,columns(r)
                if layer==12:
                    official = b0.fit_pcw_official(a,harness_dir=H,scratch_dir=SCR)
                    checks["pcw"] = float(np.abs(r-official).max())
                    assert checks["pcw"]<1e-4
                    del official
            refs.clear()
            meta["n_ref"]=len(r)
        # Paired windows identical to stable evaluation windows reuse their
        # post-match grids. PCW, refs, rendering and coordinates are frozen.
        keys = [sha(im) for im in images]
        need = [i for i,k in enumerate(keys) if k not in seen]
        if need:
            for i in need:
                seen[keys[i]] = {}
            for li,layer in enumerate((6,12)):
                pcw,r,col = bank[li]
                q = pcw(t[li,need])
                grids = {"patch":b0_grid(r,q)}
                grids.update({m:np.tile(v.cpu().numpy(),(1,15))
                              for m,v in ordered(col,columns(q)).items()})
                for m,g in grids.items():
                    for i,v in zip(need,g):
                        seen[keys[i]][f"L{layer}p_{m}"] = v
        for m in seen[keys[0]]:
            g = np.stack([seen[k][m] for k in keys])
            point[name+"|"+m] = b0.patch_grids_to_official_points(g,starts,len(s.x),H,device="cuda")
    print(cfg,"window",len(cache),round(monotonic()-started),flush=True)
    meta["window_images"]=len(cache)
    cache.clear()
    # Matched stage permutation and one-image cycle re-encoding. Use
    # complete cycles e=4,6,8 in all roles, including normal controls.
    desc, ids, token_hashes = [], [], []
    for name,role,kind,c,s in rows:
        if kind!="normal":
            continue
        z = norm(s.x)
        for e in (4,6,8):
            a = e*p-c["phase"]
            spans = [(a+j*p//4,a+(j+1)*p//4) for j in range(4)]
            stage = encode(render_spans(z,spans))
            token_hashes.append(sha(stage))
            for var,order in (("orig",[0,1,2,3]),("swap",[0,2,1,3]),("rot",[1,2,3,0])):
                if role!="E" and var!="orig":
                    continue
                perm = stage[:,order].mean(2,dtype=np.float64)
                whole = z[a:a+p].reshape(4,-1)[order].ravel()
                image = encode(render_spans(whole,[(0,p)]))
                col = image.reshape(2,15,15,-1).mean(1,dtype=np.float64)
                desc.append((perm,col))
                ids.append(dict(name=name,e=e,var=var,role=role))
    segments = {}
    nr = sum(i["role"]=="R" for i in ids)
    for j,mode in enumerate(("stage","whole")):
        for li,layer in enumerate((6,12)):
            x = np.stack([d[j][li] for d in desc])
            x /= np.linalg.norm(x,axis=-1,keepdims=True)
            d = 1-np.einsum("qid,rjd->qrij",x[nr:],x[:nr],optimize=True)
            n = d.shape[-1]
            ix = np.arange(n)
            costs = dict(NN=d.min(-1).mean(-1),fixed=d[:,:,ix,ix].mean(-1),
                         roll=np.min([d[:,:,ix,(ix+h)%n].mean(-1) for h in ix],0),
                         perm=np.array([[v[linear_sum_assignment(v)].mean() for v in a] for a in d]))
            for m,v in costs.items():
                segments[f"{mode}_L{layer}_{m}"] = np.sort(v,axis=1)[:,:int(np.ceil(.3*nr))].mean(1).tolist()
    np.savez_compressed(path.with_suffix(".npz"),**point)
    meta.update(seconds=monotonic()-started,checks=checks,segment_ids=ids[nr:],segments=segments,
                stage_hash=token_hashes,dtypes=model.dtypes,peak=torch.cuda.max_memory_allocated(),
                points=hashlib.sha256(path.with_suffix(".npz").read_bytes()).hexdigest())
    path.with_suffix(".tmp").write_text(json.dumps(meta,allow_nan=False))
    path.with_suffix(".tmp").replace(path)
    print(cfg,"complete",round(meta["seconds"]),flush=True)


if __name__=="__main__":
    import torch
    from gpu import Encoder
    OUT.mkdir(exist_ok=True)
    with torch.no_grad():
        model = Encoder()
        os.chdir(ROOT)
        for p in PERIODS:
            for noise in NOISES:
                run(model,p,noise)
