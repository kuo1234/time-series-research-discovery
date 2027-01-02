"""v3: same-background jitter pairs and rotation diagnostics. Run with launch.sh."""
from pathlib import Path
import hashlib
import json
import os
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"v2"))
from frozen import fit, phases, PERIODS, NOISES, generate
from fixture import parts, segment

OUT = ROOT/"scores"
EVENTS = (4,6,8)


def background(p,noise,phase,seed):
    """Keep v1 jitter lengths and original time noise, change only clean order."""
    kw = dict(period=p,phase=phase,noise=noise,seed=seed)
    sample = generate("jitter",**kw)
    err = np.random.default_rng(seed).normal(0,noise,len(sample.x))
    starts = sample.boundaries
    def cycle(e,order):
        j = e-int(phase>0)
        a,b = map(int,starts[j:j+2])
        ns = parts(b-a)
        z = np.concatenate([segment(i,ns[i]) for i in order])
        x = sample.x.copy()
        x[a:b] = z+err[a:b]
        return x,[a,a+ns[0],b-ns[-1],b]
    return sample,cycle


def rows(p,noise):
    for i in range(4):
        s = generate(control=True,seed=1000+i,phase=phases(p)[i%2],period=p,noise=noise)
        yield f"R{i}","R","stable",{},s
    for role,seeds in (("C",range(8100,8104)),("E",(9100,9101))):
        for seed in seeds:
            for phase in phases(p):
                s,cycle = background(p,noise,phase,seed)
                base = f"{role}_{seed}_{phase}"
                cfg = dict(seed=seed,phase=phase,base=base)
                yield base,role,"jitter",cfg,s
                for e in (EVENTS if role=="E" else (EVENTS[(seed-8100)%3],)):
                    assert np.array_equal(cycle((e),[0,1,2,3])[0],s.x)
                    for k,order in (("rot",[1,2,3,0]),("swap",[0,2,1,3])):
                        if k=="swap" and role=="C":
                            continue
                        x,span = cycle(e,order)
                        a,l,h,b = span
                        if k=="swap":
                            assert np.array_equal(x[:l],s.x[:l]) and np.array_equal(x[h:],s.x[h:])
                        yield f"{base}_{e}_{k}",role,k,dict(cfg,e=e,span=span),s._replace(x=x)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fingerprint():
    return {f:digest(ROOT/f) for f in ("run.py","../fixture.py","../v2/design.py",
                                       "../v2/gpu.py","../v2/frozen.py")}


def rotation(model,p,noise,norm,meta):
    """Identical 15-column L6/L12 tokens vs re-rendered same noisy cycle."""
    from gpu import render_spans
    spans,ids = [],[]
    for role,seeds in (("R",range(1000,1004)),("C",range(8100,8104)),("E",(9100,9101))):
        for seed in seeds:
            for ph in (phases(p) if role=="E" else [phases(p)[seed%2]]):
                z = norm(generate(control=True,period=p,phase=ph,seed=seed,noise=noise).x)
                for e in EVENTS:
                    a = e*p-ph
                    for label,shift in (("orig",0),("raw4",4*p//15),("quarter",p//4)):
                        if role!="E" and shift:
                            continue
                        ids.append(dict(role=role,seed=seed,ph=ph,e=e,kind=label))
                        spans.append(np.roll(z[a:a+p],-shift))
    images = render_spans(np.concatenate(spans),[(i*p,(i+1)*p) for i in range(len(spans))])
    t = model(images).reshape(2,len(images),15,15,-1).mean(2,dtype=np.float64)
    t /= np.linalg.norm(t,axis=-1,keepdims=True)
    meta["cycle_images"]=len(images)
    records = []
    for li,layer in enumerate((6,12)):
        refs = t[li,:12]
        for i,entry in enumerate(ids):
            if entry["role"]=="R":
                continue
            q = t[li,i]
            if entry["kind"]=="orig":
                orig = q
            variants = [(entry["kind"],q)]
            if entry["role"]=="E" and entry["kind"]=="orig":
                variants.append(("token4",np.roll(q,-4,axis=0)))
            for label,v in variants:
                d = np.array([1-(np.roll(v,h,axis=0)*refs).sum(2).mean(1) for h in range(15)])
                direct = [1-(np.roll(v,h,axis=0)*orig).sum(1).mean() for h in range(15)]
                records.append(dict(entry,kind=label,layer=layer,shift=int(np.argmin(direct)),
                                    residual=float(min(direct)),cost=float(np.sort(d.min(0))[:4].mean())))
    return records


def run(model,p,noise):
    import gpu
    from gpu import sha, PCW, columns, b0_grid, ordered, b0, H, render_spans
    start = time.monotonic()
    path = OUT/f"P{p}_n{noise:.2f}.json"
    target = path.with_suffix(".npz")
    if path.exists():
        d = json.loads(path.read_text())
        assert d["code"]==fingerprint() and d["weights"]==model.weights and d["sha"]==digest(target)
        return
    data = list(rows(p,noise))
    norm,scale = fit(data)
    starts = np.arange(0,14*p-239,60)
    meta = dict(p=p,noise=noise,scale=scale,code=fingerprint(),weights=model.weights,
                W=240,S=60,starts=starts.tolist(),release=(starts+240).tolist(),coverage=[0,14*p],
                cases={},commit=model.commit)
    refs,cache,grids,points = [],{},{},{}
    for name,role,kind,c,s in data:
        z = norm(s.x)
        keys = [(int(a),sha(z[a:a+240])) for a in starts]
        need = [key for key in keys if key not in cache]
        if need:
            images = render_spans(z,[(a,a+240) for a,_ in need])
            if name=="R0":
                _,official = gpu.s4.render_views(s.x,norm,model.draw,.1,ROOT/"scratch")
                assert np.array_equal(images,official)
            t = model(images)
            assert model.dtypes==["torch.float32"]*2
            for j,key in enumerate(need):
                cache[key] = t[:,j]
        meta["cases"][name] = dict(c,role=role,kind=kind,x=sha(s.x),
            starts=s.boundaries.tolist(),tokens=sha(np.stack([cache[key] for key in keys],1)))
        if role=="R":
            refs.extend(cache[key] for key in keys)
            continue
        if refs:
            bank = {}
            for li in range(2):
                a = np.stack([v[li] for v in refs])
                pcw = PCW(a)
                ref = pcw(a)
                bank[li] = pcw,ref,columns(ref)
            meta["m"] = len(refs)
            refs.clear()
        if need:
            for key in need:
                grids[key]={}
            for li,layer in enumerate((6,12)):
                pcw,r,col = bank[li]
                q = pcw(t[li])
                block = {"B0":b0_grid(r,q)} if layer==12 else {}
                for m,v in ordered(col,columns(q),("fixed","perm","roll")).items():
                    block[f"L{layer}_{m}"] = np.tile(v.cpu().numpy(),(1,15))
                for m,g in block.items():
                    for j,key in enumerate(need):
                        grids[key][m] = g[j]
        for m in grids[keys[0]]:
            g = np.stack([grids[key][m] for key in keys])
            points[name+"|"+m] = b0.patch_grids_to_official_points(g,starts,len(z),H,device="cuda")
    meta["images"] = len(cache)
    cache.clear()
    meta["rotation"] = rotation(model,p,noise,norm,meta)
    np.savez_compressed(target,**points)
    import torch
    meta.update(sha=digest(target),seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated())
    path.with_suffix(".tmp").write_text(json.dumps(meta,allow_nan=False))
    path.with_suffix(".tmp").replace(path)
    print(path.name,meta["seconds"],flush=True)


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
