"""Run from S12_PROBES only after the PERIOD visual process exits."""
import json
import os
import tempfile
import time
from itertools import groupby
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
import visual as v
from period import ROOT, load, sha
from probes import rows, online, residual, inject

HERE = Path.cwd()


def save(path, scores):
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **scores)
    tmp.replace(path)


def encode(model, z, w, starts, path):
    out = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32,
                                    shape=(len(starts),225,896))
    for j, images in v.render(z, w, starts):
        patch = model.encode_image(torch.from_numpy(images).cuda(), v.s4.PATCH, use_mask=False)[2]
        out[j:j+len(images)] = patch.squeeze(2).float().cpu().numpy()
    return out


def grids(tokens, starts, w, fit, first, pref, tmp):
    refs = v.b0.reference_ids(fit)
    if len(refs)<3:
        return None
    if pref:
        # Some short prefixes have <3 references for calibration queries.
        valid = np.array([v.b0.legal_reference_mask(starts, i, refs, w).sum() >= 3
                          for i in range(first,len(starts))])
        if not valid.any():
            return None
    feats = v.prefix_pcw(tokens, fit, tmp/"pcw.npy", "cuda") if pref else \
        v.b0.fit_pcw_official(tokens, harness_dir=v.HARNESS, scratch_dir=tmp)
    old = v.b0.W
    try:
        v.b0.W = w
        g = np.full((len(starts)-first,225),np.nan,np.float32)
        ranges = np.flatnonzero(np.diff(np.r_[False,valid,False])).reshape(-1,2) if pref else [(0,len(g))]
        for a,b in ranges:
            g[a:b] = v.b0.score_patch_grid_variants(feats, starts, refs, schemes=["B0"],
                query_batch=16,ref_batch=128,device="cuda",query_start=first+a,query_stop=first+b)["B0"]
        return g
    finally:
        v.b0.W = old


def p1(model, preprocess, sid, x, c):
    out = {}
    for pref in (False,True):
        layout = v.plan(len(x), c, 240, pref)
        if layout is None:
            continue
        starts, first, fit, _ = layout
        with tempfile.TemporaryDirectory(dir=HERE) as scratch:
            tmp = Path(scratch)
            cache = ROOT/"tokens"/sha(sid)[:24]/(("FIX240-PREF" if pref else "FIX240")+".npy")
            if cache.exists():
                tokens = np.load(cache,mmap_mode="r")
                assert tokens.shape == (len(starts),225,896)
            else:
                z = v.prefix_normalize(x,c) if pref else preprocess(x)
                tokens = encode(model,z,240,starts,tmp/"tokens.npy")
            g = grids(tokens,starts,240,fit,first,pref,tmp)
            assert np.isfinite(g).all()
            start = starts[first]
            if not pref:
                out["OFF"] = v.stitch(g,starts[first:],len(x),240,"cuda")[c-start:]
            # Preserve B0 vertical interpolation/reduction, with no horizontal mixing.
            img = F.interpolate(torch.from_numpy(g).reshape(-1,1,15,15),size=(240,15),mode="bilinear")
            cols = v.s4.view_reduce(img[:,0],torch,F).numpy()
            for d in ([0,120] if pref else [0,60,120,180]):
                key = ("PREF-" if pref else "")+("EDGE" if not d else f"DELAY-{d}")
                out[key] = online(cols,len(x)-start,d)[c-start:]
    return out


def shifted(starts, w, d):
    a, m, h = d["a"], d["length"], d["target"]
    left = np.flatnonzero(starts+w<=a)
    right = np.flatnonzero(starts>=a+m)
    middle = np.arange(60*len(left), min(a+h,d["n"]+h-m-w+1), 60)
    ids = np.r_[starts[left], middle, starts[right]+h-m]
    assert (np.diff(ids)>0).all()
    return ids, left, middle, right


def stitch(g, starts, n, w):
    out, counts = np.zeros(n), np.zeros(n)
    if g is None:
        return np.full(n,np.nan)
    for j in range(0,len(g),64):
        t = torch.as_tensor(g[j:j+64],device="cuda").reshape(-1,1,15,15)
        image = F.interpolate(t,size=(240,w),mode="bilinear")[:,0]
        vectors = v.s4.view_reduce(image,torch,F).cpu().numpy()
        for s,vec in zip(starts[j:j+64],vectors):
            if np.isfinite(vec).all():
                out[s:s+w] += vec
                counts[s:s+w] += 1
    return np.divide(out,counts,out=np.full(n,np.nan),where=counts>0)


def p4(model, x, jobs, synthetic=False):
    c, p = jobs[0][1]["c"],jobs[0][1]["p"]
    outputs = {i:{} for i,_ in jobs}
    for name,w,pref in [("V0-PREF",240,True),("V0-PER",p,True),("V0-OFF",240,False)]:
        starts = np.arange(0,len(x)-w+1,60)
        fit = c if pref else len(x)
        z = v.prefix_normalize(x,fit)
        with tempfile.TemporaryDirectory(dir=HERE) as scratch:
            tmp = Path(scratch)
            clean = encode(model,z,w,starts,tmp/"clean.npy")
            for i,d in jobs:
                if synthetic:
                    y = inject(x,d,1.)
                else:
                    with np.load(f"cpu/{i}.npz") as f:
                        y = f["x"]
                ids,left,middle,right = shifted(starts,w,d)
                tokens = np.lib.format.open_memmap(tmp/"mix.npy", mode="w+",dtype=np.float32,
                                                    shape=(len(ids),225,896))
                tokens[:len(left)] = clean[:len(left)]
                if len(right):
                    tokens[-len(right):] = clean[-len(right):]
                if len(middle):
                    # Keep clean sample coordinates after the time warp.
                    a,m,h = d["a"],d["length"],d["target"]
                    trend = x-residual(x,fit)
                    warped = np.r_[trend[:a],np.linspace(trend[a],trend[a+m-1],h),trend[a+m:]]
                    r = x[:fit]-trend[:fit]
                    norm = (y-warped-r.min())/np.ptp(r) if np.ptp(r) else np.zeros_like(y)
                    tokens[len(left):len(left)+len(middle)] = encode(model,norm,w,middle,tmp/"new.npy")
                count = int((ids+w<=c).sum()) if pref else len(ids)
                g = grids(tokens,ids,w,count,0,pref,tmp)
                outputs[i][name] = stitch(g,ids,len(y),w)
                del tokens
    return outputs


@torch.no_grad()
def main():
    assert "CPU metrics" in (ROOT/"run.log").read_text()
    args = SimpleNamespace(harness_dir=v.HARNESS,upstream_src=ROOT/"src",
                           expected_commit="0be0fc5",weights=ROOT/"model.pt")
    _,_,_,model,preprocess,*_ = v.enc.load_encoder(args)
    os.chdir(HERE)
    x = np.sin(np.arange(1500)/9.)
    smoke = p1(model,preprocess,"demo",x,900)
    assert len(smoke)==7 and all(len(s)==600 and np.isfinite(s).all() for s in smoke.values())
    demo = dict(n=len(x),c=900,p=57,a=1120,length=171,target=256,kind="SCALE")
    test = p4(model,x,[(0,demo)],synthetic=True)[0]
    assert all(len(s)==1585 and np.isfinite(s[1120:1376]).any() for s in test.values())
    print("GPU_SMOKE_PASS")
    for folder in ("gpu","points"):
        Path(folder).mkdir(exist_ok=True)
    for r in sorted(rows(),key=lambda a:int(a["T"])):
        sid = r["id"]
        path = Path("points")/(sha(sid)+".npz")
        if not path.exists():
            while v.enc.free_available_gib()<6:
                time.sleep(30)
            save(path,p1(model,preprocess,sid,load(sid),int(r["train_end"])))
            print("P1",sid)
    print("P1_DONE")
    jobs = enumerate(json.loads(Path("design.json").read_text()))
    for sid,group in groupby(jobs,key=lambda t:t[1]["id"]):
        jobs2 = [(i,d) for i,d in group if d["a"] is not None and not Path(f"gpu/{i}.npz").exists()]
        if not jobs2:
            continue
        while v.enc.free_available_gib()<6:
            time.sleep(30)
        x = load(sid)[:jobs2[0][1]["n"]].astype(float)
        for i,scores in p4(model,x,jobs2).items():
            save(Path(f"gpu/{i}.npz"),scores)
        print("P4",sid)


if __name__=="__main__":
    main()
