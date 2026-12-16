"""NUMBA_NUM_THREADS=4 PYTHONPATH=.deps python -B numeric.py"""
import json
import time
from pathlib import Path
import numpy as np
import stumpy
from design import cases, key


def score(sample):
    x, _, p, edges, _ = sample
    cycles = x.reshape(-1,p)
    template = np.median(cycles,axis=0)
    out = dict(template=np.abs(cycles-template).ravel(),
               lag=np.r_[np.full(p,np.nan),np.abs(x[p:]-x[:-p])])
    # Nonoverlapping P-blocks anchored at t=0, no oracle segmentation.
    desc = cycles.reshape(len(cycles),15,-1).mean(-1)
    d = np.abs(desc[:,None]-desc[None,:])
    costs = d.mean(-1)
    np.fill_diagonal(costs,np.inf)
    near = costs.argmin(1)
    out["ordered"] = np.repeat(d[np.arange(len(d)),near],p//15)
    # Best circular phase against the template.
    rolls = np.stack([np.roll(template,i) for i in range(p)])
    err = np.abs(cycles[:,None]-rolls)
    out["phase"] = err[np.arange(len(cycles)),err.mean(-1).argmin(1)].ravel()
    duration = np.full(len(x),np.nan)
    for a,b in zip(edges,edges[1:]):
        duration[a:b] = abs(b-a-p)/p
    out["duration"] = duration
    for z in (True,False):
        mp = stumpy.stump(x,m=p,normalize=z)[:,0].astype(float)
        trace = np.full(len(x),np.nan)
        trace[p//2:p//2+len(mp)] = mp
        out["MPz" if z else "MPraw"] = trace
    return out


if __name__=="__main__":
    Path("cache").mkdir(exist_ok=True)
    times = {}
    for k,i,cfg,samples in cases():
        for c,s in enumerate(samples):
            name = key(k,i,c)
            if name in times:
                continue
            begin = time.monotonic()
            np.savez_compressed(f"cache/num_{name}.npz",**score(s))
            times[name] = time.monotonic()-begin
    Path("cpu.json").write_text(json.dumps(times,indent=1))
