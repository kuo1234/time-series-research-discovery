"""Extends stitch_offset_sim: apply the upstream causal EWMA (pandas ewm, span=max(1,int(0.01*T)))
to the stitched+aligned synthetic score and measure the peak offset and the score rank of the true point."""
import json, numpy as np, pandas as pd
exec(open("audit/checks/stitch_offset_sim.py").read().split("out={")[0])
def run2(win, n_t=40, seed=0):
    step=win//4; T=step*(30-1)+win; span=max(1,int(T*0.01)); rng=np.random.default_rng(seed)
    res={k:{"raw_off":[],"ewm_off":[],"raw_rank":[],"ewm_rank":[]} for k in ("orig","fixed")}
    for trial in range(n_t):
        t0=int(rng.integers(win, T-win)); maps={"orig":[],"fixed":[]}
        tmpl=torch.randn(1,H*W,D,generator=g); base=[tmpl+0.3*torch.randn(1,H*W,D,generator=g) for _ in range(30)]
        mem=torch.cat(base,0)
        for i in range(30):
            tok=base[i].clone(); s=i*step
            if s<=t0<s+win:
                col=(t0-s)*239/(win-1); pc=min(int(col//16),14)
                for r in range(5,10): tok[0,r*W+pc]+=torch.randn(D,generator=g)*2.0
            for k,h in (("orig",mu["harmonic_aggregation"]),("fixed",mu["harmonic_fixed"])): maps[k].append(window_map(tok,mem,h))
        for k in maps:
            a=ev["align_anomaly_vector"](mu["stitch_anomaly_maps"](np.stack(maps[k]),4,0.25),T,win,step,30)
            e=pd.Series(a).ewm(span=span).mean().values
            res[k]["raw_off"].append(int(np.argmax(a)-t0)); res[k]["ewm_off"].append(int(np.argmax(e)-t0))
            # rank percentile of the true point (1.0 = highest score in series)
            res[k]["raw_rank"].append(float((a<a[t0]).mean())); res[k]["ewm_rank"].append(float((e<e[t0]).mean()))
    return {k:{m:float(np.median(v)) for m,v in d.items()} for k,d in res.items()}, span
out={}
for w in (240,28):
    r,span=run2(w); out[f"w{w}"]={"span":span,**r}
json.dump(out,open("audit/checks/ewma_shift_sim.json","w"),indent=1); print(json.dumps(out,indent=1))
