"""CPU-only synthetic check: predicted signed time offset of the stitched ViT4TS raw score peak
for a point anomaly, original harmonic_aggregation (isin(idx+1)) vs index-corrected (isin(idx)).
Uses unmodified upstream source (ast-extracted) for patch_scale, few_shot, harmonic_aggregation,
aggregate_anomaly_map, stitch_anomaly_maps, multi_scale_aggregation, align_anomaly_vector.
Synthetic tokens: an anomaly perturbs the patch tokens of the pixel column containing the point
(rows 5-9 = a vertical spike). No model weights, no data."""
import ast, math, json, numpy as np, torch, torch.nn.functional as F
from collections import defaultdict
def load(path, names, extra=None):
    tree=ast.parse(open(path).read()); ns={"torch":torch,"F":F,"np":np,"math":math,"defaultdict":defaultdict}
    if extra: ns.update(extra)
    for n in tree.body:
        if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names: exec(compile(ast.Module([n],[]),path,"exec"),ns)
    return ns
S="audit/vlm4ts_0be0fc5/src/"
mu=load(S+"models/model_utils.py",["patch_scale","harmonic_aggregation","few_shot","aggregate_anomaly_map","stitch_anomaly_maps"])
cv=load(S+"models/clip_vision.py",["multi_scale_aggregation"],{"patch_scale":mu["patch_scale"]})
ev=load(S+"evaluation/evaluation_utils.py",["align_anomaly_vector"])
src_h=ast.get_source_segment(open(S+"models/model_utils.py").read(), [n for n in ast.parse(open(S+"models/model_utils.py").read()).body if getattr(n,'name','')=="harmonic_aggregation"][0])
fixed_src=src_h.replace("torch.isin(idx+1, mask_patch)","torch.isin(idx, mask_patch)").replace("def harmonic_aggregation","def harmonic_fixed")
assert fixed_src!=src_h.replace("def harmonic_aggregation","def harmonic_fixed")
exec(fixed_src, mu)
H=W=15; D=64; ps=16; helper=mu["patch_scale"]((240,240)); g=torch.Generator().manual_seed(1)
def window_map(tok, mem, harm):
    L,M,Lm,Mm=cv["multi_scale_aggregation"](tok,ps,helper); Lmem,Mmem,_,_=cv["multi_scale_aggregation"](mem,ps,helper)
    ml=mu["few_shot"]({"s":Lmem},L,["s"]); mm=mu["few_shot"]({"s":Mmem},M,["s"]); mp=mu["few_shot"]({"s":mem.unsqueeze(2)},tok.unsqueeze(2),["s"])
    ml=harm((1,H,W),ml,Lm); mm=harm((1,H,W),mm,Mm); mp=mp.reshape(1,H,W)
    f=torch.nan_to_num((ml+mm+mp)/3.0,nan=0.0,posinf=0.0,neginf=0.0).unsqueeze(1).float()
    return F.interpolate(f,size=(240,240),mode="bilinear")[0,0].numpy()
def run(win, n_t=12, seed=0):
    step=win//4; T=step*(30-1)+win  # 30 windows
    rng=np.random.default_rng(seed); res={"orig":[],"fixed":[]}
    for trial in range(n_t):
        t0=int(rng.integers(win, T-win))
        maps={"orig":[],"fixed":[]}
        tmpl=torch.randn(1,H*W,D,generator=g); base=[tmpl+0.3*torch.randn(1,H*W,D,generator=g) for _ in range(30)]
        mem=torch.cat(base,0)+0.0
        for i in range(30):
            tok=base[i].clone(); s=i*step
            if s<=t0<s+win:
                col=(t0-s)*239/(win-1); pc=min(int(col//16),14)
                for r in range(5,10): tok[0,r*W+pc]+=torch.randn(D,generator=g)*2.0
            for k,h in (("orig",mu["harmonic_aggregation"]),("fixed",mu["harmonic_fixed"])):
                maps[k].append(window_map(tok,mem,h))
        for k in maps:
            v=mu["stitch_anomaly_maps"](np.stack(maps[k]),4,0.25)
            a=ev["align_anomaly_vector"](v,T,win,step,30)
            res[k].append(float(np.argmax(a)-t0))
    return {k:{"median_offset_pts":float(np.median(v)),"mean":float(np.mean(v)),"values":v} for k,v in res.items()}
out={"w240":run(240,n_t=40),"w28":run(28,n_t=40)}
json.dump(out,open("audit/checks/stitch_offset_sim.json","w"),indent=1)
for w in out:
    print(w,{k:(round(out[w][k]["median_offset_pts"],2),round(out[w][k]["mean"],2)) for k in out[w]})
