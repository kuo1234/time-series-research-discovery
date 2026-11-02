"""CPU-only algebraic check of VLM4TS@0be0fc5 Stage-1 map geometry.
Executes the UNMODIFIED source text of patch_scale, harmonic_aggregation, few_shot,
aggregate_anomaly_map (model_utils.py) and multi_scale_aggregation (clip_vision.py),
extracted via ast (to avoid importing open_clip). Synthetic tokens only; no weights, no data."""
import ast, math, json, sys, numpy as np, torch, torch.nn.functional as F
from collections import defaultdict
SRC = "audit/vlm4ts_0be0fc5/src/models/"
def load(fn, names):
    tree = ast.parse(open(SRC+fn).read()); ns = {"torch":torch,"F":F,"np":np,"math":math,"defaultdict":defaultdict}
    for node in tree.body:
        if isinstance(node,(ast.FunctionDef,ast.ClassDef)) and node.name in names:
            exec(compile(ast.Module([node],[]),fn,"exec"), ns)
    return ns
mu = load("model_utils.py", ["patch_scale","harmonic_aggregation","few_shot","aggregate_anomaly_map"])
cv = load("clip_vision.py", ["multi_scale_aggregation"]); cv["patch_scale"]=mu["patch_scale"]
patch_scale, harm, few_shot, agg = mu["patch_scale"], mu["harmonic_aggregation"], mu["few_shot"], mu["aggregate_anomaly_map"]
msa = cv["multi_scale_aggregation"]
H=W=15; D=64; ps=16
helper = patch_scale((240,240))
g = torch.Generator().manual_seed(0)
# Normal tokens: smooth-ish random field so neighbouring patches differ (avoid trivial ties)
base = torch.randn(1, H*W, D, generator=g)
MEM = base.repeat(7,1,1) + 0.3*torch.randn(7, H*W, D, generator=g)
def score_maps(tokens, mem_tokens):
    L_t, M_t, Lmask, Mmask = msa(tokens, ps, helper)
    Lm, Mm, _, _ = msa(mem_tokens, ps, helper)
    mem = {"s": None}
    m_l = few_shot({"s":Lm}, L_t, ["s"]); m_m = few_shot({"s":Mm}, M_t, ["s"]); m_p = few_shot({"s":mem_tokens.unsqueeze(2)}, tokens.unsqueeze(2), ["s"])
    m_l = harm((1,H,W), m_l, Lmask); m_m = harm((1,H,W), m_m, Mmask); m_p = m_p.reshape(1,H,W)
    return m_l[0].numpy(), m_m[0].numpy(), m_p[0].numpy(), Lmask, Mmask
out = {}
# 1) structural NaN map
Lm_, Mm_, Pm_, Lmask, Mmask = score_maps(base, MEM)
out["nan_positions_L"] = np.argwhere(np.isnan(Lm_)).tolist(); out["nan_positions_M"] = np.argwhere(np.isnan(Mm_)).tolist()
out["mask_id_range"] = [int(Lmask.min()), int(Lmask.max())]
# 2) impulse test: one anomalous patch at (r,c); memory = 5 copies of the clean tokens
rows=[]
L0,M0,P0,_,_ = score_maps(base, MEM)
for r in [3,7,11]:
    for c in range(H):
        tok = base.clone(); tok[0, r*W+c] = torch.randn(D, generator=g)*3
        Lm_, Mm_, Pm_, _, _ = score_maps(tok, MEM)
        def peak(m, ref):
            m2 = np.nan_to_num(m - ref, nan=-1e9); i = np.unravel_index(np.argmax(m2), m2.shape); return [int(i[0]), int(i[1])]
        rows.append({"r":r,"c":c,"P":peak(Pm_,P0),"M":peak(Mm_,M0),"L":peak(Lm_,L0)})
dc = defaultdict(list)
for x in rows:
    for b in "PML":
        dc[b].append((x[b][0]-x["r"], x[b][1]-x["c"]))
out["peak_offset_counts"] = {b: {str(k): v.count(k) for k in sorted(set(v))} for b,v in dc.items()}
# 3) time-domain effect after official fusion -> nan_to_num -> bilinear -> top25% rows
def fused_vector(tok):
    Lm_, Mm_, Pm_, _, _ = score_maps(tok, MEM)
    fused = torch.nan_to_num(torch.tensor((Lm_+Mm_+Pm_)/3.0), nan=0.0, posinf=0.0, neginf=0.0)
    up = F.interpolate(fused[None,None].float(), size=(240,240), mode="bilinear")[0,0].numpy()
    return agg(up, 0.25)
clean = fused_vector(base)
offs=[]
for c in range(2,13):
    tok = base.clone(); tok[0, 7*W+c] = torch.randn(D, generator=g)*3
    v = fused_vector(tok) - clean
    true_px = c*16+7.5
    offs.append({"col":c, "argmax_px_minus_true": float(np.argmax(v)-true_px),
                 "centroid_px_minus_true": float((np.clip(v,0,None)*np.arange(240)).sum()/np.clip(v,0,None).sum()-true_px)})
out["fused_offsets_px"] = offs
a = np.array([o["argmax_px_minus_true"] for o in offs]); cc = np.array([o["centroid_px_minus_true"] for o in offs])
out["summary"] = {"argmax_offset_px_median": float(np.median(a)), "centroid_offset_px_median": float(np.median(cc)),
  "w240_points_per_px": 240/239, "w28_points_per_px": 27/239}
# 4) row-wrap: anomaly at column 0 of row 8 -> where does L/M respond?
tok = base.clone(); tok[0, 8*W+0] = torch.randn(D, generator=g)*3
Lm_, Mm_, Pm_, _, _ = score_maps(tok, MEM)
dL = np.nan_to_num(Lm_ - L0); 
out["wrap_L_response_row7_col14"] = float(dL[7,14]); out["wrap_L_response_row8_col0"] = float(dL[8,0]); out["wrap_L_max_pos"] = list(map(int,np.unravel_index(np.argmax(dL), dL.shape)))
json.dump(out, open("audit/checks/harmonic_shift_check.json","w"), indent=1)
print(json.dumps({k:out[k] for k in ["nan_positions_L","nan_positions_M","mask_id_range","peak_offset_counts","summary","wrap_L_response_row7_col14","wrap_L_response_row8_col0","wrap_L_max_pos"]}))
