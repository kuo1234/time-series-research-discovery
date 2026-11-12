"""MM-1 GPU scorer: memory-matching arms on ONE frozen token cache per series (w240/s60, ViT-B-16-plus-240 laion400m_e31,
FIXED harmonic isin(idx)). Downstream (3-scale fusion /3, bilinear 240x240, stitch agg 0.25) copied from syn1_score.py.
GATE (before any SYN series), on Yahoo A3 TS2/TS4 (read DEV series, no labels touched):
  G1 harmonic_fast == harmonic_fixed (max|d| <= 1e-9 on the M0 maps);  G2 M0 == saved E-ALIGN FIXED (max|d| <= 1e-6).
Arms (per scale s, query window i, token p; d_ijp = 0.5 * min_r (1 - cos(z_ip, z_jr)) over window j's tokens of scale s):
  M0        median-reference over all windows incl. i (upstream)      M1      median-reference, leave-one-out (j != i)
  MR_ovl    median-reference over |i-j| > 3 (no temporal overlap)
  AP_<q>_<ex>  q in {med (lower median), k1, k3} order statistic of d_ijp over j in V_i; ex: self (j != i) | ovl (|i-j| > 3)
            AP_med_self = paper Table 5 all-pairs.
  PH_med    median-reference over same-phase windows (estimated period), j != i;  PH_med_ovl  same, |i-j| > 3
  PH_k3_ovl k3 over same-phase windows with |i-j| > 3;  PHO_med  PH_med with the oracle period (synthetic only)
  Phase arms fall back to the non-phase counterpart (M1 / MR_ovl / AP_k3_ovl) when no period is found or < 3 refs remain.
Usage: python mm_score.py <RUN> <E> <OUT>"""
import ast, json, os, pathlib, sys, time
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np, pandas as pd, torch, torch.nn.functional as F
RUN = pathlib.Path(sys.argv[1]).resolve(); E = pathlib.Path(sys.argv[2]).resolve(); OUT = pathlib.Path(sys.argv[3]).resolve()
HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); import mm_common as mc
SRC = RUN / "VLM4TS" / "src"; os.chdir(SRC); sys.path.insert(0, str(SRC))
import models.model_utils as mu
from models.clip_vision import CLIP_AD, multi_scale_aggregation
from models.model_utils import patch_scale
import ast as _ast
_text = (SRC / "models" / "model_utils.py").read_text()
_node = [n for n in _ast.parse(_text).body if isinstance(n, _ast.FunctionDef) and n.name == "harmonic_aggregation"][0]
_seg = _ast.get_source_segment(_text, _node); assert _seg.count("torch.isin(idx+1, mask_patch)") == 1
exec(compile(_seg.replace("torch.isin(idx+1, mask_patch)", "torch.isin(idx, mask_patch)").replace("def harmonic_aggregation", "def harmonic_fixed"), "hf", "exec"), mu.__dict__)
harmonic_fixed = mu.__dict__["harmonic_fixed"]
DEV = torch.device("cuda"); MASK = patch_scale(image_size=(240, 240)); BS = 25; STEP = 60; OVL = 3

def member(mask):                      # A[idx, row] = idx in mask[:, row]  (mask: [L, R] patch ids per pooled token)
    m = mask.T.long(); A = torch.zeros(225, m.shape[0], dtype=torch.bool)
    for r in range(m.shape[0]): A[m[r], r] = True
    return A.to(DEV)

def harmonic_fast(sim, A):             # sim [b, R] distances; same semantics as harmonic_fixed (1/0 -> inf -> 0)
    inv = 1.0 / sim.double(); num = A.sum(1).double()
    den = torch.where(A.unsqueeze(0), inv.unsqueeze(1), torch.zeros((), dtype=torch.float64, device=DEV)).sum(-1)
    return (num / den).view(-1, 15, 15)

def vit_tokens(model, imgs):
    out = []
    with torch.no_grad():
        for i in range(0, imgs.shape[0], BS):
            x = torch.from_numpy(np.ascontiguousarray(imgs[i:i + BS])).float().to(DEV); _, t = model.encode_image(x); out.append(t)
    return torch.cat(out)

def medref(Z, sets):                   # Z [n,N,D] raw tokens; sets: list (len n) of window-id lists -> [n,N]
    zq = F.normalize(Z, dim=-1); out = []; cache = {}
    for i, S in enumerate(sets):
        key = tuple(S)
        if key not in cache: cache[key] = F.normalize(torch.median(Z[list(S)], dim=0).values, dim=-1)
        out.append(0.5 * (1.0 - zq[i] @ cache[key].T).min(dim=1).values)
    return torch.stack(out)

def pairdist(Z):                       # -> D [n(query), N, n(ref)] = 0.5 * min_r (1 - cos)
    z = F.normalize(Z, dim=-1); n, N, Dm = z.shape; flat = z.reshape(n * N, Dm); out = []
    for i in range(n):
        s = (z[i] @ flat.T).view(N, n, N).max(dim=2).values; out.append(0.5 * (1.0 - s))
    return torch.stack(out)

def ostat(Dt, allowed, q):             # Dt [n,N,n]; allowed list of lists; q 'med'|'k1'|'k3'
    out = []
    for i, S in enumerate(allowed):
        v = Dt[i][:, list(S)]; m = v.shape[1]
        if q == "med": out.append(torch.median(v, dim=1).values)
        else: k = min(int(q[1:]), m); out.append(torch.kthvalue(v, k, dim=1).values)
    return torch.stack(out)

def fuse(sc, Am):                      # sc: dict scale -> [n, N]; returns stitched T vector (FIXED downstream)
    n = sc["P"].shape[0]; maps = []
    for i in range(0, n, BS):
        l2 = harmonic_fast(sc["L"][i:i + BS], Am["L"]); m2 = harmonic_fast(sc["M"][i:i + BS], Am["M"])
        p2 = sc["P"][i:i + BS].reshape(-1, 15, 15)
        fz = torch.nan_to_num((l2 + m2 + p2) / 3.0, nan=0.0, posinf=0.0, neginf=0.0)
        maps.append(F.interpolate(fz.unsqueeze(1), size=(240, 240), mode="bilinear").squeeze(1).cpu().numpy())
    return mu.stitch_anomaly_maps(np.concatenate(maps, 0), 4, 0.25)

def all_arms(P, x_raw, P_oracle=None):
    L, M, Lm, Mm = multi_scale_aggregation(P, 16, MASK); Z = {"L": L, "M": M, "P": P}; n = P.shape[0]
    ids = list(range(n)); loo = [[j for j in ids if j != i] for i in ids]; ovl = [[j for j in ids if abs(i - j) > OVL] for i in ids]
    Pe, h = mc.period_estimate(x_raw); info = {"P_hat": Pe, "acf_h": h, "n_phases": mc.n_phases(Pe)}
    def ph_sets(Pp, excl):
        g = mc.phase_groups(n, STEP, Pp); fb = 0; out = []
        for i in ids:
            base = excl[i]
            if g is None: out.append(base); fb += 1; continue
            S = [j for j in g[i] if j in base]
            if len(S) < 3: out.append(base); fb += 1
            else: out.append(S)
        return out, fb
    phl, fb1 = ph_sets(Pe, loo); pho, fb2 = ph_sets(Pe, ovl); info.update(fb_PH_med=fb1, fb_PH_ovl=fb2)
    sets = {"M0": [ids] * n, "M1": loo, "MR_ovl": ovl, "PH_med": phl, "PH_med_ovl": pho}
    if P_oracle is not None:
        po, fb3 = ph_sets(float(P_oracle), loo); sets["PHO_med"] = po; info["fb_PHO"] = fb3
    sc = {a: {} for a in list(sets) + [f"AP_{q}_{e}" for q in ("med", "k1", "k3") for e in ("self", "ovl")] + ["PH_k3_ovl"]}
    tm = {}
    for s in ("L", "M", "P"):
        t0 = time.time()
        for a, S in sets.items(): sc[a][s] = medref(Z[s], S)
        torch.cuda.synchronize(); tm[f"medref_{s}"] = time.time() - t0; t0 = time.time()
        Dt = pairdist(Z[s]); torch.cuda.synchronize(); tm[f"pairdist_{s}"] = time.time() - t0
        for q in ("med", "k1", "k3"):
            sc[f"AP_{q}_self"][s] = ostat(Dt, loo, q); sc[f"AP_{q}_ovl"][s] = ostat(Dt, ovl, q)
        sc["PH_k3_ovl"][s] = ostat(Dt, pho, "k3"); del Dt
    Am = {"L": member(Lm), "M": member(Mm)}
    info["timing_s"] = {k: round(v, 4) for k, v in tm.items()}
    info["pairs"] = int(n * (n - 1) * sum(Z[s].shape[1] ** 2 for s in Z))
    return {a: fuse(v, Am) for a, v in sc.items()}, info

def main():
    t0 = time.time(); OUT.mkdir(parents=True, exist_ok=True)
    clip = CLIP_AD(model_name="ViT-B-16-plus-240", device=DEV).eval()
    gate = {}
    with torch.no_grad():
        for f in ("A3Benchmark-TS2", "A3Benchmark-TS4"):
            imgs = np.load(RUN / "VLM4TS" / "results" / "YAHOOA3" / f / f"{f}_line_img.npy", mmap_mode="r")
            P = vit_tokens(clip.model, imgs); L, M, Lm, Mm = multi_scale_aggregation(P, 16, MASK); n = P.shape[0]
            mem = {k: {f: torch.median(t, dim=0).values.unsqueeze(0)} for k, t in (("L", L), ("M", M), ("P", P.unsqueeze(2)))}
            g1 = 0.0
            for i in range(0, n, BS):
                b = L[i:i + BS].shape[0]; hw = (b, 15, 15)
                ml = mu.few_shot(mem["L"], L[i:i + BS], [f] * b); mm = mu.few_shot(mem["M"], M[i:i + BS], [f] * b)
                g1 = max(g1, float((harmonic_fixed(hw, ml, Lm).to(DEV) - harmonic_fast(ml, member(Lm))).abs().max()),
                         float((harmonic_fixed(hw, mm, Mm).to(DEV) - harmonic_fast(mm, member(Mm))).abs().max()))
            x = pd.read_csv(RUN / "VLM4TS" / "data" / "raw" / f"{f}.csv")["value"].values
            arms, info = all_arms(P, x)
            ref = np.load(RUN / "e_align_20261027" / "scores" / "A3_w240" / f"{f}.npz")["FIXED"]
            gate[f] = {"harm_fast_vs_fixed": g1, "M0_vs_saved_FIXED": float(np.max(np.abs(arms["M0"] - ref))), "info": info}
            np.savez(OUT / f"dev_{f}.npz", **arms)
    ok = all(v["harm_fast_vs_fixed"] <= 1e-9 and v["M0_vs_saved_FIXED"] <= 1e-6 for v in gate.values())
    (OUT / "gate.json").write_text(json.dumps({"pass": ok, "series": gate}, indent=1)); print("GATE", ok, flush=True)
    if not ok: sys.exit(7)
    # label-free period scan on the read real series (Step 0b)
    meta = pd.read_csv(RUN / "VLM4TS" / "data" / "raw" / "datasets_multivariate.csv", header=None, names=["d", "files"]); rows = []
    for r in meta.itertuples():
        if r.d.strip() not in ("YAHOOA3", "artificialWithAnomaly", "realAdExchange"): continue
        for f in ast.literal_eval(r.files):
            p = RUN / "VLM4TS" / "data" / "raw" / f"{f}.csv"
            if not p.exists(): p = RUN / "VLM4TS" / "data" / "raw" / f
            if not p.exists(): continue
            x = pd.read_csv(p)["value"].values; Pe, h = mc.period_estimate(x)
            rows.append({"dataset": r.d.strip(), "series": f, "T": len(x), "P_hat": Pe, "acf_h": h, "n_phases": mc.n_phases(Pe)})
    pd.DataFrame(rows).to_csv(OUT / "real_periods.csv", index=False); print("REAL_PERIODS", len(rows), flush=True)
    # synthetic
    sm = pd.read_csv(E / "VLM4TS" / "data" / "raw" / "datasets_multivariate.csv", header=None, names=["d", "files"])
    sd = OUT / "scores"; sd.mkdir(exist_ok=True); infos = {}
    for r in sm.itertuples():
        ds = r.d.strip(); Po = None if ds.endswith("_AR") else int(ds.split("_P")[1])
        for f in ast.literal_eval(r.files):
            imgs = np.load(E / "VLM4TS" / "results" / ds / f / f"{f}_line_img.npy", mmap_mode="r")
            x = pd.read_csv(E / "VLM4TS" / "data" / "raw" / f"{f}.csv")["value"].values
            with torch.no_grad():
                P = vit_tokens(clip.model, imgs); arms, info = all_arms(P, x, Po)
            np.savez(sd / f"{f}.npz", **{k: v.astype(np.float32) for k, v in arms.items()}); infos[f] = info
        print(ds, round(time.time() - t0, 1), flush=True)
    (OUT / "syn_info.json").write_text(json.dumps(infos, indent=1)); print("DONE", len(infos), round(time.time() - t0, 1))

if __name__ == "__main__":
    main()
