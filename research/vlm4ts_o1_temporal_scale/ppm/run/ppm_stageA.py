"""PPM Stage A (PPM_PRERUN.md). Patch-phase memory for ViT4TS on all six E-HYB Stage A groups (read data, reused by owner
decision 2026-11-05). GPU encodes of cached upstream line images; all scoring downstream of the memory uses upstream
VLM4TS@0be0fc5 functions (few_shot for M0, harmonic_aggregation with the FIXED idx patch, stitch_anomaly_maps, align).
Groups: A3, A4, NABDEV, NABU (E-CONFIRM ec_sets) and ELB_SMD, ELB_OTHER (labelled E-LAYER Stage B series, as in E-HYB).
Gates: A0_M0 must reproduce the stored A0/FIXED stitched vector (max |d| <= 1e-4) for every series.
VUS-PR = TSB-AD generate_curve(lab, s, find_length_rank(value, 1), 'opt', 250)[7], no smoothing (same as E-HYB).
Usage: python ppm_stageA.py <RUN> <OUT> [limit_per_group]"""
import os, sys, json, pathlib, time, ast
os.environ["EC_GROUPS"] = "A3,A4,NABDEV,NABU"; os.environ.setdefault("HF_HUB_OFFLINE", "1")
LIMIT = int(sys.argv[3]) if len(sys.argv) > 3 else 0
if LIMIT: os.environ["EC_LIMIT"] = str(LIMIT)
import numpy as np, pandas as pd
from scipy.signal import detrend
from scipy.stats import rankdata
RUN = pathlib.Path(sys.argv[1]).resolve(); OUT = pathlib.Path(sys.argv[2]).resolve(); OUT.mkdir(parents=True, exist_ok=True)
SC = RUN / "ppm_20261105" / ("scores_smoke" if LIMIT else "scores"); SC.mkdir(parents=True, exist_ok=True)  # stays on kuo
sys.path.insert(0, str(RUN / "e_confirm_scripts")); import ec_sets, g1_pilot_metrics as gp
W, S, TOL, SEED, NB = 240, 60, 2, 20261105, 10000
EB = RUN / "elayer_B"
GROUPS = ["A3", "A4", "NABDEV", "NABU", "ELB_SMD", "ELB_OTHER"]

def est_period(x, lo=16):                       # frozen from the dev run (ash_real.py)
    hi = min(len(x) // 3, 1000); y = detrend(x); y = y - y.mean()
    ac = np.correlate(y, y, "full")[len(y) - 1:]; ac = ac / (ac[0] + 1e-12); a = ac[lo:hi]
    pk = [l for l in range(1, len(a) - 1) if a[l] > a[l - 1] and a[l] >= a[l + 1] and a[l] > 0.2]
    return int(lo + max(pk, key=lambda l: a[l])) if pk else None

def jobs():
    J = [(G, ds, f) for G in ("A3", "A4", "NABDEV", "NABU") for ds, f in ec_sets.members(RUN, G)]
    aud = json.loads((EB / "b0v3" / "audit.json").read_text()); e = []
    for c in aud["candidates"]:
        if c["status"] == "ELIGIBLE" and c["has_labelled_anomaly"]:
            e.append(("ELB_SMD" if c["source"] == "SMD" else "ELB_OTHER", c["source"], c["name"]))
    if LIMIT: e = [x for x in e if x[0] == "ELB_SMD"][:LIMIT] + [x for x in e if x[0] == "ELB_OTHER"][:LIMIT]
    return J + e

def load_series(G, ds, f):
    if G.startswith("ELB"):
        x = pd.read_csv(EB / "b0v3" / "render" / "data" / "raw" / f"{f}.csv")["value"].to_numpy(float)
        lab = np.load(EB / "b0v3" / "labels" / f"{f}.npy").astype(bool)
        img = EB / "E" / "VLM4TS" / "results" / f"ELB_{ds}" / f / f"{f}_line_img.npy"
        ref = np.load(EB / "score" / "scores" / f"{f}.npz")["A0"]
    else:
        data = ec_sets.data_dir(RUN, G); an = pd.read_csv(data / "anomalies.csv"); an = dict(zip(an["signal"], an["events"].apply(json.loads)))
        T, iv, lab = gp.labels(data, f, an); x = pd.read_csv(data / f"{f}.csv")["value"].to_numpy(float)
        root = RUN / "VLM4TS" / "results" if ec_sets.GROUPS[G][0] == "dev" else RUN / "e_confirm" / "VLM4TS" / "results"
        img = root / ds / f / f"{f}_line_img.npy"; ref = np.load(ec_sets.vit_score_path(RUN, G, f))["FIXED"]
    return x, lab, img, ref

ARMS = {  # name: (token set, aggregation, overlap exclusion, mask kind)
    "A0_M0": ("A0", "M0", None, None), "A0_APk3_ovl": ("A0", "k3", True, None), "A0_PPM": ("A0", "k3", True, "PH"),
    "A0_RANDk3_ovl": ("A0", "k3", True, "RAND"), "A0_PHWINk3_ovl": ("A0", "k3", True, "PHWIN"), "B7_PPM": ("B7", "k3", True, "PH")}

def stage1():
    import torch, torch.nn.functional as F
    SRC = RUN / "VLM4TS" / "src"; os.chdir(SRC); sys.path.insert(0, str(SRC))
    import models.model_utils as mu, models.clip_vision as cv
    t = (SRC / "models" / "model_utils.py").read_text()
    node = [n for n in ast.parse(t).body if isinstance(n, ast.FunctionDef) and n.name == "harmonic_aggregation"][0]
    seg = ast.get_source_segment(t, node); assert seg.count("torch.isin(idx+1, mask_patch)") == 1
    exec(compile(seg.replace("torch.isin(idx+1, mask_patch)", "torch.isin(idx, mask_patch)").replace("def harmonic_aggregation", "def harmonic_fixed"), "hf", "exec"), mu.__dict__)
    hfix = mu.__dict__["harmonic_fixed"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = cv.CLIP_AD(model_name="ViT-B-16-plus-240", device=dev); model.eval(); cap = {}
    model.model.visual.transformer.resblocks[6].register_forward_hook(lambda m, i, o: cap.__setitem__("b7", o))
    eu = gp.load(SRC / "evaluation" / "evaluation_utils.py", "eu")
    MK = {}
    def masks(kind, P, n, N):
        key = (kind, P, n, N)
        if key in MK: return MK[key]
        col = np.arange(n * n) % n; rng = np.random.default_rng(123); out = {}
        for dj in range(-(N - 1), N):
            if kind == "PH":
                r = np.mod(dj * S + 16 * (col[None, :] - col[:, None]), P); m = (r <= TOL) | (r >= P - TOL)
            elif kind == "PHWIN":
                r = (dj * S) % P; m = np.full((n * n, n * n), (r <= TOL) or (r >= P - TOL))
            else:  # RAND: same number of admissible reference columns per (dj, query column) as PH, random columns
                r = np.mod(dj * S + 16 * (np.arange(n)[None, :] - np.arange(n)[:, None]), P); ph = (r <= TOL) | (r >= P - TOL)
                rc = np.zeros_like(ph)
                for a in range(n): rc[a, rng.choice(n, int(ph[a].sum()), replace=False)] = True
                m = rc[col][:, col]
            out[dj] = torch.from_numpy(np.ascontiguousarray(m)).to(dev)
        MK[key] = out; return out
    def mem(Fs, n, ovl, kind, P):
        Fn = F.normalize(Fs.float(), dim=-1); N = Fs.shape[0]; out = torch.empty(N, n * n, device=dev)
        mk = masks(kind, P, n, N) if (kind and P) else None
        for i in range(N):
            js = [j for j in range(N) if j != i and (not ovl or abs(j - i) > 3)] or [j for j in range(N) if j != i]
            sim = torch.einsum("pd,jqd->jpq", Fn[i], Fn[js])
            if mk is not None:
                s = sim.masked_fill(~torch.stack([mk[j - i] for j in js]), -2.0).max(-1).values
                d = 1 - s; d[s < -1.5] = float("nan")
            else:
                d = 1 - sim.max(-1).values
            valid = (~torch.isnan(d)).sum(0); dd = torch.nan_to_num(d, nan=9.0); kk = min(3, dd.shape[0])
            v = dd.topk(kk, dim=0, largest=False).values; ke = valid.clamp(1, kk)
            o = v.cumsum(0).gather(0, (ke - 1)[None])[0] / ke; o[valid == 0] = float("nan"); out[i] = o
        fill = torch.nanmedian(out) if torch.isfinite(out).any() else torch.tensor(0., device=dev)
        return 0.5 * torch.nan_to_num(out, nan=float(fill))
    def fuse_stitch(ml, mm, mp, Lm, Mm, N):
        hw = (N, 15, 15); l2 = hfix(hw, ml, Lm).to(dev); m2 = hfix(hw, mm, Mm).to(dev); p2 = mp.reshape(hw).to(dev)
        fused = torch.nan_to_num((l2 + m2 + p2) / 3.0, nan=0.0, posinf=0.0, neginf=0.0)
        return mu.stitch_anomaly_maps(F.interpolate(fused.unsqueeze(1), size=(240, 240), mode="bilinear").squeeze(1).cpu().numpy(), 4, 0.25)
    par, info, enc, t0 = {}, {}, 0, time.time()
    for G, ds, f in jobs():
        x, lab, imgp, ref = load_series(G, ds, f); MK.clear()
        if not lab.any(): continue
        imgs = np.load(imgp, mmap_mode="r"); N = imgs.shape[0]; T = len(x); n_al = int((T - W) / S) + 1; P = est_period(x)
        A0, B7 = [], []
        with torch.no_grad():
            for b in range(0, N, 25):
                _, _, P_, _, Lm, Mm = model.encode_image(torch.from_numpy(np.ascontiguousarray(imgs[b:b + 25])).float().to(dev), 16)
                A0.append(P_.squeeze(2)); B7.append(cap["b7"][:, 1:, :].clone())
            enc += N; toks = {"A0": torch.cat(A0), "B7": torch.cat(B7)}; ms = {}
            for tn, Pt in toks.items():
                Lt, Mt, Lm, Mm = cv.multi_scale_aggregation(Pt, 16, model.mask); ms[tn] = (Lt, Mt, Pt, Lm, Mm)
            vec = {}
            for name, (tn, agg, ovl, kind) in ARMS.items():
                Lt, Mt, Pt, Lm, Mm = ms[tn]
                if agg == "M0":
                    sc = [mu.few_shot({f: Lt}, Lt, [f] * N), mu.few_shot({f: Mt}, Mt, [f] * N), mu.few_shot({f: Pt.unsqueeze(2)}, Pt.unsqueeze(2), [f] * N)]
                else:
                    sc = [mem(tk, nn, ovl, kind, P) for tk, nn in ((Lt, 13), (Mt, 14), (Pt, 15))]
                vec[name] = fuse_stitch(sc[0], sc[1], sc[2], Lm, Mm, N)
        par[f] = float(np.max(np.abs(vec["A0_M0"] - ref))) if ref.shape == vec["A0_M0"].shape else float("inf")
        np.savez(SC / f"{G}__{f}.npz", **{k: eu.align_anomaly_vector(v, T, W, S, n_al) for k, v in vec.items()})
        info[f] = {"group": G, "T": T, "windows": int(N), "P": P}
        print(G, f, N, P, f"parity={par[f]:.1e}", f"{time.time() - t0:.0f}s", flush=True)
    rec = {"parity_max": max(par.values()), "n_parity_fail": int(sum(v > 1e-4 for v in par.values())), "encodes": enc,
           "wall_s": round(time.time() - t0, 1), "info": info}
    (OUT / "stage1.json").write_text(json.dumps(rec, indent=1)); return rec

def r_(v): return rankdata(v, method="average") / len(v)

def one(job):
    from TSB_AD.utils.slidingWindows import find_length_rank
    from TSB_AD.evaluation.metrics import generate_curve
    G, ds, f = job
    p = SC / f"{G}__{f}.npz"
    if not p.exists(): return None
    x, lab, _, _ = load_series(G, ds, f); z = dict(np.load(p))
    if G.startswith("ELB"):
        from sklearn.preprocessing import MinMaxScaler
        from TSB_AD.model_wrapper import run_Unsupervise_AD
        from TSB_AD.HP_list import Optimal_Uni_algo_HP_dict as HP
        xs = MinMaxScaler().fit_transform(x.reshape(-1, 1)); D = np.concatenate([[0.0], np.abs(np.diff(xs[:, 0]))])
        try: Pl = np.asarray(run_Unsupervise_AD("POLY", xs, **HP["POLY"]), float).ravel()
        except Exception: Pl = None
    else:
        b = np.load(RUN / "e_confirm" / "out" / "baselines" / G / f"{f}.npz"); D = b["DIFF"]; Pl = b["POLY"]
    sig = dict(z); sig["DIFF"] = D
    for k in ("A0_M0", "A0_APk3_ovl", "A0_PPM", "B7_PPM"): sig[k + "|HMAX"] = np.maximum(r_(z[k]), r_(D))
    if Pl is not None and len(Pl) == len(x): sig["POLY"] = Pl; sig["NV_max"] = np.maximum(r_(Pl), r_(D))
    win = int(find_length_rank(x.reshape(-1, 1), rank=1))
    row = {"group": G, "dataset": ds, "series": f, "T": len(x), "cluster": (f.split("_ch")[0] if G == "ELB_SMD" else f)}
    for k, s in sig.items():
        row[f"VUS|{k}"] = float(generate_curve(lab.astype(int), np.nan_to_num(np.asarray(s, float)), win, "opt", 250)[7])
    return row

def boot(df, col, rng):
    g = df.groupby("cluster")[col].mean().to_numpy()
    b = np.array([g[rng.integers(0, len(g), len(g))].mean() for _ in range(NB)])
    return [round(float(np.percentile(b, 2.5)), 4), round(float(np.percentile(b, 97.5)), 4)]

def stage2():
    from multiprocessing import Pool
    with Pool(18) as p: rows = [x for x in p.map(one, jobs(), chunksize=1) if x is not None]
    df = pd.DataFrame(rows); df.round(5).to_csv(OUT / "ppm_A_per_series.csv", index=False)
    arms = [c[4:] for c in df.columns if c.startswith("VUS|")]
    R = {"n": {g: int((df.group == g).sum()) for g in GROUPS},
         "group_mean_VUS": {g: {a: round(float(df.loc[df.group == g, f"VUS|{a}"].mean()), 4) for a in arms} for g in GROUPS},
         "group_mean_dVUS_vs_A0": {a: {g: round(float((df.loc[df.group == g, f"VUS|{a}"] - df.loc[df.group == g, "VUS|A0_M0"]).mean()), 4) for g in GROUPS} for a in arms}}
    PRIMARY = ["A0_PPM", "A0_PPM|HMAX"]
    R["admissible_primary"] = [a for a in PRIMARY if all(R["group_mean_dVUS_vs_A0"][a][g] >= -0.02 for g in GROUPS)]
    R["admissible_all_arms"] = [a for a in arms if all(R["group_mean_dVUS_vs_A0"][a][g] >= -0.02 for g in GROUPS)]
    R["worst_group_dVUS"] = {a: min(R["group_mean_dVUS_vs_A0"][a].values()) for a in arms}
    rng = np.random.default_rng(SEED); C = {}
    pairs = [("A0_PPM", "A0_M0"), ("A0_PPM|HMAX", "A0_M0"), ("A0_PPM", "A0_APk3_ovl"), ("A0_PPM", "A0_RANDk3_ovl"),
             ("A0_PPM", "A0_PHWINk3_ovl"), ("A0_PPM|HMAX", "A0_M0|HMAX"), ("A0_PPM|HMAX", "A0_APk3_ovl|HMAX"),
             ("A0_PPM|HMAX", "NV_max"), ("A0_PPM|HMAX", "DIFF"), ("B7_PPM", "A0_PPM")]
    for g in GROUPS:
        d = df[df.group == g].copy()
        for a, b in pairs:
            if f"VUS|{a}" in d and f"VUS|{b}" in d:
                d["_d"] = d[f"VUS|{a}"] - d[f"VUS|{b}"]
                C[f"{a} - {b} | {g}"] = {"mean": round(float(d["_d"].mean()), 4), "ci95": boot(d, "_d", rng),
                                         "pos": int((d["_d"] > 0).sum()), "neg": int((d["_d"] < 0).sum())}
    R["contrasts"] = C
    R["router_oracle"] = {g: max(("A0_M0", "DIFF", "POLY"), key=lambda c: R["group_mean_VUS"][g].get(c, -1)) for g in GROUPS}
    lab = "PPM_HMAX_NONINFERIOR_ALL_GROUPS" if "A0_PPM|HMAX" in R["admissible_primary"] else \
          "PPM_NONINFERIOR_ALL_GROUPS_VISION_ONLY" if "A0_PPM" in R["admissible_primary"] else "NO_PRIMARY_NONINFERIOR"
    R["label"] = lab
    (OUT / "ppm_A_result.json").write_text(json.dumps(R, indent=1)); print("LABEL", lab, "admissible", R["admissible_primary"])

if __name__ == "__main__":
    rec = stage1(); print("PARITY", rec["parity_max"], rec["n_parity_fail"])
    if rec["n_parity_fail"]: print("PARITY_FAIL"); sys.exit(7)
    stage2()
