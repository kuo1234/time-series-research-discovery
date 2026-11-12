"""Exploratory real-data test on READ dev groups A3 + NABDEV only (EC_GROUPS forced). No raw values leave kuo.
Stage 1 (GPU): encode cached upstream line images once; tokens A0 (upstream final) and B7 (resblocks[6]).
  Memory arms (all fed through the SAME upstream harmonic_fixed / fuse / bilinear / stitch / align):
   M0 (upstream few_shot; parity vs stored FIXED), APmed_self, APk3_ovl, PHk3_ovl (patch-level phase), PHk3_self,
   RANDk3_ovl (cardinality-matched random columns), PHWINk3_ovl (window-level phase).
  Post: raw | ASH (residual-guided adaptive sharpening, fixed a priori params) | SUM (rz+rz, E-HYB-style reference).
Stage 2 (CPU pool): AP and VUS-PR (TSB-AD generate_curve 'opt' 250, win=find_length_rank) per series.
Usage: python ash_real.py <RUN> <OUT> [limit]"""
import os, sys, json, pathlib, time, ast
os.environ["EC_GROUPS"] = "A3,NABDEV"; os.environ.setdefault("HF_HUB_OFFLINE", "1")
if len(sys.argv) > 3: os.environ["EC_LIMIT"] = sys.argv[3]
import numpy as np, pandas as pd
RUN = pathlib.Path(sys.argv[1]).resolve(); OUT = pathlib.Path(sys.argv[2]).resolve(); OUT.mkdir(parents=True, exist_ok=True)
SC = RUN / "ash_20261105" / ("scores_smoke" if len(sys.argv) > 3 else "scores"); SC.mkdir(parents=True, exist_ok=True)   # stays on kuo
SRC = RUN / "VLM4TS" / "src"; SCR = RUN / "e_confirm_scripts"
sys.path.insert(0, str(SCR)); import ec_sets, g1_pilot_metrics as gp
from scipy.signal import detrend
from scipy.ndimage import maximum_filter1d, uniform_filter1d, median_filter
W, S = 240, 60

def resid_z(x):
    y = detrend(x); yp = np.pad(y, 4, mode="edge")
    nb = np.stack([yp[4+o:4+o+len(y)] for o in (-4, -3, -2, -1, 1, 2, 3, 4)])
    r = y - np.median(nb, 0); return r / (np.median(np.abs(r - np.median(r))) * 1.4826 + 1e-9)
def rz(s):
    return (s - np.median(s)) / (np.median(np.abs(s - np.median(s))) * 1.4826 + 1e-9)
def ash(V, r, g=2, h=16, p0=5., p1=10.):
    V = V - V.min(); lm = maximum_filter1d(r, 2*h+1); md = median_filter(r, 2*h+1, mode="nearest") + 1e-9
    beta = np.clip((lm/md - p0) / (p1 - p0), 0, 1)
    w = (r / (lm + 1e-9))**g; w = w / (uniform_filter1d(w, 2*h+1) + 1e-9)
    return V * ((1 - beta) + beta * w)
def est_period(x, lo=16):
    hi = min(len(x)//3, 1000); y = detrend(x); y = y - y.mean()
    ac = np.correlate(y, y, "full")[len(y)-1:]; ac = ac / (ac[0] + 1e-12); a = ac[lo:hi]
    pk = [l for l in range(1, len(a)-1) if a[l] > a[l-1] and a[l] >= a[l+1] and a[l] > 0.2]
    return int(lo + max(pk, key=lambda l: a[l])) if pk else None

def stage1():
    import torch, torch.nn.functional as F
    os.chdir(SRC); sys.path.insert(0, str(SRC))
    import models.model_utils as mu, models.clip_vision as cv
    _t = (SRC / "models" / "model_utils.py").read_text()
    _n = [n for n in ast.parse(_t).body if isinstance(n, ast.FunctionDef) and n.name == "harmonic_aggregation"][0]
    _s = ast.get_source_segment(_t, _n); assert _s.count("torch.isin(idx+1, mask_patch)") == 1
    exec(compile(_s.replace("torch.isin(idx+1, mask_patch)", "torch.isin(idx, mask_patch)").replace("def harmonic_aggregation", "def harmonic_fixed"), "hf", "exec"), mu.__dict__)
    hfix = mu.__dict__["harmonic_fixed"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = cv.CLIP_AD(model_name="ViT-B-16-plus-240", device=dev); model.eval()
    cap = {}
    model.model.visual.transformer.resblocks[6].register_forward_hook(lambda m, i, o: cap.__setitem__("b7", o))
    MASKC = {}
    def masks(kind, P, n, N, tol=2):
        key = (kind, P, n, N)
        if key in MASKC: return MASKC[key]
        a = np.arange(n*n) % n; A = a[:, None]; B = a[None, :]; out = {}
        rng = np.random.default_rng(123)
        for dj in range(-(N-1), N):
            if kind == "PH":
                r = np.mod(dj*S + 16*(B - A), P); m = (r <= tol) | (r >= P - tol)
            elif kind == "PHWIN":
                r = (dj*S) % P; m = np.full((n*n, n*n), (r <= tol) or (r >= P - tol))
            else:   # RAND: per (dj, query column) same NUMBER of reference columns as PH, random columns
                r = np.mod(dj*S + 16*(np.arange(n)[None, :] - np.arange(n)[:, None]), P); ph = (r <= tol) | (r >= P - tol)
                rc = np.zeros_like(ph)
                for ca in range(n): rc[ca, rng.choice(n, int(ph[ca].sum()), replace=False)] = True
                m = rc[a][:, a]
            out[dj] = torch.from_numpy(np.ascontiguousarray(m)).to(dev)
        MASKC[key] = out; return out
    def mem(Fs, n, agg, ovl, kind=None, P=None):
        Fn = F.normalize(Fs.float(), dim=-1); N = Fs.shape[0]; out = torch.empty(N, n*n, device=dev)
        mk = masks(kind, P, n, N) if kind else None
        for i in range(N):
            js = [j for j in range(N) if j != i and (not ovl or abs(j - i) > 3)]
            if not js: js = [j for j in range(N) if j != i]
            sim = torch.einsum("pd,jqd->jpq", Fn[i], Fn[js])
            if mk is not None:
                m = torch.stack([mk[j - i] for j in js]); s = sim.masked_fill(~m, -2.0).max(-1).values
                d = 1 - s; d[s < -1.5] = float("nan")
            else:
                d = 1 - sim.max(-1).values
            if agg == "med":
                o = torch.nanmedian(d, 0).values
            else:
                valid = (~torch.isnan(d)).sum(0); dd = torch.nan_to_num(d, nan=9.0)
                kk = min(3, dd.shape[0]); v = dd.topk(kk, dim=0, largest=False).values
                ke = valid.clamp(1, kk); o = v.cumsum(0).gather(0, (ke - 1)[None])[0] / ke; o[valid == 0] = float("nan")
            out[i] = o
        fill = torch.nanmedian(out) if torch.isfinite(out).any() else torch.tensor(0., device=dev)
        return 0.5 * torch.nan_to_num(out, nan=float(fill))
    def fuse_stitch(ml, mm, mp, Lm, Mm, N):
        hw = (N, 15, 15)
        l2 = hfix(hw, ml, Lm).to(dev); m2 = hfix(hw, mm, Mm).to(dev); p2 = mp.reshape(hw).to(dev)
        fused = torch.nan_to_num((l2 + m2 + p2) / 3.0, nan=0.0, posinf=0.0, neginf=0.0)
        maps = F.interpolate(fused.unsqueeze(1), size=(240, 240), mode="bilinear").squeeze(1).cpu().numpy()
        return mu.stitch_anomaly_maps(maps, 4, 0.25)
    eu = gp.load(RUN / "VLM4TS" / "src" / "evaluation" / "evaluation_utils.py", "eu")
    parity = {}; info = {}; t0 = time.time(); enc = 0
    arms = {"APmed_self": ("med", False, None), "APk3_ovl": ("k3", True, None), "PHk3_ovl": ("k3", True, "PH"),
            "PHk3_self": ("k3", False, "PH"), "RANDk3_ovl": ("k3", True, "RAND"), "PHWINk3_ovl": ("k3", True, "PHWIN")}
    for G in ec_sets.GROUPS:
        data = ec_sets.data_dir(RUN, G)
        for ds, f in ec_sets.members(RUN, G):
            imgs = np.load(RUN / "VLM4TS" / "results" / ds / f / f"{f}_line_img.npy", mmap_mode="r"); N = imgs.shape[0]
            x = pd.read_csv(data / f"{f}.csv")["value"].to_numpy(float); T = len(x); n_al = int((T - W) / S) + 1
            A0, B7 = [], []
            with torch.no_grad():
                for b in range(0, N, 25):
                    xb = torch.from_numpy(np.ascontiguousarray(imgs[b:b+25])).float().to(dev)
                    _, _, P_, _, Lm, Mm = model.encode_image(xb, 16)
                    A0.append(P_.squeeze(2)); B7.append(cap["b7"][:, 1:, :].clone())
                enc += N
                toks = {"A0": torch.cat(A0), "B7": torch.cat(B7)}
                P = est_period(x); vec = {}
                for tn, Pt in toks.items():
                    Lt, Mt, Lm, Mm = cv.multi_scale_aggregation(Pt, 16, model.mask)
                    ml = mu.few_shot({f: Lt}, Lt, [f]*N); mm = mu.few_shot({f: Mt}, Mt, [f]*N)
                    mp = mu.few_shot({f: Pt.unsqueeze(2)}, Pt.unsqueeze(2), [f]*N)
                    vec[f"{tn}_M0"] = fuse_stitch(ml, mm, mp, Lm, Mm, N)
                    for an_, (agg, ovl, kind) in arms.items():
                        kd = kind if P else None
                        sc = [mem(t, nn, agg, ovl, kd, P) for t, nn in ((Lt, 13), (Mt, 14), (Pt, 15))]
                        vec[f"{tn}_{an_}"] = fuse_stitch(sc[0], sc[1], sc[2], Lm, Mm, N)
            ref = np.load(ec_sets.vit_score_path(RUN, G, f))["FIXED"]
            parity[f] = float(np.max(np.abs(vec["A0_M0"] - ref))) if ref.shape == vec["A0_M0"].shape else float("inf")
            al = {k: eu.align_anomaly_vector(v, T, W, S, n_al) for k, v in vec.items()}
            np.savez(SC / f"{G}__{f}.npz", **al)
            info[f] = {"group": G, "T": T, "windows": int(N), "P": P}
            print(G, f, N, P, f"parity={parity[f]:.2e}", f"{time.time()-t0:.0f}s", flush=True)
    (OUT / "stage1.json").write_text(json.dumps({"parity_max": max(parity.values()), "parity": parity, "info": info,
                                                 "encodes": enc, "wall_s": round(time.time()-t0, 1)}, indent=1))
    return max(parity.values())

def one(args):
    G, ds, f = args
    from TSB_AD.utils.slidingWindows import find_length_rank
    from TSB_AD.evaluation.metrics import generate_curve
    from sklearn.metrics import average_precision_score as AP
    data = ec_sets.data_dir(RUN, G)
    an = pd.read_csv(data / "anomalies.csv"); an = dict(zip(an["signal"], an["events"].apply(json.loads)))
    T, iv, lab = gp.labels(data, f, an)
    x = pd.read_csv(data / f"{f}.csv")["value"].to_numpy(float); win = int(find_length_rank(x.reshape(-1, 1), rank=1))
    z = dict(np.load(SC / f"{G}__{f}.npz")); r = np.abs(resid_z(x))
    bl = np.load(RUN / "e_confirm" / "out" / "baselines" / G / f"{f}.npz")
    sig = {"RESZ": r, "DIFF": bl["DIFF"], "POLY": bl["POLY"]}
    ra = lambda s: pd.Series(s).rank(pct=True).to_numpy()
    sig["HMAX_A0_DIFF"] = np.maximum(ra(z["A0_M0"]), ra(bl["DIFF"]))
    for k, v in z.items():
        sig[k] = v; sig[k + "|ASH"] = ash(v, r); sig[k + "|SUM"] = rz(v) + rz(r)
    row = {"group": G, "series": f, "T": T, "events": len(iv), "win": win}
    if not lab.any(): return row
    for k, s in sig.items():
        s = np.nan_to_num(np.asarray(s, float))
        row[f"AP|{k}"] = float(AP(lab, s)); row[f"VUS|{k}"] = float(generate_curve(lab.astype(int), s, win, "opt", 250)[7])
    return row

def boot(d, seed=20261105, nb=2000):
    d = np.asarray(d, float); d = d[~np.isnan(d)]; rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), size=(nb, len(d)))].mean(1)
    return {"mean": round(float(d.mean()), 4), "ci95": [round(float(np.quantile(m, .025)), 4), round(float(np.quantile(m, .975)), 4)],
            "n": int(len(d)), "pos": int((d > 0).sum()), "neg": int((d < 0).sum())}

def stage2():
    from multiprocessing import Pool
    jobs = [(G, ds, f) for G in ec_sets.GROUPS for ds, f in ec_sets.members(RUN, G)]
    with Pool(18) as p: rows = p.map(one, jobs, chunksize=1)
    Pd = pd.DataFrame(rows); Pd.round(5).to_csv(OUT / "per_series.csv", index=False)
    C = [("B7_M0", "A0_M0"), ("A0_APk3_ovl", "A0_M0"), ("B7_APk3_ovl", "A0_M0"), ("B7_PHk3_ovl", "A0_M0"),
         ("B7_PHk3_ovl", "B7_APk3_ovl"), ("B7_PHk3_ovl", "B7_RANDk3_ovl"), ("B7_PHk3_ovl", "B7_PHWINk3_ovl"),
         ("A0_PHk3_ovl", "A0_APk3_ovl"), ("A0_M0|ASH", "A0_M0"), ("B7_APk3_ovl|ASH", "A0_M0"), ("B7_PHk3_ovl|ASH", "A0_M0"),
         ("B7_APk3_ovl|ASH", "B7_APk3_ovl"), ("B7_PHk3_ovl|ASH", "B7_PHk3_ovl"), ("A0_M0|SUM", "A0_M0"), ("HMAX_A0_DIFF", "A0_M0"),
         ("B7_PHk3_ovl|ASH", "HMAX_A0_DIFF"), ("B7_APk3_ovl|ASH", "HMAX_A0_DIFF"), ("DIFF", "A0_M0"), ("POLY", "A0_M0")]
    summ = {}
    for G in ec_sets.GROUPS:
        q = Pd[(Pd.group == G) & Pd["VUS|A0_M0"].notna()]
        s = {"n": int(len(q)), "VUS": {c[4:]: round(float(q[c].mean()), 4) for c in q.columns if c.startswith("VUS|")},
             "AP": {c[3:]: round(float(q[c].mean()), 4) for c in q.columns if c.startswith("AP|")}}
        s["contrasts_VUS"] = {f"{a} - {b}": boot(q[f"VUS|{a}"] - q[f"VUS|{b}"]) for a, b in C}
        s["contrasts_AP"] = {f"{a} - {b}": boot(q[f"AP|{a}"] - q[f"AP|{b}"]) for a, b in C}
        summ[G] = s
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1)); print("STAGE2 done")

if __name__ == "__main__":
    pm = stage1(); print("PARITY_MAX", pm)
    if pm > 1e-4: print("PARITY_FAIL"); sys.exit(7)
    stage2()
