"""PPM TELCO single confirmatory run (PPM_TELCO_PRERUN.md). Frozen PPM, unchanged from Stage A (ppm_stageA.py @ 1181160):
TOL=2, k=3, |i-j|>3, ACF period rule lo=16. Upstream VLM4TS@0be0fc5 functions downstream of the memory.
Stage 1 (labels NOT read): encode upstream line images of the official TEST split. Score the vision arms and the
raw-value kNN/phase arms, then align. Stage 2 (labels read here for the first time): VUS-PR / AP, contrasts, labels.
Usage: python telco_confirm.py <RUN> <OUT> <labels_test.csv or ->"""
import os, sys, json, pathlib, time, ast, itertools
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np, pandas as pd
from scipy.signal import detrend
from scipy.stats import rankdata
RUN = pathlib.Path(sys.argv[1]).resolve(); OUT = pathlib.Path(sys.argv[2]).resolve(); OUT.mkdir(parents=True, exist_ok=True)
LAB = sys.argv[3] if len(sys.argv) > 3 else "-"
T0 = RUN / "telco_20261106"; E = T0 / "E" / "VLM4TS"; SC = T0 / "scores"; SC.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(RUN / "e_confirm_scripts")); import g1_pilot_metrics as gp
W, S, TOL, SEED, NB, CAP = 240, 60, 2, 20261106, 10000, 6000
NAMES = [f"TELCO_TS{k}" for k in range(1, 13)]

def est_period(x, lo=16):                       # frozen from ppm_stageA.py
    hi = min(len(x) // 3, 1000); y = detrend(x); y = y - y.mean()
    ac = np.correlate(y, y, "full")[len(y) - 1:]; ac = ac / (ac[0] + 1e-12); a = ac[lo:hi]
    pk = [l for l in range(1, len(a) - 1) if a[l] > a[l - 1] and a[l] >= a[l + 1] and a[l] > 0.2]
    return int(lo + max(pk, key=lambda l: a[l])) if pk else None

def values(f): return pd.read_csv(E / "data" / "raw" / f"{f}.csv")["value"].to_numpy(float)

def stage1():
    import torch, torch.nn.functional as F
    SRC = E / "src"; os.chdir(SRC); sys.path.insert(0, str(SRC))
    import models.model_utils as mu, models.clip_vision as cv
    t = (SRC / "models" / "model_utils.py").read_text()
    node = [n for n in ast.parse(t).body if isinstance(n, ast.FunctionDef) and n.name == "harmonic_aggregation"][0]
    seg = ast.get_source_segment(t, node); assert seg.count("torch.isin(idx+1, mask_patch)") == 1
    exec(compile(seg.replace("torch.isin(idx+1, mask_patch)", "torch.isin(idx, mask_patch)").replace("def harmonic_aggregation", "def harmonic_fixed"), "hf", "exec"), mu.__dict__)
    hfix = mu.__dict__["harmonic_fixed"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = cv.CLIP_AD(model_name="ViT-B-16-plus-240", device=dev); model.eval()
    eu = gp.load(SRC / "evaluation" / "evaluation_utils.py", "eu")
    MK = {}
    def masks(kind, P, n, N):                   # identical to ppm_stageA.py
        key = (kind, P, n, N)
        if key in MK: return MK[key]
        col = np.arange(n * n) % n; rng = np.random.default_rng(123); out = {}
        for dj in range(-(N - 1), N):
            if kind == "PH":
                r = np.mod(dj * S + 16 * (col[None, :] - col[:, None]), P); m = (r <= TOL) | (r >= P - TOL)
            elif kind == "PHWIN":
                r = (dj * S) % P; m = np.full((n * n, n * n), (r <= TOL) or (r >= P - TOL))
            else:
                r = np.mod(dj * S + 16 * (np.arange(n)[None, :] - np.arange(n)[:, None]), P); ph = (r <= TOL) | (r >= P - TOL)
                rc = np.zeros_like(ph)
                for a in range(n): rc[a, rng.choice(n, int(ph[a].sum()), replace=False)] = True
                m = rc[col][:, col]
            out[dj] = torch.from_numpy(np.ascontiguousarray(m)).to(dev)
        MK[key] = out; return out
    def kagg(d):
        valid = (~torch.isnan(d)).sum(0); dd = torch.nan_to_num(d, nan=9.0); kk = min(3, dd.shape[0])
        v = dd.topk(kk, dim=0, largest=False).values; ke = valid.clamp(1, kk)
        o = v.cumsum(0).gather(0, (ke - 1)[None])[0] / ke; o[valid == 0] = float("nan"); return o
    def mem(Fs, n, kind, P):                    # identical to ppm_stageA.py (k3, |i-j|>3)
        Fn = F.normalize(Fs.float(), dim=-1); N = Fs.shape[0]; out = torch.empty(N, n * n, device=dev)
        mk = masks(kind, P, n, N) if (kind and P) else None
        for i in range(N):
            js = [j for j in range(N) if j != i and abs(j - i) > 3] or [j for j in range(N) if j != i]
            sim = torch.einsum("pd,jqd->jpq", Fn[i], Fn[js])
            if mk is not None:
                s = sim.masked_fill(~torch.stack([mk[j - i] for j in js]), -2.0).max(-1).values; d = 1 - s; d[s < -1.5] = float("nan")
            else:
                d = 1 - sim.max(-1).values
            out[i] = kagg(d)
        fill = torch.nanmedian(out) if torch.isfinite(out).any() else torch.tensor(0., device=dev)
        return 0.5 * torch.nan_to_num(out, nan=float(fill))
    def fuse_stitch(ml, mm, mp, Lm, Mm, N):
        hw = (N, 15, 15); l2 = hfix(hw, ml, Lm).to(dev); m2 = hfix(hw, mm, Mm).to(dev); p2 = mp.reshape(hw).to(dev)
        fused = torch.nan_to_num((l2 + m2 + p2) / 3.0, nan=0.0, posinf=0.0, neginf=0.0)
        return mu.stitch_anomaly_maps(F.interpolate(fused.unsqueeze(1), size=(240, 240), mode="bilinear").squeeze(1).cpu().numpy(), 4, 0.25)
    # ---- raw-value numerical comparator: same memory rule on raw segments of the renderer-standardised series ----
    def raw_mem(xs, N, n, k, kind, P):
        idx = np.arange(N)[:, None] * S + 16 * np.arange(n)[None, :]                     # (N, n) segment starts
        seg = torch.from_numpy(np.stack([xs[idx + o] for o in range(k)], -1)).float().to(dev)   # (N, n, k)
        col = np.arange(n); out = torch.empty(N, n, device=dev)
        for i in range(N):
            js = [j for j in range(N) if j != i and abs(j - i) > 3] or [j for j in range(N) if j != i]
            d = torch.cdist(seg[i][None].expand(len(js), -1, -1), seg[js]) / np.sqrt(k)   # (J, n, n)
            if kind and P:
                m = np.stack([((np.mod((j - i) * S + 16 * (col[None, :] - col[:, None]), P) <= TOL) |
                               (np.mod((j - i) * S + 16 * (col[None, :] - col[:, None]), P) >= P - TOL)) for j in js])
                d = d.masked_fill(~torch.from_numpy(m).to(dev), float("inf"))
            dm = d.min(-1).values; dm[torch.isinf(dm)] = float("nan"); out[i] = kagg(dm)
        fill = torch.nanmedian(out) if torch.isfinite(out).any() else torch.tensor(0., device=dev)
        return torch.nan_to_num(out, nan=float(fill)).cpu().numpy()
    def raw_arm(xs, N, kind, P):
        cols = []
        for k, n in ((16, 15), (32, 14), (48, 13)):
            s = raw_mem(xs, N, n, k, kind, P); span = k // 16
            if span == 1: cols.append(s); continue
            inv = np.zeros((N, 15)); cnt = np.zeros(15)
            for b in range(n):
                for a in range(b, b + span): inv[:, a] += 1 / (s[:, b] + 1e-8); cnt[a] += 1
            cols.append(cnt / inv)
        c15 = np.mean(cols, 0); centers = 8 + 16 * np.arange(15)
        maps = np.stack([np.interp(np.arange(240), centers, c) for c in c15])            # (N, 240)
        T_ = S * (N - 1) + W; acc = np.zeros(T_); cnt = np.zeros(T_)
        for i in range(N): acc[i * S:i * S + W] += maps[i]; cnt[i * S:i * S + W] += 1
        return acc / np.maximum(cnt, 1)
    info, enc, t0 = {}, 0, time.time()
    for f in NAMES:
        img = E / "results" / "TELCO" / f / f"{f}_line_img.npy"
        if not img.exists(): continue
        x = values(f); T = len(x); N = int((T - W) / S) + 1; P = est_period(x); imgs = np.load(img, mmap_mode="r")
        assert imgs.shape[0] == N, (f, imgs.shape, N)
        enc += N; assert enc <= CAP, "COMPUTE_CAP"
        y = detrend(x); xs = (y - y.min()) / (y.max() - y.min() + 1e-12)                  # upstream standardisation
        with torch.no_grad():
            Ps, Ls, Ms = [], [], []
            for b in range(0, N, 25):
                L_, M_, P_, _, Lm, Mm = model.encode_image(torch.from_numpy(np.ascontiguousarray(imgs[b:b + 25])).float().to(dev), 16)
                Ps.append(P_.squeeze(2))
            Pt = torch.cat(Ps); Lt, Mt, Lm, Mm = cv.multi_scale_aggregation(Pt, 16, model.mask); vec = {}
            vec["A0_M0"] = fuse_stitch(mu.few_shot({f: Lt}, Lt, [f] * N), mu.few_shot({f: Mt}, Mt, [f] * N),
                                       mu.few_shot({f: Pt.unsqueeze(2)}, Pt.unsqueeze(2), [f] * N), Lm, Mm, N)
            for name, kind in (("A0_APk3_ovl", None), ("A0_PPM", "PH"), ("A0_RANDk3_ovl", "RAND"), ("A0_PHWINk3_ovl", "PHWIN")):
                sc = [mem(tk, nn, kind, P) for tk, nn in ((Lt, 13), (Mt, 14), (Pt, 15))]; vec[name] = fuse_stitch(sc[0], sc[1], sc[2], Lm, Mm, N)
            vec["RAW_APk3_ovl"] = raw_arm(xs, N, None, P); vec["RAW_PPM"] = raw_arm(xs, N, "PH", P)
        np.savez(SC / f"{f}.npz", **{k: eu.align_anomaly_vector(v, T, W, S, N) for k, v in vec.items()})
        info[f] = {"T": T, "windows": N, "P": P}; print(f, N, P, f"{time.time() - t0:.0f}s", flush=True)
        MK.clear()
    rec = {"encodes": enc, "wall_s": round(time.time() - t0, 1), "info": info}; (OUT / "stage1.json").write_text(json.dumps(rec, indent=1)); return rec

def r_(v): return rankdata(v, method="average") / len(v)

def load_labels(path):
    L = pd.read_csv(path); te = pd.read_csv(RUN / "telco_20261106" / "inputs" / "TELCO_data_test.csv")
    assert len(L) == len(te), "LABEL_LENGTH_MISMATCH"
    tc = [c for c in L.columns if c.lower() in ("time", "timestamp")]
    if tc: assert (pd.to_datetime(L[tc[0]]).values == pd.to_datetime(te["time"]).values).all(), "LABEL_TIME_MISMATCH"
    out = {}
    for k in range(1, 13):
        c = [cc for cc in L.columns if cc.strip().upper() == f"TS{k}"]; assert len(c) == 1, f"LABEL_COLUMN_TS{k}"
        out[f"TELCO_TS{k}"] = (pd.to_numeric(L[c[0]], errors="coerce").fillna(0).to_numpy() > 0)
    return out

def one(args):
    f, lab = args
    from TSB_AD.utils.slidingWindows import find_length_rank
    from TSB_AD.evaluation.metrics import generate_curve
    from TSB_AD.model_wrapper import run_Unsupervise_AD
    from TSB_AD.HP_list import Optimal_Uni_algo_HP_dict as HP
    from sklearn.preprocessing import MinMaxScaler
    from sklearn.metrics import average_precision_score as AP
    x = values(f); z = dict(np.load(SC / f"{f}.npz")); win = int(find_length_rank(x.reshape(-1, 1), rank=1))
    xs = MinMaxScaler().fit_transform(x.reshape(-1, 1)); sig = dict(z); sig["DIFF"] = np.concatenate([[0.0], np.abs(np.diff(xs[:, 0]))])
    for m, name in (("POLY", "POLY"), ("MP", "MatrixProfile")):
        try:
            v = np.asarray(run_Unsupervise_AD(name, xs, **HP[name]), float).ravel()
            if len(v) == len(x): sig[m] = v
        except Exception as e: print("BASELINE_FAIL", f, m, repr(e)[:80])
    row = {"series": f, "T": len(x), "label_points": int(lab.sum()), "events": int(np.sum(np.diff(np.r_[0, lab.astype(int)]) == 1)), "win": win}
    if not lab.any(): return row
    for k, s in sig.items():
        s = np.nan_to_num(np.asarray(s, float))
        row[f"VUS|{k}"] = float(generate_curve(lab.astype(int), s, win, "opt", 250)[7]); row[f"AP|{k}"] = float(AP(lab, s))
    return row

def boot(d):
    d = np.asarray(d, float); rng = np.random.default_rng(SEED); m = d[rng.integers(0, len(d), (NB, len(d)))].mean(1)
    sf = np.array([np.mean(d * np.array(sg)) for sg in itertools.product((1, -1), repeat=len(d))])     # exact sign-flip
    return {"mean": round(float(d.mean()), 4), "ci95": [round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)],
            "n": int(len(d)), "pos": int((d > 0).sum()), "neg": int((d < 0).sum()),
            "signflip_p_two_sided": round(float((np.abs(sf) >= abs(d.mean()) - 1e-12).mean()), 4)}

def label_of(b, pos, neg, inc_pos, inc_neg):
    lo, hi = b["ci95"]
    return pos if lo > 0 else neg if hi < 0 else (inc_pos if b["mean"] > 0 else inc_neg)

def stage2():
    from multiprocessing import Pool
    labs = load_labels(LAB)
    with Pool(12) as p: rows = p.map(one, [(f, labs[f]) for f in NAMES if (SC / f"{f}.npz").exists()])
    df = pd.DataFrame(rows); df.round(5).to_csv(OUT / "telco_per_series.csv", index=False)
    q = df[df.label_points > 0]; arms = [c[4:] for c in q.columns if c.startswith("VUS|")]
    R = {"n_series": int(len(df)), "n_eligible_with_test_events": int(len(q)), "events_total": int(df.events.sum()),
         "mean_VUS": {a: round(float(q[f"VUS|{a}"].mean()), 4) for a in arms}, "mean_AP": {a: round(float(q[f"AP|{a}"].mean()), 4) for a in arms}}
    pairs = [("A0_PPM", "A0_APk3_ovl"), ("A0_PPM", "A0_M0"), ("A0_APk3_ovl", "A0_M0"), ("A0_PPM", "A0_RANDk3_ovl"), ("A0_PPM", "A0_PHWINk3_ovl"),
             ("A0_PPM", "RAW_PPM"), ("RAW_PPM", "RAW_APk3_ovl"), ("A0_APk3_ovl", "RAW_APk3_ovl"), ("A0_PPM", "MP"), ("A0_PPM", "POLY"), ("A0_PPM", "DIFF")]
    R["contrasts_VUS"] = {f"{a} - {b}": boot(q[f"VUS|{a}"] - q[f"VUS|{b}"]) for a, b in pairs if f"VUS|{b}" in q}
    R["contrasts_AP"] = {f"{a} - {b}": boot(q[f"AP|{a}"] - q[f"AP|{b}"]) for a, b in pairs if f"AP|{b}" in q}
    c = R["contrasts_VUS"]
    R["label_primary"] = label_of(c["A0_PPM - A0_APk3_ovl"], "PPM_INCREMENT_SUPPORTED_TELCO", "PPM_INCREMENT_HARM_TELCO",
                                  "PPM_INCREMENT_POSITIVE_INCONCLUSIVE", "PPM_INCREMENT_NOT_SUPPORTED")
    R["label_vision_vs_raw"] = label_of(c["A0_PPM - RAW_PPM"], "VISION_ADDS_BEYOND_RAW_PHASE", "RAW_PHASE_BETTER", "VISION_VS_RAW_INCONCLUSIVE_POS", "VISION_VS_RAW_INCONCLUSIVE_NEG")
    R["label_phase_vs_random"] = label_of(c["A0_PPM - A0_RANDk3_ovl"], "PHASE_SPECIFIC_SUPPORTED", "PHASE_WORSE_THAN_RANDOM", "PHASE_SPECIFIC_INCONCLUSIVE_POS", "PHASE_SPECIFIC_INCONCLUSIVE_NEG")
    R["label_vs_upstream"] = label_of(c["A0_PPM - A0_M0"], "PPM_BEATS_UPSTREAM", "PPM_BELOW_UPSTREAM", "PPM_VS_UPSTREAM_INCONCLUSIVE_POS", "PPM_VS_UPSTREAM_INCONCLUSIVE_NEG")
    (OUT / "telco_result.json").write_text(json.dumps(R, indent=1)); print(json.dumps({k: v for k, v in R.items() if k.startswith("label")}))

if __name__ == "__main__":
    if LAB == "-": stage1()
    else:
        if not (OUT / "stage1.json").exists(): stage1()
        stage2()
