"""DX-1: point-anomaly deficit decomposition on the paper-11 benchmarks (EXPLORATORY; labels already read; ORACLE arms use labels).
Pipeline held fixed (ViT4TS FIXED harmonic, (L+M+P)/3 fusion, bilinear 240, stitch(4,0.25), k3 over |i-j|>3). Factors:
  representation: CLIP (cached tokens, cosine) | PIX (16x16x3 pixel patches of the same image, cosine; E-ENC def) |
                  RAWV (16-pt raw-value segment per column, cosine; E-ENC def) | RAWD (16-pt |first difference| segment, Euclidean)
  memory:         OEWK (refs |i-j|>3) | CLEAN (ORACLE: refs |i-j|>3 AND window j contains no labelled point; fallback to OEWK refs if <3)
  readout:        FULL fusion | P_ONLY
Also: pre-readout column-level AP at the P scale (column score = max over 15 rows; column label = any labelled point in its 16 points).
Gate: CLIP/OEWK/FULL must equal the saved Paper11 OEWK vector (max|d| <= 1e-6).  0 CLIP encodes.
Usage: python dx1.py score <RUN> <OUT> <manifest.csv> ; python dx1.py metrics <RUN> <OUT> <manifest.csv>"""
import json, os, pathlib, sys, time, hashlib
import numpy as np, pandas as pd
MODE = sys.argv[1]; RUN, OUT, MANCSV = (pathlib.Path(a).resolve() for a in sys.argv[2:5])
HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); import p11_common as pc, mm_common as mc
sys.path.insert(0, str(RUN / "e_confirm_scripts")); import g1_pilot_metrics as gp
SMOKE = os.environ.get("DX_SMOKE") == "1"; W, S = 240, 60
G = {"NAB_Art": "NABDEV", "NAB_AdEx": "NABDEV", "NAB_AWS": "NABU", "NAB_Traffic": "NABU", "NAB_Tweets": "NABU", "A3": "A3"}
REPS = ("CLIP", "PIX", "RAWV", "RAWD"); MEMS = ("OEWK", "CLEAN"); P11 = RUN / "p11_20261109" / "score"
def token_path(b, f): return (RUN / "mmd_tokens_w240" / G[b] / f"{f}.pt") if b in G else (RUN / "p11_tokens_w240" / b / f"{f}.pt")
def manifest():
    M = pd.read_csv(MANCSV)
    if SMOKE: M = pd.concat([M[M.benchmark == b].sort_values("series").head(2) for b in ("A3", "NAB_Art", "A1")])
    return M
def get_labels(b, f):
    p = pc.paths(RUN, b, f); an = pd.read_csv(p["data"] / "anomalies.csv"); an = dict(zip(an["signal"], an["events"].apply(json.loads)))
    return gp.labels(p["data"], f, an)
def score():
    import torch, torch.nn.functional as F
    sys.argv = [sys.argv[0], str(RUN), str(OUT), str(OUT)]; import mm_score as ms
    DEV = ms.DEV
    def scales(P):
        L, M, Lm, Mm = ms.multi_scale_aggregation(P, 16, ms.MASK); return {"L": L, "M": M, "P": P}, {"L": ms.member(Lm), "M": ms.member(Mm)}
    def pairdist_l2(Z):
        n, N, D = Z.shape; flat = Z.reshape(n * N, D).float(); out = []
        for i in range(n): out.append(torch.cdist(Z[i].float(), flat).view(N, n, N).min(dim=2).values)
        return torch.stack(out)
    def fuse_sel(sc, Am, sel):
        n = sc["P"].shape[0]; maps = []
        for i in range(0, n, ms.BS):
            terms = {"L": ms.harmonic_fast(sc["L"][i:i + ms.BS], Am["L"]), "M": ms.harmonic_fast(sc["M"][i:i + ms.BS], Am["M"]), "P": sc["P"][i:i + ms.BS].reshape(-1, 15, 15)}
            if sel == ("L", "M", "P"): fz = torch.nan_to_num((terms["L"] + terms["M"] + terms["P"]) / 3.0, nan=0.0, posinf=0.0, neginf=0.0)
            else: fz = torch.nan_to_num(terms[sel[0]], nan=0.0, posinf=0.0, neginf=0.0)
            maps.append(F.interpolate(fz.unsqueeze(1), size=(240, 240), mode="bilinear").squeeze(1).cpu().numpy())
        return np.asarray(ms.mu.stitch_anomaly_maps(np.concatenate(maps, 0), 4, 0.25), dtype=np.float64)
    def pix_tokens(imgs):
        x = torch.from_numpy(np.ascontiguousarray(imgs)).float(); n = x.shape[0]
        return x.reshape(n, 3, 15, 16, 15, 16).permute(0, 2, 4, 1, 3, 5).reshape(n, 225, 768).to(DEV)
    def seg_tokens(v, n):
        w = np.stack([v[i * 60:i * 60 + 240] for i in range(n)]); seg = torch.from_numpy(w.reshape(n, 15, 16)).float()
        return seg.unsqueeze(1).expand(n, 15, 15, 16).reshape(n, 225, 16).contiguous().to(DEV)
    t0 = time.time(); M = manifest(); sd = OUT / "scores"; info = {}; gate = {}
    for r in M.itertuples():
        b, f = r.benchmark, r.series; ts = time.time(); p = pc.paths(RUN, b, f)
        x = pd.read_csv(p["data"] / f"{f}.csv")["value"].to_numpy(float); T = len(x); n = pc.nwin(T); v = mc.preprocess(x)
        T2, iv, lab = get_labels(b, f); assert T2 == T
        wl = np.array([lab[j * S:j * S + W].any() for j in range(n)]); V = pc.vsets(n); fb = 0; VC = []
        for i in range(n):
            c = [j for j in V[i] if not wl[j]]
            if len(c) < 3: c = V[i]; fb += 1
            VC.append(c)
        sets = {"OEWK": V, "CLEAN": VC}
        imgs = np.load(p["img"], mmap_mode="r"); assert imgs.shape[0] == n, (f, imgs.shape, n)
        d = np.abs(np.diff(v, prepend=v[0]))
        toks = {"CLIP": lambda: torch.load(token_path(b, f)).to(DEV), "PIX": lambda: pix_tokens(imgs), "RAWV": lambda: seg_tokens(v, n), "RAWD": lambda: seg_tokens(d, n)}
        arms = {}; colsc = {}
        with torch.no_grad():
            for rep in REPS:
                Z, Am = scales(toks[rep]()); sc = {m: {} for m in MEMS}
                for s, z in Z.items():
                    Dt = pairdist_l2(z) if rep == "RAWD" else ms.pairdist(z)
                    for m in MEMS: sc[m][s] = ms.ostat(Dt, sets[m], "k3")
                    del Dt
                for m in MEMS:
                    arms[f"{rep}_{m}_FULL"] = fuse_sel(sc[m], Am, ("L", "M", "P")); arms[f"{rep}_{m}_PONLY"] = fuse_sel(sc[m], Am, ("P",))
                    colsc[f"{rep}_{m}"] = torch.nan_to_num(sc[m]["P"].double()).reshape(n, 15, 15).max(dim=1).values.cpu().numpy()   # [n, 15 columns]
                del Z; torch.cuda.empty_cache()
        ref = np.load(P11 / "scores" / b / f"{f}.npz")["OEWK"]; g = float(np.max(np.abs(arms["CLIP_OEWK_FULL"] - ref))); gate[f"{b}/{f}"] = g
        if g > 1e-6: print("TECH_STOP parity", b, f, g); sys.exit(7)
        if not all(np.isfinite(a).all() for a in arms.values()): print("TECH_STOP nonfinite", b, f); sys.exit(7)
        (sd / b).mkdir(parents=True, exist_ok=True); np.savez(sd / b / f"{f}.npz", **arms, **{f"col_{k}": a for k, a in colsc.items()})
        info[f"{b}/{f}"] = {"n": n, "win_with_event": int(wl.sum()), "clean_fallback_queries": fb, "s": round(time.time() - ts, 2)}
        print(b, f, n, int(wl.sum()), fb, round(time.time() - ts, 2), flush=True)
    (OUT / "score_info.json").write_text(json.dumps({"parity_max": max(gate.values()), "n": len(info), "wall_s": round(time.time() - t0, 1), "series": info}, indent=0))
    print("DX1_SCORE_DONE", len(info), "parity_max", max(gate.values()), round(time.time() - t0, 1))
def one(args):
    b, f = args
    from TSB_AD.utils.slidingWindows import find_length_rank
    from TSB_AD.evaluation.metrics import generate_curve
    from sklearn.metrics import average_precision_score
    eu = gp.load(RUN / "VLM4TS" / "src" / "evaluation" / "evaluation_utils.py", "eu")
    p = pc.paths(RUN, b, f); x = pd.read_csv(p["data"] / f"{f}.csv")["value"].to_numpy(float); T = len(x); n = pc.nwin(T)
    T2, iv, lab = get_labels(b, f); L = [e - a + 1 for a, e in iv]
    st = "NONE" if not L else "POINT" if all(l <= 2 for l in L) else "SHORT" if all(3 <= l <= 32 for l in L) else "LONG" if all(l > 32 for l in L) else "MIXED"
    if not lab.any(): return []
    win = int(find_length_rank(x.reshape(-1, 1), rank=1)); s = np.load(OUT / "scores" / b / f"{f}.npz"); rows = []
    sig = {a: eu.align_anomaly_vector(s[a], T, W, S, n) for a in s.files if not a.startswith("col_")}
    kind, Gp, ds = pc.BENCH[b]
    bd = ([RUN / "e_confirm" / "out" / d / Gp for d in ("baselines", "baselines_chronos")] if kind == "ec" else [RUN / "e_expand" / "out" / d / "P" for d in ("baselines", "baselines_chronos")])
    for d in bd:
        q = d / f"{f}.npz"
        if q.exists():
            zz = np.load(q); sig.update({k: zz[k] for k in zz.files if k in ("DIFF", "CHRONOS", "MP", "SubPCA")})
    base = dict(benchmark=b, series=f, stratum=st, events=len(iv), label_points=int(lab.sum()), T=T)
    for a, v in sig.items():
        v = np.asarray(v, float); assert v.shape[0] == T
        rows.append(dict(base, arm=a, VUS=float(generate_curve(lab.astype(int), v, win, "opt", 250)[7]), M1=float(average_precision_score(lab, v))))
    cl = np.array([[lab[j * S + 16 * c:j * S + 16 * c + 16].any() for c in range(15)] for j in range(n)]).ravel()
    if cl.any() and not cl.all():
        for k in s.files:
            if k.startswith("col_"): rows.append(dict(base, arm="COLAP_" + k[4:], VUS=np.nan, M1=float(average_precision_score(cl, s[k].ravel()))))
    return rows
def metrics():
    from multiprocessing import Pool
    M = manifest(); 
    with Pool(16) as pool: res = pool.map(one, [(r.benchmark, r.series) for r in M.itertuples()], chunksize=2)
    df = pd.DataFrame([x for rr in res for x in rr]); df.to_csv(OUT / "dx1_per_series_arm.csv", index=False)
    piv = df.pivot_table(index="benchmark", columns="arm", values="VUS").round(3); print(piv.T.to_string())
    print("DX1_METRICS_DONE", len(df), df.series.nunique())
if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True); (score if MODE == "score" else metrics)()
