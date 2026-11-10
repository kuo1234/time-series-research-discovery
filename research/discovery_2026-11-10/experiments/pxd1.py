"""PXD-1: pixel density vs encoder context (EXPLORATORY; paper-11 labels already read).
Same time series, same global detrend+min-max, upstream draw_image. Units:
  tile  = 60 consecutive points rendered on a 240x240 canvas (4 px/point), tiles are disjoint (stride 60).
Arms (identical pixels for the three tile arms; identical memory rule k3 over |i-j|>3 tiles; identical readout):
  T60          each tile encoded alone at native 240x240 (encoder context = 60 points)
  WIDE_interp  4 consecutive tiles concatenated to a 240x960 image, encoded once (context = 240 points), positional embedding
               bicubically interpolated 15x15 -> 15x60; tokens split back into 4 tiles
  WIDE_tile    same, positional embedding repeated 4x along the width
  W240_1V      reference from the CACHED w240 tokens (1 px/point): OEWK refs (|i-j|>3 over all stride-60 windows), but only
               every 4th window is read out, so each time point has exactly one version like the tile arms
Readout (all arms): FIXED harmonic + (L+M+P)/3 fusion (and P-only) -> bilinear 240x240 -> per-column mean of top-60 rows ->
average the px columns belonging to each point -> placed on the time axis without overlap averaging.
Gates: renderer wrapper at w240 == cached line image (window 0); custom ViT forward at 240x240 == open_clip tokens;
       column aggregator + overlap averaging == upstream stitch on the cached w240 tokens (reported).
Usage: python pxd1.py render|score|metrics <RUN> <OUT> <manifest.csv>"""
import json, os, pathlib, sys, time
import numpy as np, pandas as pd
MODE = sys.argv[1]; RUN, OUT, MANCSV = (pathlib.Path(a).resolve() for a in sys.argv[2:5])
HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); import p11_common as pc, mm_common as mc
sys.path.insert(0, str(RUN / "e_confirm_scripts")); import g1_pilot_metrics as gp
SMOKE = os.environ.get("PXD_SMOKE") == "1"; TW = 60
G = {"NAB_Art": "NABDEV", "NAB_AdEx": "NABDEV", "NAB_AWS": "NABU", "NAB_Traffic": "NABU", "NAB_Tweets": "NABU", "A3": "A3"}
def token_path(b, f): return (RUN / "mmd_tokens_w240" / G[b] / f"{f}.pt") if b in G else (RUN / "p11_tokens_w240" / b / f"{f}.pt")
def manifest():
    M = pd.read_csv(MANCSV)
    if SMOKE: M = pd.concat([M[M.benchmark == b].sort_values("series").head(2) for b in ("A3", "NAB_Art", "A1")])
    return M
def series_v(b, f):
    p = pc.paths(RUN, b, f); x = pd.read_csv(p["data"] / f"{f}.csv")["value"].to_numpy(float); return p, x, mc.preprocess(x)
_DRAW = None
def draw(v, start, w):
    global _DRAW
    if _DRAW is None:
        import matplotlib; matplotlib.use("Agg")
        src = RUN / "VLM4TS" / "src"; sys.path.insert(0, str(src))
        from preprocessing.draw_image import draw_image; _DRAW = draw_image
    img, _ = _DRAW("x", str(OUT / "_tmp"), v[start:start + w], np.arange(start, start + w), None, True, False, (240, 240), 100, ('-', 1, '*', 0.1, 'black', (0, 1)), 'line')
    return img
def render_one(args):
    b, f = args; p, x, v = series_v(b, f); nt = len(v) // TW; d = OUT / "tiles" / b; d.mkdir(parents=True, exist_ok=True)
    imgs = np.stack([np.rint(draw(v, i * TW, TW) * 255).astype(np.uint8) for i in range(nt)]); np.save(d / f"{f}.npy", imgs)
    return b, f, nt
def render():
    from multiprocessing import Pool
    M = manifest(); (OUT / "_tmp").mkdir(parents=True, exist_ok=True)
    r0 = M.iloc[0]; p, x, v = series_v(r0.benchmark, r0.series); ref = np.load(p["img"], mmap_mode="r")[0]; mine = draw(v, 0, 240)
    g = float(np.max(np.abs(np.asarray(ref, dtype=np.float64) - mine))); print("RENDER_GATE_w240_vs_cached", r0.series, g, ref.shape, mine.shape, float(mine.min()), float(mine.max()), flush=True)
    if g > 1e-6: print("TECH_STOP render gate"); sys.exit(7)
    t0 = time.time()
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(16) as pool: res = pool.map(render_one, [(r.benchmark, r.series) for r in M.itertuples()], chunksize=2)
    print("PXD1_RENDER_DONE", len(res), sum(r[2] for r in res), round(time.time() - t0, 1))
def score():
    import torch, torch.nn.functional as F
    sys.argv = [sys.argv[0], str(RUN), str(OUT), str(OUT)]; import mm_score as ms
    DEV = ms.DEV; clip = ms.CLIP_AD(model_name="ViT-B-16-plus-240", device=DEV).eval(); vis = clip.model.visual
    def fwd(x, mode, bf=True):
        h = vis.conv1(x); B, D, gh, gw = h.shape; h = h.reshape(B, D, gh * gw).permute(0, 2, 1)
        h = torch.cat([vis.class_embedding.to(h.dtype).reshape(1, 1, D).expand(B, 1, D), h], 1)
        pe = vis.positional_embedding.to(h.dtype); g = pe[1:].reshape(15, 15, D)
        if gw == 15: gp = g
        elif mode == "tile": gp = g.repeat(1, gw // 15, 1)
        else: gp = F.interpolate(g.permute(2, 0, 1)[None], size=(15, gw), mode="bicubic", align_corners=False)[0].permute(1, 2, 0)
        h = h + torch.cat([pe[:1], gp.reshape(-1, D)], 0); h = vis.patch_dropout(h); h = vis.ln_pre(h)
        h = vis.transformer(h) if bf else vis.transformer(h.permute(1, 0, 2)).permute(1, 0, 2)
        return vis.ln_post(h)[:, 1:]
    def enc(imgs_u8, mode, bs):
        out = []
        for i in range(0, imgs_u8.shape[0], bs):
            x = torch.from_numpy(np.ascontiguousarray(imgs_u8[i:i + bs])).to(DEV).float() / 255.0; out.append(fwd(x, mode, BF))
        return torch.cat(out)
    def scales(P):
        L, M, Lm, Mm = ms.multi_scale_aggregation(P, 16, ms.MASK); return {"L": L, "M": M, "P": P}, {"L": ms.member(Lm), "M": ms.member(Mm)}
    def colscores(P, V):
        """tokens [n,225,D] -> dict readout -> [n,240] per-px-column score (top-60-row mean of the bilinear 240x240 map)."""
        Z, Am = scales(P); sc = {}
        for s, z in Z.items():
            Dt = ms.pairdist(z); sc[s] = ms.ostat(Dt, V, "k3"); del Dt
        out = {"FULL": [], "PONLY": []}; n = P.shape[0]
        for i in range(0, n, ms.BS):
            l2 = ms.harmonic_fast(sc["L"][i:i + ms.BS], Am["L"]); m2 = ms.harmonic_fast(sc["M"][i:i + ms.BS], Am["M"]); p2 = sc["P"][i:i + ms.BS].reshape(-1, 15, 15)
            for k, fz in (("FULL", (l2 + m2 + p2) / 3.0), ("PONLY", p2)):
                up = F.interpolate(torch.nan_to_num(fz, nan=0.0, posinf=0.0, neginf=0.0).unsqueeze(1), size=(240, 240), mode="bilinear").squeeze(1)
                out[k].append(torch.topk(up.double(), 60, dim=1).values.mean(dim=1).cpu().numpy())
        return {k: np.concatenate(v) for k, v in out.items()}
    def place(cols, starts, span, T):
        """cols [u,240] px-column scores of units covering `span` points each, starting at `starts`; later units only fill gaps."""
        v = np.full(T, np.nan); ppp = 240 // span
        for c, s in zip(cols, starts):
            seg = c.reshape(span, ppp).mean(1); e = min(T, s + span); m = np.isnan(v[s:e]); v[s:e][m] = seg[:e - s][m]
        last = np.where(~np.isnan(v))[0].max(); v[last + 1:] = v[last]; assert not np.isnan(v).any(); return v
    t0 = time.time(); M = manifest(); sd = OUT / "scores"; info = {}; BF = True
    with torch.no_grad():
        r0 = M.iloc[0]; t = np.load(OUT / "tiles" / r0.benchmark / f"{r0.series}.npy")[:8]; x = torch.from_numpy(t).to(DEV).float() / 255.0
        ref = clip.model.encode_image(x)[1]; g = float((fwd(x, "interp", True) - ref).abs().max())
        if g > 1e-4: BF = False; g = float((fwd(x, "interp", False) - ref).abs().max())
        print("FWD_GATE custom_vs_openclip", g, "batch_first", BF, tuple(ref.shape), flush=True)
        if g > 1e-4: print("TECH_STOP fwd gate"); sys.exit(7)
        for r in M.itertuples():
            b, f = r.benchmark, r.series; ts = time.time(); p, xr, v = series_v(b, f); T = len(v); nt = T // TW
            tiles = np.load(OUT / "tiles" / b / f"{f}.npy"); assert tiles.shape[0] == nt
            V = [[j for j in range(nt) if abs(i - j) > 3] for i in range(nt)]
            if min(len(s) for s in V) < 3: print("SKIP few refs", b, f, nt, flush=True); continue
            arms = {}; tok = {"T60": enc(tiles, "interp", 64)}
            nw = nt // 4; idx = [list(range(4 * w, 4 * w + 4)) for w in range(nw)]
            if nt % 4: idx.append(list(range(nt - 4, nt)))
            wide = np.stack([np.concatenate([tiles[j] for j in ii], axis=-1) for ii in idx])               # [nwide,3,240,960]
            for mode in ("interp", "tile"):
                tw = enc(wide, mode, 8).reshape(len(idx), 15, 4, 15, -1).permute(0, 2, 1, 3, 4).reshape(len(idx), 4, 225, -1)
                Tk = torch.empty(nt, 225, tw.shape[-1], device=DEV); filled = set()
                for w, ii in enumerate(idx):
                    for q, j in enumerate(ii):
                        if j not in filled: Tk[j] = tw[w, q]; filled.add(j)
                tok[f"WIDE_{mode}"] = Tk; del tw
            for a, Tk in tok.items():
                cs = colscores(Tk, V)
                for k, c in cs.items(): arms[f"{a}_{k}"] = place(c, [i * TW for i in range(nt)], TW, T)
            del tok; torch.cuda.empty_cache()
            Pc = torch.load(token_path(b, f)).to(DEV); n = Pc.shape[0]; cs = colscores(Pc, pc.vsets(n)); units = list(range(0, n, 4))
            if units[-1] != n - 1: units.append(n - 1)
            for k, c in cs.items(): arms[f"W240_1V_{k}"] = place(c[units], [u * 60 for u in units], 240, T)
            if len(info) == 0:                                                                                # aggregator gate vs upstream stitch (cached OEWK)
                st = np.zeros(60 * (n - 1) + 240); cnt = np.zeros_like(st)
                for i in range(n): st[i * 60:i * 60 + 240] += cs["FULL"][i]; cnt[i * 60:i * 60 + 240] += 1
                refv = np.load(RUN / "p11_20261109" / "score" / "scores" / b / f"{f}.npz")["OEWK"]
                print("AGG_GATE mine_vs_saved_OEWK", float(np.max(np.abs(st / cnt - refv))), flush=True)
            del Pc; torch.cuda.empty_cache()
            if not all(np.isfinite(a).all() for a in arms.values()): print("TECH_STOP nonfinite", b, f); sys.exit(7)
            (sd / b).mkdir(parents=True, exist_ok=True); np.savez(sd / b / f"{f}.npz", **arms)
            info[f"{b}/{f}"] = {"tiles": nt, "wide": len(idx), "s": round(time.time() - ts, 2)}; print(b, f, nt, len(idx), round(time.time() - ts, 2), flush=True)
    (OUT / "score_info.json").write_text(json.dumps({"n": len(info), "wall_s": round(time.time() - t0, 1), "batch_first": BF, "series": info}, indent=0))
    print("PXD1_SCORE_DONE", len(info), round(time.time() - t0, 1))
def one(args):
    b, f = args
    from TSB_AD.utils.slidingWindows import find_length_rank
    from TSB_AD.evaluation.metrics import generate_curve
    from sklearn.metrics import average_precision_score
    q = OUT / "scores" / b / f"{f}.npz"
    if not q.exists(): return []
    p, x, v = series_v(b, f); T = len(x); an = pd.read_csv(p["data"] / "anomalies.csv"); an = dict(zip(an["signal"], an["events"].apply(json.loads)))
    T2, iv, lab = gp.labels(p["data"], f, an); L = [e - a + 1 for a, e in iv]
    if not lab.any(): return []
    st = "POINT" if all(l <= 2 for l in L) else "SHORT" if all(3 <= l <= 32 for l in L) else "LONG" if all(l > 32 for l in L) else "MIXED"
    win = int(find_length_rank(x.reshape(-1, 1), rank=1)); s = np.load(q); rows = []
    for a in s.files:
        rows.append(dict(benchmark=b, series=f, stratum=st, events=len(iv), T=T, arm=a, VUS=float(generate_curve(lab.astype(int), s[a], win, "opt", 250)[7]), M1=float(average_precision_score(lab, s[a]))))
    return rows
def metrics():
    from multiprocessing import Pool
    M = manifest()
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(16) as pool: res = pool.map(one, [(r.benchmark, r.series) for r in M.itertuples()], chunksize=2)
    df = pd.DataFrame([x for rr in res for x in rr]); df.to_csv(OUT / "pxd1_per_series_arm.csv", index=False)
    print(df.pivot_table(index="benchmark", columns="arm", values="VUS").round(3).T.to_string()); print(df.pivot_table(index="benchmark", columns="arm", values="M1").round(3).T.to_string())
    print("PXD1_METRICS_DONE", len(df), df.series.nunique())
if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True); {"render": render, "score": score, "metrics": metrics}[MODE]()
