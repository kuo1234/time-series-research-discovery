"""E-READ GPU scorer (EREAD_PROTOCOL.md). LABEL-FREE: never opens anomalies.csv / label files.
One hooked forward per window batch -> 10 token variants from the SAME residual stream:
  FINAL  = production tokens (open_clip encode_image output: ln_post(x12)[:,1:], unprojected)
  PENULT = ln_post(x11)   B9 = ln_post(x9)   B6 = ln_post(x6)   B3 = ln_post(x3)   B6RAW = x6 (no ln_post; E-LAYER contract)
  ID<K>  = last K transformer blocks re-run from x_{12-K} with IDENTITY attention (each token attends only to itself:
           a_i = out_proj(v_proj(ln_1(x)_i)); residual + MLP kept), then ln_post.  K in {1,3,6,12}.
Memory rules (sealed mm_score functions, unchanged): M0 (= FIXED, median reference) and OEWK (cosine, k3, |i-j|>3).
Readouts (2x2x2): scale {LMP (production 3-scale mean), P (patch scale only)} x row {TOP25 (production: mean of top 60 of 240
  pixel rows per column), MAX} x stitch {MEAN (production overlap mean), MIN (overlap minimum)}.
Extra arm ORIG = FINAL|M0|LMP|TOP25|MEAN with the upstream harmonic isin(idx+1) indexing (original ViT4TS).
Gates (TECH_STOP on first failure; all label-free):
  GA  ln_post(x12)[:,1:] == encode_image tokens                         max|d| <= 1e-4
  GB  manual last block (true attention) from x11 == hooked x12         max|d| <= 1e-3   (block decomposition)
  GC  identity path == nn.MultiheadAttention with a diagonal-only mask  max|d| <= 1e-3   (identity-attention implementation)
  GD  torch readout LMP|TOP25|MEAN == sealed ms.fuse                    max|d| <= 1e-9   (first GATE_N series)
  GE  FINAL|M0 == saved FIXED, FINAL|OEWK == saved P11-MA AP_k3_ovl, ORIG == saved ORIG   max|d| <= 1e-5 (every series)
Usage: python eread_score.py <RUN> <OUT> <series_manifest.csv> [SMOKE]"""
import hashlib, json, os, pathlib, sys, time
import numpy as np, pandas as pd, torch, torch.nn.functional as F
RUN, OUT, MANCSV = (pathlib.Path(a).resolve() for a in sys.argv[1:4]); SMOKE = len(sys.argv) > 4 and sys.argv[4] == "SMOKE"
HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); import p11_common as pc
sys.argv = [sys.argv[0], str(RUN), str(OUT), str(OUT)]; import mm_score as ms          # chdirs to upstream src
DEV = ms.DEV; BS = 25; W, STEP = 240, 60; GATE_N = 3
FEATS = ["FINAL", "PENULT", "B9", "B6", "B3", "B6RAW", "ID1", "ID3", "ID6", "ID12"]; MEMS = ["M0", "OEWK"]
SCALES = ["LMP", "P"]; ROWS = ["TOP25", "MAX"]; STITCH = ["MEAN", "MIN"]
OEWK_DIR = RUN / "p11ma_20261109" / "score" / "scores"
def sha(p): return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def stop(why, **kw):
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "gate.json").write_text(json.dumps({"status": "TECH_STOP", "why": why, **kw}, indent=1, default=str))
    print("TECH_STOP", why, json.dumps(kw, default=str)[:800], flush=True); sys.exit(7)

def block(b, x, identity):
    y = b.ln_1(x); d = y.shape[-1]
    if identity: a = b.attn.out_proj(F.linear(y, b.attn.in_proj_weight[2 * d:], b.attn.in_proj_bias[2 * d:]))
    else: a = b.attn(y, y, y, need_weights=False)[0]
    x = x + b.ls_1(a); return x + b.ls_2(b.mlp(b.ln_2(x)))

def extract(model, imgs, gate):
    v = model.visual; blocks = v.transformer.resblocks; assert len(blocks) == 12 and getattr(v.transformer, "batch_first", True)
    out = {k: [] for k in FEATS}
    for i in range(0, imgs.shape[0], BS):
        x = torch.from_numpy(np.ascontiguousarray(imgs[i:i + BS])).float().to(DEV); cap = {}
        hooks = [blocks[k - 1].register_forward_hook(lambda m, inp, o, k=k: cap.__setitem__(k, o[0] if isinstance(o, tuple) else o)) for k in (3, 6, 9, 11, 12)]
        hooks.append(blocks[0].register_forward_pre_hook(lambda m, inp: cap.__setitem__(0, inp[0])))
        try: _, tok = model.encode_image(x)
        finally:
            for h in hooks: h.remove()
        assert cap[12].shape == (x.shape[0], 226, 896), cap[12].shape
        ln = lambda t: v.ln_post(t)[:, 1:]
        if gate is not None:
            gate["GA"] = max(gate.get("GA", 0.0), float((ln(cap[12]) - tok).abs().max()))
            gate["GB"] = max(gate.get("GB", 0.0), float((block(blocks[11], cap[11], False) - cap[12]).abs().max()))
            b = blocks[11]; y = b.ln_1(cap[11]); m = ~torch.eye(226, dtype=torch.bool, device=DEV)
            a_mask = b.attn(y, y, y, need_weights=False, attn_mask=m)[0]; d = y.shape[-1]
            a_id = b.attn.out_proj(F.linear(y, b.attn.in_proj_weight[2 * d:], b.attn.in_proj_bias[2 * d:]))
            gate["GC"] = max(gate.get("GC", 0.0), float((a_mask - a_id).abs().max()))
        out["FINAL"].append(tok); out["PENULT"].append(ln(cap[11])); out["B9"].append(ln(cap[9])); out["B6"].append(ln(cap[6]))
        out["B3"].append(ln(cap[3])); out["B6RAW"].append(cap[6][:, 1:])
        for K in (1, 3, 6, 12):
            z = cap[12 - K]
            for b in blocks[12 - K:]: z = block(b, z, True)
            out[f"ID{K}"].append(ln(z))
    return {k: torch.cat(t) for k, t in out.items()}

def scale_scores(P):
    n = P.shape[0]; L, M, Lm, Mm = ms.multi_scale_aggregation(P, 16, ms.MASK); Z = {"L": L, "M": M, "P": P}
    ids = list(range(n)); V = pc.vsets(n); sc = {"M0": {}, "OEWK": {}}
    for s, z in Z.items():
        sc["M0"][s] = ms.medref(z, [ids] * n); Dt = ms.pairdist(z); sc["OEWK"][s] = ms.ostat(Dt, V, "k3"); del Dt
    return sc, {"L": ms.member(Lm), "M": ms.member(Mm)}

def orig_member(A):                    # upstream isin(idx+1): cell idx uses the membership of cell idx+1; cell 224 -> empty set
    B = torch.zeros_like(A); B[:-1] = A[1:]; return B

def readouts(sc, Am, n, scales=SCALES):
    """sc: scale -> [n, N_s] distances. Returns {'<scale>|<row>|<stitch>': stitched float64 vector of length 240+(n-1)*60}."""
    T = W + (n - 1) * STEP; res = {}
    for scn in scales:
        cols = {r: [] for r in ROWS}
        for i in range(0, n, BS):
            p2 = sc["P"][i:i + BS].reshape(-1, 15, 15)
            if scn == "LMP":
                fz = (ms.harmonic_fast(sc["L"][i:i + BS], Am["L"]) + ms.harmonic_fast(sc["M"][i:i + BS], Am["M"]) + p2) / 3.0
            else: fz = p2.double()
            fz = torch.nan_to_num(fz, nan=0.0, posinf=0.0, neginf=0.0)
            im = F.interpolate(fz.unsqueeze(1), size=(240, 240), mode="bilinear").squeeze(1)       # [b, rows, cols]
            cols["TOP25"].append(im.topk(60, dim=1).values.mean(1)); cols["MAX"].append(im.max(dim=1).values)
        for r in ROWS:
            wv = torch.cat(cols[r]).cpu().numpy().astype(np.float64)                                # [n, 240]
            acc = np.zeros(T); cnt = np.zeros(T); mn = np.full(T, np.inf)
            for i in range(n):
                sl = slice(i * STEP, i * STEP + W); acc[sl] += wv[i]; cnt[sl] += 1; mn[sl] = np.minimum(mn[sl], wv[i])
            res[f"{scn}|{r}|MEAN"] = acc / np.maximum(cnt, 1); res[f"{scn}|{r}|MIN"] = mn
    return res

def main():
    t0 = time.time(); OUT.mkdir(parents=True, exist_ok=True); M = pd.read_csv(MANCSV)
    if SMOKE: M = pd.concat([M[M.benchmark == "A3"].sort_values("series").head(2), M[M.benchmark == "NAB_Art"].head(1), M[M.benchmark == "A1"].sort_values("n_win").head(1), M[M.benchmark == "MSL"].head(1)])
    elif (OUT / "eread_score.claim").exists(): print("EREAD_ALREADY_RUN"); sys.exit(2)
    else: (OUT / "eread_score.claim").write_text(time.strftime("%FT%TZ", time.gmtime()))
    bad = [f"{r.benchmark}/{r.series}" for r in M.itertuples() if sha(pc.paths(RUN, r.benchmark, r.series)["img"]) != r.img_sha]
    if bad: stop("G0_img_sha", bad=bad[:10])
    clip = ms.CLIP_AD(model_name="ViT-B-16-plus-240", device=DEV).eval(); model = clip.model
    sd = OUT / "scores"; md = OUT / "maps"; gate = {"GA": 0.0, "GB": 0.0, "GC": 0.0, "GD": {}, "GE": {}}; info = {}; enc = 0
    for q, r in enumerate(M.itertuples()):
        ts = time.time(); p = pc.paths(RUN, r.benchmark, r.series); imgs = np.load(p["img"], mmap_mode="r"); n = imgs.shape[0]
        if n != r.n_win: stop("n_win", series=r.series)
        with torch.no_grad():
            feats = extract(model, imgs, gate); enc += n; te = time.time() - ts
            if gate["GA"] > 1e-4 or gate["GB"] > 1e-3 or gate["GC"] > 1e-3: stop("G_ABC", **{k: gate[k] for k in ("GA", "GB", "GC")})
            vec, maps = {}, {}
            for fk in FEATS:
                sc, Am = scale_scores(feats[fk])
                for mk in MEMS:
                    ro = readouts(sc[mk], Am, n)
                    for k, v in ro.items(): vec[f"{fk}|{mk}|{k}"] = v
                    for s in ("L", "M", "P"): maps[f"{fk}|{mk}|{s}"] = sc[mk][s].float().cpu().numpy().astype(np.float16)
                    if fk == "FINAL" and q < GATE_N:
                        gate["GD"][f"{r.series}|{mk}"] = float(np.max(np.abs(ro["LMP|TOP25|MEAN"] - np.asarray(ms.fuse(sc[mk], Am), dtype=np.float64))))
                if fk == "FINAL":
                    vec["ORIG"] = readouts(sc["M0"], {k: orig_member(a) for k, a in Am.items()}, n, scales=["LMP"])["LMP|TOP25|MEAN"]
            del feats
        if gate["GD"] and max(gate["GD"].values()) > 1e-9: stop("GD_readout_vs_fuse", detail=gate["GD"])
        ref = np.load(p["vit"]); oe = np.load(OEWK_DIR / r.benchmark / f"{r.series}.npz"); oek = "AP_k3_ovl" if "AP_k3_ovl" in oe.files else "OEWK"
        ge = {"M0_vs_FIXED": float(np.max(np.abs(vec["FINAL|M0|LMP|TOP25|MEAN"] - ref["FIXED"]))),
              "OEWK_vs_saved": float(np.max(np.abs(vec["FINAL|OEWK|LMP|TOP25|MEAN"] - oe[oek]))),
              "ORIG_vs_saved": float(np.max(np.abs(vec["ORIG"] - ref["ORIG"])))}
        gate["GE"][f"{r.benchmark}/{r.series}"] = ge
        if max(ge.values()) > 1e-5: stop("GE_parity", series=r.series, **ge)
        if not all(np.isfinite(v).all() for v in vec.values()): stop("nonfinite", series=r.series, arms=[k for k, v in vec.items() if not np.isfinite(v).all()][:5])
        (sd / r.benchmark).mkdir(parents=True, exist_ok=True); (md / r.benchmark).mkdir(parents=True, exist_ok=True)
        np.savez(sd / r.benchmark / f"{r.series}.npz", **{k: v.astype(np.float32) for k, v in vec.items()})
        np.savez(md / r.benchmark / f"{r.series}.npz", **maps)
        info[f"{r.benchmark}/{r.series}"] = dict(n=int(n), encode_s=round(te, 3), total_s=round(time.time() - ts, 3))
        print(q, r.benchmark, r.series, n, round(time.time() - ts, 2), flush=True)
    sm = {str(f.relative_to(OUT)): sha(f) for f in sorted(sd.rglob("*.npz"))}; (OUT / "scores_manifest.json").write_text(json.dumps(sm, indent=0))
    summ = {"status": "DONE", "smoke": SMOKE, "series": len(M), "hooked_forward_windows": enc, "arms_per_series": len(FEATS) * len(MEMS) * 8 + 1,
            "GA": gate["GA"], "GB": gate["GB"], "GC": gate["GC"], "GD_max": max(gate["GD"].values()),
            "GE_max": {k: max(v[k] for v in gate["GE"].values()) for k in ("M0_vs_FIXED", "OEWK_vs_saved", "ORIG_vs_saved")},
            "scores_manifest_sha256": sha(OUT / "scores_manifest.json"), "runner_sha256": sha(__file__), "mm_score_sha256": sha(ms.__file__),
            "peak_cuda_bytes": int(torch.cuda.max_memory_allocated()), "wall_s": round(time.time() - t0, 1)}
    (OUT / "gate.json").write_text(json.dumps({**summ, "detail": gate}, indent=1)); (OUT / "info.json").write_text(json.dumps(info, indent=1))
    print("EREAD_SCORE_DONE", json.dumps(summ))
if __name__ == "__main__":
    main()
