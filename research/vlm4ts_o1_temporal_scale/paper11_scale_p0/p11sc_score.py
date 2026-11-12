"""PAPER11-SCALE-P0 scorer (PAPER11_SCALE_P0_PROTOCOL.md). LABEL-FREE, 0 CLIP encode (frozen Paper11-C token set only).
Memory is FIXED to OEWK (cosine, ostat k3, |i-j| > 3; k_eff = min(3,|V_i|) as in mm_score.ostat). Only the fusion stage varies:
  FULL   = mm_score.fuse unchanged: (harmonic_fast(L) + harmonic_fast(M) + P) / 3 -> nan_to_num -> bilinear 240 -> stitch(4, 0.25)
  P_ONLY = P map alone; L_ONLY = harmonic_fast(L) alone; M_ONLY = harmonic_fast(M) alone; each through the identical nan_to_num /
           bilinear / stitch path. No /3: stitch (column top-25% mean, overlap average) is positively homogeneous, so a constant
           factor cannot change any rank metric; this matches the E-ALIGN PONLY definition (mp2 alone).
Also saved: the pre-fusion per-scale OEWK patch scores (sc_L [n,169], sc_M [n,196], sc_P [n,225]) for later fixed analyses, and a
label-free amplitude descriptor per series (median over windows of mean(L-term)/mean(P-term), mean(M-term)/mean(P-term)).
Gates (TECH_STOP on first failure; all before any label exists in this pipeline):
  S0 sha: every token vs its token_manifest (mmd 145 / Paper11 347); Paper11-C score manifest sha fixed.
  S1 FULL vs Paper11-C OEWK stitched vector, EVERY series: max|d| <= 1e-6 (expected 0: same tokens, same code).
  S2 single-scale path validation (label-free): on 2 A3 + 1 NAB + 2 A4, recompute the M0 (medref) P-only stitched vector with the same
     single-scale fuse and compare with the saved E-ALIGN/E-CONFIRM PONLY vector: max|d| <= 1e-5 (same tolerance class as Paper11 G3).
Smoke (P11SC_SMOKE=1): S1 + S2 on the S2 series only; no claim.
Usage: python p11sc_score.py <RUN> <OUT> <P11_SCORE_DIR> <series_manifest.csv>"""
import hashlib, json, os, pathlib, sys, time
import numpy as np, pandas as pd, torch, torch.nn.functional as F
RUN, OUT, P11, MANCSV = (pathlib.Path(a).resolve() for a in sys.argv[1:5])
HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); import p11_common as pc
sys.argv = [sys.argv[0], str(RUN), str(OUT), str(OUT)]; import mm_score as ms
SMOKE = os.environ.get("P11SC_SMOKE") == "1"; G = {"NAB_Art": "NABDEV", "NAB_AdEx": "NABDEV", "NAB_AWS": "NABU", "NAB_Traffic": "NABU", "NAB_Tweets": "NABU", "A3": "A3"}
def sha(p): return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def stop(why, **kw):
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "gate.json").write_text(json.dumps({"status": "TECH_STOP", "why": why, **kw}, indent=1, default=str))
    print("TECH_STOP", why, json.dumps(kw, default=str)[:600], flush=True); sys.exit(7)
def token_path(b, f): return (RUN / "mmd_tokens_w240" / G[b] / f"{f}.pt") if b in G else (RUN / "p11_tokens_w240" / b / f"{f}.pt")
def fuse_sel(sc, Am, sel):
    """Copy of mm_score.fuse with a term selection; sel == ('L','M','P') reproduces fuse exactly."""
    n = sc["P"].shape[0]; maps = []; ratio = []
    for i in range(0, n, ms.BS):
        terms = {"L": ms.harmonic_fast(sc["L"][i:i + ms.BS], Am["L"]), "M": ms.harmonic_fast(sc["M"][i:i + ms.BS], Am["M"]), "P": sc["P"][i:i + ms.BS].reshape(-1, 15, 15)}
        if sel == ("L", "M", "P"):
            fz = torch.nan_to_num((terms["L"] + terms["M"] + terms["P"]) / 3.0, nan=0.0, posinf=0.0, neginf=0.0)
            pm = terms["P"].double().mean((1, 2)); ratio.append(torch.stack([terms["L"].double().mean((1, 2)) / pm, terms["M"].double().mean((1, 2)) / pm], 1).cpu())
        else:
            (s,) = sel; fz = torch.nan_to_num(terms[s], nan=0.0, posinf=0.0, neginf=0.0)
        maps.append(F.interpolate(fz.unsqueeze(1), size=(240, 240), mode="bilinear").squeeze(1).cpu().numpy())
    vec = np.asarray(ms.mu.stitch_anomaly_maps(np.concatenate(maps, 0), 4, 0.25), dtype=np.float64)
    return vec, (torch.cat(ratio).numpy() if ratio else None)
def scales(P):
    L, M, Lm, Mm = ms.multi_scale_aggregation(P, 16, ms.MASK); return {"L": L, "M": M, "P": P}, {"L": ms.member(Lm), "M": ms.member(Mm)}
def oewk_scales(P):
    Z, Am = scales(P); n = P.shape[0]; V = pc.vsets(n); sc = {}
    for s, z in Z.items():
        Dt = ms.pairdist(z); sc[s] = ms.ostat(Dt, V, "k3"); del Dt
    return sc, Am
def s2(M):
    pick = pd.concat([M[M.benchmark == "A3"].sort_values("series").head(2), M[M.benchmark == "NAB_Art"].head(1), M[M.benchmark == "A4"].sort_values("series").head(2)]); out = {}
    for r in pick.itertuples():
        P = torch.load(token_path(r.benchmark, r.series)).to(ms.DEV); Z, Am = scales(P); n = P.shape[0]
        with torch.no_grad(): sc = {s: ms.medref(z, [list(range(n))] * n) for s, z in Z.items()}; v, _ = fuse_sel(sc, Am, ("P",)); full, _ = fuse_sel(sc, Am, ("L", "M", "P"))
        ref = np.load(pc.paths(RUN, r.benchmark, r.series)["vit"])
        out[f"{r.benchmark}/{r.series}"] = {"M0_PONLY_vs_saved_PONLY": float(np.max(np.abs(v - ref["PONLY"]))), "M0_FULL_vs_saved_FIXED": float(np.max(np.abs(full - ref["FIXED"])))}
    return out
def main():
    t0 = time.time(); OUT.mkdir(parents=True, exist_ok=True); M = pd.read_csv(MANCSV)
    sm = json.load(open(P11 / "scores_manifest.json")); tm_new = json.load(open(P11 / "token_manifest.json")); tm_old = json.load(open(RUN / "mmd_tokens_w240" / "token_manifest.json"))
    if sha(P11 / "scores_manifest.json") != "db0b4c147b90b6b6b35d6a49f82d3649f5145d6141a802a405b7b4b14da1e883": stop("S0_p11_manifest")
    if SMOKE:
        g2 = s2(M); print("P11SC_SMOKE_S2", json.dumps(g2)); pick = [k.split("/") for k in g2]; g1 = {}
        for b, f in pick:
            with torch.no_grad(): sc, Am = oewk_scales(torch.load(token_path(b, f)).to(ms.DEV)); full, _ = fuse_sel(sc, Am, ("L", "M", "P"))
            g1[f"{b}/{f}"] = float(np.max(np.abs(full - np.load(P11 / "scores" / b / f"{f}.npz")["OEWK"])))
        ok = max(g1.values()) <= 1e-6 and all(max(v.values()) <= 1e-5 for v in g2.values()); print("P11SC_SMOKE_DONE", "pass" if ok else "FAIL", json.dumps(g1), round(time.time() - t0, 1)); return
    claim = RUN / "p11sc_score.claim"
    if claim.exists(): print("P11SC_ALREADY_RUN"); sys.exit(2)
    if len(M) != 492: stop("scope")
    claim.write_text(time.strftime("%FT%TZ", time.gmtime())); gate = {"S1": {}, "S2": s2(M)}; info = {}; sd = OUT / "scores"
    if not all(max(v.values()) <= 1e-5 for v in gate["S2"].values()): stop("S2_single_scale_path", detail=gate["S2"])
    for r in M.itertuples():
        tp = token_path(r.benchmark, r.series); key = f"{G[r.benchmark]}/{r.series}" if r.benchmark in G else f"{r.benchmark}/{r.series}"
        if sha(tp) != (tm_old if r.benchmark in G else tm_new)[key]: stop("S0_token_sha", series=r.series)
        pk = f"scores/{r.benchmark}/{r.series}.npz"
        if sha(P11 / pk) != sm[pk]: stop("S0_p11_score_sha", series=r.series)
        ts = time.time()
        with torch.no_grad():
            sc, Am = oewk_scales(torch.load(tp).to(ms.DEV)); full, ratio = fuse_sel(sc, Am, ("L", "M", "P"))
            arms = {"FULL": full, "P_ONLY": fuse_sel(sc, Am, ("P",))[0], "L_ONLY": fuse_sel(sc, Am, ("L",))[0], "M_ONLY": fuse_sel(sc, Am, ("M",))[0]}
        d = float(np.max(np.abs(full - np.load(P11 / pk)["OEWK"]))); gate["S1"][f"{r.benchmark}/{r.series}"] = d
        if d > 1e-6: stop("S1_FULL_vs_P11_OEWK", series=r.series, maxabs=d)
        if not all(np.isfinite(x).all() for x in arms.values()): stop("nonfinite", series=r.series)
        (sd / r.benchmark).mkdir(parents=True, exist_ok=True)
        np.savez(sd / r.benchmark / f"{r.series}.npz", **arms, sc_L=sc["L"].double().cpu().numpy(), sc_M=sc["M"].double().cpu().numpy(), sc_P=sc["P"].double().cpu().numpy())
        info[f"{r.benchmark}/{r.series}"] = {"n": int(r.n_win), "s": round(time.time() - ts, 2), "ratio_L_over_P_median": float(np.median(ratio[:, 0])), "ratio_M_over_P_median": float(np.median(ratio[:, 1]))}
        print(r.benchmark, r.series, r.n_win, round(time.time() - ts, 2), flush=True)
    man = {str(q.relative_to(OUT)): sha(q) for q in sorted(sd.rglob("*.npz"))}; (OUT / "scores_manifest.json").write_text(json.dumps(man, indent=0)); (OUT / "info.json").write_text(json.dumps(info, indent=1))
    summ = {"status": "DONE", "n_scores": len(man), "encodes": 0, "S1_max": max(gate["S1"].values()), "S2_max": max(max(v.values()) for v in gate["S2"].values()),
            "scores_manifest_sha256": sha(OUT / "scores_manifest.json"), "runner_sha256": sha(__file__), "mm_score_sha256": sha(ms.__file__), "wall_s": round(time.time() - t0, 1)}
    (OUT / "gate.json").write_text(json.dumps({**summ, "detail": gate}, indent=1)); print("P11SC_SCORE_DONE", json.dumps(summ))
if __name__ == "__main__":
    main()
