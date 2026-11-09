"""PAPER11-C GPU scorer (PAPER11_C_BENCH_PROTOCOL_v1.md). LABEL-FREE: never opens anomalies.csv.
Arms per series (one token cache): M0 (upstream median reference, = FIXED), OEWK (= MM-D AP_k3_ovl: cosine, k3, |i-j|>3),
C (OEWK on per-series/per-scale centred tokens: X - mean(X_s), then the same L2-normalised pairdist; identical to M-G0 transform('C')).
k_eff = min(3, |V_i|) exactly as mm_score.ostat computes (engineering fallback, pre-registered; only YAHOOA1_real_54/_62 have |V_i| < 3).
Reuse series (NAB x5, A3): OEWK/C are the sealed M-G0 vectors ('cos', 'C'), sha-checked against mg0_vectors_manifest.json; no encode.
New series (A1, A2, A4, MSL, SMAP; 17,140 windows): encode the saved line images once, save fp32 tokens (sha256), score.
Gates (TECH_STOP on first failure, all before any label exists in this pipeline):
  G0 manifest: image / ViT npz sha256 == p11_series_manifest.csv; new-window total == 17,140.
  G1 encode equivalence: re-encode the first 2 A3 series (sorted) and compare with mmd_tokens_w240: max|d| <= 1e-5.
  G2 runner equivalence: recompute OEWK and C from cached tokens for those 2 A3 series: vs M-G0 vectors max|d| <= 1e-6.
  G3 every new series: M0 vs saved FIXED max|d| <= 1e-5 (Amendment 1; was 1e-6; every per-series value is written to gate.json).
  G4 A4: OEWK vs MM-2 AP_k3_ovl and M0 vs MM-2 M0 (label-free stitched vectors, manifest-checked) max|d| <= 1e-6.
Smoke (P11_SMOKE=1): no claim, no encode; runs G2 on 2 A3 + 1 NABDEV + 1 NABU reuse series from cached tokens; prints parity only.
Usage: python p11_score.py <RUN> <OUT> <TOKNEW> <MM2_OUT_DIR> <series_manifest.csv> <mg0_vectors_manifest.json>   (absolute paths)"""
import hashlib, json, os, pathlib, sys, time
import numpy as np, pandas as pd, torch
A = [pathlib.Path(a).resolve() for a in sys.argv[1:7]]; RUN, OUT, TOKNEW, MM2, MANCSV, VMAN = A
HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); import p11_common as pc
sys.argv = [sys.argv[0], str(RUN), str(OUT), str(OUT)]; import mm_score as ms          # parses argv[1:4], chdirs to upstream src
SMOKE = os.environ.get("P11_SMOKE") == "1"; NEW_CAP = 17140; MMDTOK = RUN / "mmd_tokens_w240"; MG0V = RUN / "mg0_20261107" / "vectors"
GROUP_OF = {"NAB_Art": "NABDEV", "NAB_AdEx": "NABDEV", "NAB_AWS": "NABU", "NAB_Traffic": "NABU", "NAB_Tweets": "NABU", "A3": "A3"}
def sha(p): return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def stop(why, **kw):
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "gate.json").write_text(json.dumps({"status": "TECH_STOP", "why": why, **kw}, indent=1, default=str))
    print("TECH_STOP", why, json.dumps(kw, default=str)[:600], flush=True); sys.exit(7)
def arms_from_tokens(P):
    n = P.shape[0]; L, M, Lm, Mm = ms.multi_scale_aggregation(P, 16, ms.MASK); Z = {"L": L, "M": M, "P": P}
    ids = list(range(n)); V = pc.vsets(n); sc = {"M0": {}, "OEWK": {}, "C": {}}
    for s, z in Z.items():
        sc["M0"][s] = ms.medref(z, [ids] * n)
        Dt = ms.pairdist(z); sc["OEWK"][s] = ms.ostat(Dt, V, "k3"); del Dt
        X = z.reshape(-1, z.shape[-1]).double().cpu().numpy(); N = z.shape[1]; Y = X - X.mean(0)
        if not (np.isfinite(Y).all() and (np.linalg.norm(Y, axis=1) > 1e-12).all()): stop("C_invalid_tokens", scale=s)
        zt = torch.from_numpy(Y.astype(np.float32)).view(n, N, -1).to(ms.DEV)
        Dt = ms.pairdist(zt); sc["C"][s] = ms.ostat(Dt, V, "k3"); del Dt, zt
    Am = {"L": ms.member(Lm), "M": ms.member(Mm)}
    return {a: np.asarray(ms.fuse(v, Am), dtype=np.float64) for a, v in sc.items()}, sum(len(v) < 3 for v in V)
def g2(M, rows):
    out = {}
    for r in rows.itertuples():
        G = GROUP_OF[r.benchmark]; P = torch.load(MMDTOK / G / f"{r.series}.pt").to(ms.DEV)
        with torch.no_grad(): v, _ = arms_from_tokens(P)
        old = np.load(MG0V / G / f"{r.series}.npz"); ref = np.load(pc.paths(RUN, r.benchmark, r.series)["vit"])
        out[f"{G}/{r.series}"] = {"OEWK_vs_mg0cos": float(np.max(np.abs(v["OEWK"] - old["cos"]))), "C_vs_mg0C": float(np.max(np.abs(v["C"] - old["C"]))),
                                  "M0_vs_FIXED": float(np.max(np.abs(v["M0"] - ref["FIXED"])))}
    return out
def main():
    t0 = time.time(); OUT.mkdir(parents=True, exist_ok=True); M = pd.read_csv(MANCSV); vman = json.load(open(VMAN))
    if SMOKE:
        pick = pd.concat([M[M.benchmark == "A3"].sort_values("series").head(2), M[M.benchmark == "NAB_Art"].head(1), M[M.benchmark == "NAB_Traffic"].head(1)])
        par = g2(M, pick); ok = all(max(d.values()) <= 1e-6 for d in par.values())
        print("P11_SMOKE_DONE", "pass" if ok else "FAIL", json.dumps(par), "wall", round(time.time() - t0, 1)); return
    claim = RUN / "p11_score.claim"
    if claim.exists(): print("P11_ALREADY_RUN"); sys.exit(2)
    new = M[~M.reuse]; reuse = M[M.reuse]
    if int(new.n_win.sum()) != NEW_CAP or len(new) != 347 or len(reuse) != 145: stop("scope_mismatch", new=int(new.n_win.sum()))
    bad = [f"{r.benchmark}/{r.series}" for r in M.itertuples() if sha(pc.paths(RUN, r.benchmark, r.series)["vit"]) != r.vit_npz_sha
           or (not r.reuse and sha(pc.paths(RUN, r.benchmark, r.series)["img"]) != r.img_sha)]
    if bad: stop("G0_sha", bad=bad[:10])
    claim.write_text(time.strftime("%FT%TZ", time.gmtime())); sd = OUT / "scores"; info, gate, tman = {}, {"G1": {}, "G2": {}, "G3": {}, "G4": {}}, {}
    clip = ms.CLIP_AD(model_name="ViT-B-16-plus-240", device=ms.DEV).eval()
    a3 = reuse[reuse.benchmark == "A3"].sort_values("series").head(2)
    for r in a3.itertuples():                                                    # G1 encode equivalence
        imgs = np.load(pc.paths(RUN, "A3", r.series)["img"], mmap_mode="r")
        with torch.no_grad(): P = ms.vit_tokens(clip.model, imgs).cpu()
        d = float((P - torch.load(MMDTOK / "A3" / f"{r.series}.pt")).abs().max()); gate["G1"][r.series] = d
        if d > 1e-5: stop("G1_encode_equivalence", series=r.series, maxabs=d)
    gate["G2"] = g2(M, a3)
    if max(max(v.values()) for v in gate["G2"].values()) > 1e-6: stop("G2_runner_equivalence", detail=gate["G2"])
    for r in reuse.itertuples():                                                 # reuse: sealed M-G0 vectors
        G = GROUP_OF[r.benchmark]; vp = MG0V / G / f"{r.series}.npz"
        if sha(vp) != vman[f"{G}/{r.series}"] or sha(vp) != r.mg0_vector_sha: stop("reuse_vector_sha", series=r.series)
        z = np.load(vp); (sd / r.benchmark).mkdir(parents=True, exist_ok=True)
        np.savez(sd / r.benchmark / f"{r.series}.npz", OEWK=z["cos"], C=z["C"]); info[f"{r.benchmark}/{r.series}"] = dict(source="mg0_vectors", n=int(r.n_win))
    mm2m = json.load(open(MM2 / "scores_manifest.json")); enc = 0
    for r in new.itertuples():
        p = pc.paths(RUN, r.benchmark, r.series); imgs = np.load(p["img"], mmap_mode="r"); n = imgs.shape[0]
        if n != r.n_win or enc + n > NEW_CAP: stop("encode_cap", series=r.series)
        ts = time.time()
        with torch.no_grad():
            P = ms.vit_tokens(clip.model, imgs); torch.cuda.synchronize(); te = time.time() - ts; enc += n
            (TOKNEW / r.benchmark).mkdir(parents=True, exist_ok=True); tp = TOKNEW / r.benchmark / f"{r.series}.pt"; torch.save(P.cpu(), tp); tman[f"{r.benchmark}/{r.series}"] = sha(tp)
            v, nfb = arms_from_tokens(P)
        ref = np.load(p["vit"]); g3 = float(np.max(np.abs(v["M0"] - ref["FIXED"]))); gate["G3"][f"{r.benchmark}/{r.series}"] = g3
        if g3 > 1e-5: stop("G3_M0_vs_FIXED", series=r.series, maxabs=g3)        # Amendment 1 (A1-1): 1e-6 -> 1e-5
        if r.benchmark == "A4":
            k = f"scores/A4/{r.series}.npz"
            if sha(MM2 / k) != mm2m[k]: stop("G4_mm2_sha", series=r.series)
            o = np.load(MM2 / k); g4 = {"OEWK_vs_MM2": float(np.max(np.abs(v["OEWK"] - o["AP_k3_ovl"]))), "M0_vs_MM2": float(np.max(np.abs(v["M0"] - o["M0"])))}
            gate["G4"][r.series] = g4
            if max(g4.values()) > 1e-6: stop("G4_A4_vs_MM2", series=r.series, **g4)
        if not all(np.isfinite(x).all() for x in v.values()): stop("nonfinite_scores", series=r.series)
        (sd / r.benchmark).mkdir(parents=True, exist_ok=True); np.savez(sd / r.benchmark / f"{r.series}.npz", **v)
        info[f"{r.benchmark}/{r.series}"] = dict(source="encoded", n=int(n), encode_s=round(te, 3), arms_s=round(time.time() - ts - te, 3), q_kfallback=int(nfb))
        print(r.benchmark, r.series, n, round(time.time() - ts, 2), flush=True)
    (OUT / "token_manifest.json").write_text(json.dumps(tman, indent=0)); (OUT / "info.json").write_text(json.dumps(info, indent=1))
    sm = {str(q.relative_to(OUT)): sha(q) for q in sorted(sd.rglob("*.npz"))}; (OUT / "scores_manifest.json").write_text(json.dumps(sm, indent=0))
    summ = {"status": "DONE", "encodes_new": enc, "encodes_G1": int(a3.n_win.sum()), "n_scores": len(sm), "G1_max": max(gate["G1"].values()),
            "G2_max": max(max(v.values()) for v in gate["G2"].values()), "G3_max": max(gate["G3"].values()),
            "G4_max": max(max(v.values()) for v in gate["G4"].values()), "k_fallback_queries": {k: v["q_kfallback"] for k, v in info.items() if v.get("q_kfallback")},
            "scores_manifest_sha256": sha(OUT / "scores_manifest.json"), "runner_sha256": sha(__file__), "mm_score_sha256": sha(ms.__file__), "wall_s": round(time.time() - t0, 1)}
    (OUT / "gate.json").write_text(json.dumps({**summ, "detail": gate}, indent=1)); print("P11_SCORE_DONE", json.dumps(summ))
if __name__ == "__main__":
    main()
