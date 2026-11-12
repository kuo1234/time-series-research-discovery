"""PAPER11-MA-P0 scorer (PAPER11_MA_P0_PROTOCOL.md). LABEL-FREE, 0 CLIP encode (reads frozen Paper11-C tokens only).
Arms (mm_score.py semantics unchanged; ostat 'med' = torch.median lower median; k_eff = min(k, |V_i|) as in ostat):
  AP_med_self, AP_k3_self (V = {j != i}); AP_k3_ovl (= OEWK), AP_k1_ovl, AP_med_ovl (V = {|i-j| > 3}); AP_k1_self (supplementary).
  M0 = saved FIXED (Paper11 convention) is taken in the metrics stage from the ViT npz, not recomputed here.
Sources:
  REUSE245 (A3, A4, NAB x5): MM-2 hash-verified score archive (all arms present); gate AP_k3_ovl == Paper11-C OEWK (<= 1e-6).
  NEW247 (A1, A2, MSL, SMAP): computed here from Paper11-C tokens ($RUN/p11_tokens_w240, sha vs token_manifest.json).
Gates (TECH_STOP on first failure):
  MA0 sha: Paper11 token/score manifests, MM-2 manifest; scope = 492 (245 reuse + 247 new).
  MA1 runner equivalence: recompute all 6 AP arms from tokens for 2 A3 + 1 NAB (mmd tokens) + 2 A4 (Paper11 tokens) vs MM-2 vectors, max|d| <= 1e-6.
  MA2 every reused series: MM-2 AP_k3_ovl vs Paper11 OEWK <= 1e-6.   MA3 every new series: AP_k3_ovl vs Paper11 OEWK <= 1e-6.
Smoke (P11MA_SMOKE=1): MA1 only; no claim; prints parity.
Usage: python p11ma_score.py <RUN> <OUT> <P11_SCORE_DIR> <MM2_OUT_DIR> <series_manifest.csv>"""
import hashlib, json, os, pathlib, sys, time
import numpy as np, pandas as pd, torch
RUN, OUT, P11, MM2, MANCSV = (pathlib.Path(a).resolve() for a in sys.argv[1:6])
HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); import p11_common as pc
sys.argv = [sys.argv[0], str(RUN), str(OUT), str(OUT)]; import mm_score as ms
SMOKE = os.environ.get("P11MA_SMOKE") == "1"; G = {"NAB_Art": "NABDEV", "NAB_AdEx": "NABDEV", "NAB_AWS": "NABU", "NAB_Traffic": "NABU", "NAB_Tweets": "NABU", "A3": "A3", "A4": "A4"}
ARMS = {"AP_med_self": ("self", "med"), "AP_k3_self": ("self", "k3"), "AP_k1_self": ("self", "k1"), "AP_k3_ovl": ("ovl", "k3"), "AP_k1_ovl": ("ovl", "k1"), "AP_med_ovl": ("ovl", "med")}
NEWB = ("A1", "A2", "MSL", "SMAP")
def sha(p): return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def stop(why, **kw):
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "gate.json").write_text(json.dumps({"status": "TECH_STOP", "why": why, **kw}, indent=1, default=str))
    print("TECH_STOP", why, json.dumps(kw, default=str)[:600], flush=True); sys.exit(7)
def token_path(b, f): return (RUN / "mmd_tokens_w240" / G[b] / f"{f}.pt") if b in G and b != "A4" else (RUN / "p11_tokens_w240" / b / f"{f}.pt")
def arms_from_tokens(P):
    n = P.shape[0]; L, M, Lm, Mm = ms.multi_scale_aggregation(P, 16, ms.MASK); Z = {"L": L, "M": M, "P": P}
    sets = {"self": [[j for j in range(n) if j != i] for i in range(n)], "ovl": pc.vsets(n)}; sc = {a: {} for a in ARMS}
    for s, z in Z.items():
        Dt = ms.pairdist(z)
        for a, (ex, q) in ARMS.items(): sc[a][s] = ms.ostat(Dt, sets[ex], q)
        del Dt
    Am = {"L": ms.member(Lm), "M": ms.member(Mm)}
    return {a: np.asarray(ms.fuse(v, Am), dtype=np.float64) for a, v in sc.items()}, sum(len(v) < 3 for v in sets["ovl"])
def ma1(M):
    pick = pd.concat([M[M.benchmark == "A3"].sort_values("series").head(2), M[M.benchmark == "NAB_Art"].head(1), M[M.benchmark == "A4"].sort_values("series").head(2)])
    out = {}
    for r in pick.itertuples():
        with torch.no_grad(): v, _ = arms_from_tokens(torch.load(token_path(r.benchmark, r.series)).to(ms.DEV))
        z = np.load(MM2 / "scores" / G[r.benchmark] / f"{r.series}.npz")
        out[f"{r.benchmark}/{r.series}"] = {a: float(np.max(np.abs(v[a] - z[a]))) for a in ARMS}
    return out
def main():
    t0 = time.time(); OUT.mkdir(parents=True, exist_ok=True); M = pd.read_csv(MANCSV)
    if SMOKE:
        par = ma1(M); ok = all(max(d.values()) <= 1e-6 for d in par.values()); print("P11MA_SMOKE_DONE", "pass" if ok else "FAIL", json.dumps(par), round(time.time() - t0, 1)); return
    claim = RUN / "p11ma_score.claim"
    if claim.exists(): print("P11MA_ALREADY_RUN"); sys.exit(2)
    sm = json.load(open(P11 / "scores_manifest.json")); tm = json.load(open(P11 / "token_manifest.json")); mm2m = json.load(open(MM2 / "scores_manifest.json"))
    reuse = M[M.benchmark.isin(list(G))]; new = M[M.benchmark.isin(NEWB)]
    if len(M) != 492 or len(reuse) != 245 or len(new) != 247: stop("scope", reuse=len(reuse), new=len(new))
    if sha(P11 / "scores_manifest.json") != "db0b4c147b90b6b6b35d6a49f82d3649f5145d6141a802a405b7b4b14da1e883" or sha(MM2 / "scores_manifest.json") != "0d7b71b1b156c7459784eb58bbe3a31d550f99301bce5029c4c398ebc9c05732":
        stop("MA0_manifest_sha")
    claim.write_text(time.strftime("%FT%TZ", time.gmtime())); gate = {"MA1": ma1(M), "MA2": {}, "MA3": {}}; info = {}; sd = OUT / "scores"
    if max(max(d.values()) for d in gate["MA1"].values()) > 1e-6: stop("MA1_runner_equivalence", detail=gate["MA1"])
    for r in reuse.itertuples():
        k = f"scores/{G[r.benchmark]}/{r.series}.npz"; pk = f"scores/{r.benchmark}/{r.series}.npz"
        if sha(MM2 / k) != mm2m[k] or sha(P11 / pk) != sm[pk]: stop("MA0_file_sha", series=r.series)
        z = np.load(MM2 / k); d = float(np.max(np.abs(z["AP_k3_ovl"] - np.load(P11 / pk)["OEWK"]))); gate["MA2"][f"{r.benchmark}/{r.series}"] = d
        if d > 1e-6: stop("MA2_reuse_vs_P11_OEWK", series=r.series, maxabs=d)
        (sd / r.benchmark).mkdir(parents=True, exist_ok=True); np.savez(sd / r.benchmark / f"{r.series}.npz", **{a: z[a] for a in ARMS}); info[f"{r.benchmark}/{r.series}"] = {"source": "MM2"}
    for r in new.itertuples():
        tp = token_path(r.benchmark, r.series); pk = f"scores/{r.benchmark}/{r.series}.npz"
        if sha(tp) != tm[f"{r.benchmark}/{r.series}"] or sha(P11 / pk) != sm[pk]: stop("MA0_token_sha", series=r.series)
        ts = time.time()
        with torch.no_grad(): v, nfb = arms_from_tokens(torch.load(tp).to(ms.DEV))
        d = float(np.max(np.abs(v["AP_k3_ovl"] - np.load(P11 / pk)["OEWK"]))); gate["MA3"][f"{r.benchmark}/{r.series}"] = d
        if d > 1e-6: stop("MA3_new_vs_P11_OEWK", series=r.series, maxabs=d)
        if not all(np.isfinite(x).all() for x in v.values()): stop("nonfinite", series=r.series)
        (sd / r.benchmark).mkdir(parents=True, exist_ok=True); np.savez(sd / r.benchmark / f"{r.series}.npz", **v)
        info[f"{r.benchmark}/{r.series}"] = {"source": "tokens", "n": int(r.n_win), "s": round(time.time() - ts, 2), "q_kfallback": int(nfb)}; print(r.benchmark, r.series, r.n_win, round(time.time() - ts, 2), flush=True)
    man = {str(q.relative_to(OUT)): sha(q) for q in sorted(sd.rglob("*.npz"))}; (OUT / "scores_manifest.json").write_text(json.dumps(man, indent=0)); (OUT / "info.json").write_text(json.dumps(info, indent=1))
    summ = {"status": "DONE", "n_scores": len(man), "reuse": len(reuse), "new": len(new), "encodes": 0, "MA1_max": max(max(d.values()) for d in gate["MA1"].values()),
            "MA2_max": max(gate["MA2"].values()), "MA3_max": max(gate["MA3"].values()), "k_fallback": {k: v["q_kfallback"] for k, v in info.items() if v.get("q_kfallback")},
            "scores_manifest_sha256": sha(OUT / "scores_manifest.json"), "runner_sha256": sha(__file__), "mm_score_sha256": sha(ms.__file__), "wall_s": round(time.time() - t0, 1)}
    (OUT / "gate.json").write_text(json.dumps({**summ, "detail": gate}, indent=1)); print("P11MA_SCORE_DONE", json.dumps(summ))
if __name__ == "__main__":
    main()
