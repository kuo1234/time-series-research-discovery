"""O1 re-audit, CPU only (#20 Reviewer 6392613184). NO model forward, NO download, NO A4 / new NAB.
Reads existing private scores and the private P0 embedding cache on kuo. Outputs aggregates only.

A  W28_APPENDIX_REPRO_GAP: evaluator matrix on EXISTING A3 (100) scores, arm A = Phase R w240, arm B = G1 w28 (240 px).
   E1 pooled repo counts, max over alpha in {.1,.01,.001}        (paper-era Table 1 method; Phase R reproduced 0.614)
   E2 pooled, paper appendix formula (TP = #detections overlapping any truth)
   E3 pooled Orion unweighted contextual
   E4 HEAD 8ab8c16 aggregate_results: per-series max over alpha of repo F1, then mean over series
   E5 per-series max-alpha, Orion, mean
   E6 finite 43-alpha grid oracle maxima (pooled and per-series) - NOT mathematical bounds; diagnostic only, never a reproduction
      (docstring corrected 2026-10-25 per Reviewer 6392875851; see o1_reaudit_exact_sweep.py for exact threshold-family sweeps)
B  PL_SCORE_MAPPING_PARITY on the 5 P0-cache series (real CLIP embeddings from the P0 run): same candidates/memory as the
   FC harness; FC mapping (cols_plain interpolation) vs P0 mapping (local_stitch_align); reproduce FC-run PL M1.
C  POSTPROCESSING_DIAGNOSTIC: (i) 5-series factorial memory {full 237, sparse 12} x mapping {global G1 stitch, P0 local, FC cols};
   (ii) same-sample check on the 20 A3 pilot series: ALWAYS full-memory (global G1 B) hybrid vs FC-run PL; (iii) raw vs EWMA
   event AUC (k=0) for A and B on A3 100.
Amendment 1 (2026-10-25): first run crashed only at the final JSON dump (tuple keys); keys stringified and C(ii)/C(iii) tables saved. No analysis change.
Usage: python o1_reaudit_cpu.py <RUN> <OUT> <FC_SERIES_ARM_CSV> [smoke]
"""
import ast, importlib.util, json, pathlib, sys
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score
HERE = pathlib.Path(__file__).resolve().parent
RUN, OUT = pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2]).resolve(); OUT.mkdir(parents=True, exist_ok=True)
FCCSV = pathlib.Path(sys.argv[3]).resolve(); SMOKE = len(sys.argv) > 4 and sys.argv[4] == "smoke"
spec = importlib.util.spec_from_file_location("fc", HERE / "g2_fc_harness.py"); fc = importlib.util.module_from_spec(spec); spec.loader.exec_module(fc)
p0, torch, mu, cv, eu, prep = fc.setup(RUN)
sys.path.insert(0, str(RUN / "orion_eval")); from orion.evaluation import contextual as oc
PRCO = RUN / "VLM4TS"; DATA = PRCO / "data" / "raw"
an = pd.read_csv(DATA / "anomalies.csv"); an = dict(zip(an["signal"], an["events"].apply(ast.literal_eval)))
meta = pd.read_csv(DATA / "datasets_multivariate.csv", header=None, names=["d", "files"])
A3ALL = [f for _, r in meta.iterrows() if r["d"].strip() == "YAHOOA3" for f in ast.literal_eval(r["files"])]
PILOT = set(fc.A3); P0S = ["A3Benchmark-TS2", "A3Benchmark-TS4", "A3Benchmark-TS5", "A3Benchmark-TS13", "A3Benchmark-TS23"]
ALPHAS = [0.1, 0.01, 0.001]; GRID = sorted(set(ALPHAS) | set(np.round(np.logspace(-4, np.log10(0.5), 40), 6).tolist()))

def series(f):
    ts = pd.read_csv(DATA / f"{f}.csv")["timestamp"].tolist(); T = len(ts)
    iv = [(int(np.searchsorted(ts, s, side="left")), int(np.searchsorted(ts, e, side="right") - 1)) for s, e in an[f]]
    lab = np.zeros(T, bool)
    for a, b in iv: lab[a:b + 1] = True
    sA = eu.align_anomaly_vector(np.load(PRCO / "results/YAHOOA3" / f / f"{f}_agg.npy"), T, 240, 60, (T - 240) // 60 + 1)
    root = RUN / ("g1_pilot" if f in PILOT else "g1_confirm") / "VLM4TS_B" / "results" / "YAHOOA3"
    sB = eu.align_anomaly_vector(np.load(root / f / f"{f}_agg.npy"), T, 28, 7, (T - 28) // 7 + 1)
    return T, iv, lab, sA, sB

def counts(score, iv, T, a):
    det = [tuple(int(v) for v in x) for x in eu.compute_detection_intervals(score, a, smoothing=True)[0]]
    ov = lambda d, t: not (d[1] < t[0] or t[1] < d[0])
    rtp = sum(sum(1 for t in iv if ov(d, t)) for d in det); fp = sum(1 for d in det if not any(ov(d, t) for t in iv))
    fn = sum(1 for t in iv if not any(ov(d, t) for d in det)); ptp = sum(1 for d in det if any(ov(d, t) for t in iv))
    _, ofp, ofn, otp = oc.contextual_confusion_matrix(iv, det, start=0, end=T - 1, weighted=False)
    return dict(rtp=rtp, ptp=ptp, fp=fp, fn=fn, otp=otp, ofp=ofp, ofn=ofn)

def f1(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0; r = tp / (tp + fn) if tp + fn else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0

def event_auc(s, iv, lab):
    out = []
    for a, b in iv:
        l = b - a + 1; em = s[a:b + 1].max(); rm = pd.Series(s).rolling(l).max().to_numpy(); bad = pd.Series(lab.astype(float)).rolling(l).max().to_numpy()
        ok = (~np.isnan(rm)) & (bad == 0); out.append(float(((rm[ok] < em).sum() + 0.5 * (rm[ok] == em).sum()) / ok.sum()) if ok.sum() else np.nan)
    return out

if SMOKE:
    T, iv, lab, sA, sB = series(P0S[0]); ck = torch.load(RUN / "g2_p0_cache" / f"{P0S[0]}.pt", weights_only=False)
    print(json.dumps({"A3_series": len(A3ALL), "T": T, "grid": len(GRID), "cache_keys": list(ck.keys()), "cache_large": list(ck["cache"]["large"].shape)})); sys.exit(0)

# ---------------- A ----------------
rows, evA = [], []
for f in A3ALL:
    T, iv, lab, sA, sB = series(f)
    for arm, s in (("A", sA), ("B", sB)):
        for a in GRID: rows.append({"series": f, "pilot": f in PILOT, "arm": arm, "alpha": a, **counts(s, iv, T, a)})
        ew = eu.compute_detection_intervals(s, 0.1, smoothing=True)[2]
        for kind, x in (("raw", s), ("ewma", ew)):
            for e in event_auc(x, iv, lab): evA.append({"series": f, "arm": arm, "score": kind, "auc": e})
C_ = pd.DataFrame(rows); C_.to_csv(OUT / "A_counts_by_series_alpha.csv", index=False)
def pooled(D, tp, fp, fn, alphas):
    best = None
    for a in alphas:
        q = D[D.alpha == a]; v = f1(q[tp].sum(), q[fp].sum(), q[fn].sum())
        if best is None or v > best[0]: best = (v, a, int(q[tp].sum()), int(q[fp].sum()), int(q[fn].sum()))
    return {"F1": round(best[0], 4), "alpha": best[1], "TP": best[2], "FP": best[3], "FN": best[4]}
def macro(D, tp, fp, fn, alphas):
    D = D[D.alpha.isin(alphas)].copy(); D["f1"] = [f1(a, b, c) for a, b, c in zip(D[tp], D[fp], D[fn])]
    return round(float(D.groupby("series").f1.max().mean()), 4)
MAT = {}
for subset, Q in (("A3_100", C_), ("pilot20", C_[C_.pilot]), ("confirm80", C_[~C_.pilot])):
    for arm in ("A", "B"):
        D = Q[Q.arm == arm]
        MAT[f"{subset}/{arm}"] = {"E1_pooled_repo_maxalpha3": pooled(D, "rtp", "fp", "fn", ALPHAS),
                                 "E2_pooled_paperformula_maxalpha3": pooled(D, "ptp", "fp", "fn", ALPHAS),
                                 "E3_pooled_orion_maxalpha3": pooled(D, "otp", "ofp", "ofn", ALPHAS),
                                 "E4_HEAD_macro_perseries_maxalpha3_repo": macro(D, "rtp", "fp", "fn", ALPHAS),
                                 "E5_macro_perseries_maxalpha3_orion": macro(D, "otp", "ofp", "ofn", ALPHAS),
                                 "E6a_ORACLE_pooled_finegrid_repo": pooled(D, "rtp", "fp", "fn", GRID),
                                 "E6b_ORACLE_macro_perseries_finegrid_repo": macro(D, "rtp", "fp", "fn", GRID)}
EA = pd.DataFrame(evA); C3 = EA.groupby(["arm", "score"]).auc.agg(["mean", lambda x: float((x >= 0.99).mean())]).round(4)
C3.columns = ["event_auc_mean", "share_top1pct"]

# ---------------- B + C(i) on 5 P0-cache series ----------------
fcrun = pd.read_csv(FCCSV); prow, frow = [], []
for f in P0S:
    T, iv, lab, sA, sB = series(f); n = (T - 28) // 7 + 1
    ck = torch.load(RUN / "g2_p0_cache" / f"{f}.pt", weights_only=False); cache, lm, mm = ck["cache"], ck["lm"], ck["mm"]
    cand = fc.candidates(sA, n); mem = fc.memory_positions(n, cand)
    vecs = {"sparse12": p0.window_vectors(p0.score_windows(cache, lm, mm, mem, cand, torch, mu, cls=f), mu),
            "full237": p0.window_vectors(p0.score_windows(cache, lm, mm, list(range(n)), cand, torch, mu, cls=f), mu)}
    m = fc.mask_of(cand, T) if hasattr(fc, "mask_of") else None
    span = np.zeros(T, bool)
    for c in cand: span[c * 7: c * 7 + 28] = True
    for memname, V in vecs.items():
        colsv = np.array([np.interp(fc.cols_plain(), np.arange(240), v) for v in V])           # FC mapping
        loc = p0.local_stitch_align(V, cand, n, T, eu)                                          # P0 mapping
        cv_pt = np.full(T, np.nan)
        for c, vv in zip(cand, colsv): cv_pt[c * 7: c * 7 + 28] = vv
        both = span & ~np.isnan(loc)
        from scipy.stats import spearmanr
        prow.append({"series": f, "memory": memname, "span_points": int(span.sum()), "p0_covered_in_span": int(both.sum()),
                     "p0_covered_outside_span": int((~span & ~np.isnan(loc)).sum()),
                     "max_abs_cols_vs_p0": float(np.nanmax(np.abs(cv_pt[both] - loc[both]))), "spearman_cols_vs_p0": float(spearmanr(cv_pt[both], loc[both])[0])})
        hyb = {"FCcols": fc.hybrid(sA, cand, colsv, "replace")}
        h = sA.copy(); mm_ = ~np.isnan(loc)
        if mm_.any() and loc[mm_].std() > 0: h[mm_] = (loc[mm_] - loc[mm_].mean()) / loc[mm_].std() * sA[mm_].std() + sA[mm_].mean()
        hyb["P0local"] = h
        if memname == "full237":
            g = np.array([sB[c * 7: c * 7 + 28] for c in cand]); hyb["G1global"] = fc.hybrid(sA, cand, g, "replace")
        for mapname, hs in hyb.items():
            frow.append({"series": f, "memory": memname, "mapping": mapname, "M1": average_precision_score(lab, hs),
                         "M2": average_precision_score(lab, eu.compute_detection_intervals(hs, 0.1, smoothing=True)[2])})
    frow.append({"series": f, "memory": "-", "mapping": "C_coarse", "M1": average_precision_score(lab, sA), "M2": average_precision_score(lab, eu.compute_detection_intervals(sA, 0.1, smoothing=True)[2])})
P, F = pd.DataFrame(prow), pd.DataFrame(frow); P.to_csv(OUT / "B_mapping_parity.csv", index=False); F.to_csv(OUT / "C_factorial_5series.csv", index=False)
rep = fcrun[(fcrun.arm == "PL") & fcrun.series.isin(P0S)].set_index("series").M1
mine = F[(F.memory == "sparse12") & (F.mapping == "FCcols")].set_index("series").M1
B_rep = {"fc_run_PL_M1": rep.round(6).to_dict(), "recomputed_from_P0_cache_FCcols_sparse12": mine.round(6).to_dict(),
         "max_abs_diff": float(np.max(np.abs(rep.reindex(mine.index) - mine)))}
# ---------------- C(ii) same-sample 20 pilot: ALWAYS full-memory global B vs FC-run PL ----------------
c2 = []
for f in fc.A3:
    T, iv, lab, sA, sB = series(f); n = (T - 28) // 7 + 1; cand = fc.candidates(sA, n)
    g = np.array([sB[c * 7: c * 7 + 28] for c in cand]); h = fc.hybrid(sA, cand, g, "replace")
    c2.append({"series": f, "M1_ALWAYS_full_global": average_precision_score(lab, h), "M2_ALWAYS_full_global": average_precision_score(lab, eu.compute_detection_intervals(h, 0.1, smoothing=True)[2]),
               "M1_B_full": average_precision_score(lab, sB), "M2_B_full": average_precision_score(lab, eu.compute_detection_intervals(sB, 0.1, smoothing=True)[2])})
C2 = pd.DataFrame(c2); fpl = fcrun[fcrun.arm.isin(["C", "PL"]) & fcrun.series.isin(fc.A3)].pivot_table(index="series", columns="arm", values=["M1", "M2"])
summ = {"A_evaluator_matrix": MAT, "C_iii_raw_vs_ewma_event_auc_A3_100": C3.reset_index().to_dict(orient="records"),
        "B_reproduce_fc_run_PL": B_rep, "B_mapping_parity_summary": {f"{a}|{b}": v for (a, b), v in P.groupby("memory")[["max_abs_cols_vs_p0", "spearman_cols_vs_p0", "p0_covered_in_span", "p0_covered_outside_span"]].agg(["min", "max"]).round(4).to_dict().items()},
        "C_i_factorial_5series_mean": F.groupby(["memory", "mapping"])[["M1", "M2"]].mean().round(4).reset_index().to_dict(orient="records"),
        "C_ii_pilot20_same_sample": {"C_coarse": {"M1": round(float(fpl["M1"]["C"].mean()), 4), "M2": round(float(fpl["M2"]["C"].mean()), 4)},
                                     "FCrun_PL_sparse_cols": {"M1": round(float(fpl["M1"]["PL"].mean()), 4), "M2": round(float(fpl["M2"]["PL"].mean()), 4)},
                                     "ALWAYS_full_global": {"M1": round(float(C2.M1_ALWAYS_full_global.mean()), 4), "M2": round(float(C2.M2_ALWAYS_full_global.mean()), 4)},
                                     "B_full_everywhere": {"M1": round(float(C2.M1_B_full.mean()), 4), "M2": round(float(C2.M2_B_full.mean()), 4)}}}
C2.to_csv(OUT / "C_ii_pilot20_always.csv", index=False); EA.to_csv(OUT / "C_iii_event_auc_raw_ewma.csv", index=False)
(OUT / "o1_reaudit_summary.json").write_text(json.dumps(summ, indent=1, default=float)); print(json.dumps(summ, indent=1, default=float)[:6000])
