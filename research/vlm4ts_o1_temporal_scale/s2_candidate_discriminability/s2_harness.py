"""S2 candidate-level discriminability diagnostic, CPU only (#20 Reviewer 6393386729). Protocol: S2_DIAGNOSTIC_PROTOCOL.md.

Question: among the same K=10 coarse top-K candidates, is there a LABEL-BLIND candidate-level signal that predicts whether refining a
candidate improves alerts (event F1 at fixed alpha) without adding false alarms?
For every series and every one of the 2^10 = 1024 refine subsets (REP merge = status quo, moment matching over the refined union;
alert path = upstream EWMA span floor(0.01T); detection = upstream compute_detection_intervals at alpha 0.01) we compute Orion
unweighted TP/FP/FN, M2' (AUPRC of the EWMA score) and event-point coverage. Labels are used ONLY for (i) non-deployable oracle
ceilings and (ii) exact per-candidate Shapley values phi (diagnostic targets). Five label-blind features with PRE-FIXED directions:
  agree   Spearman(s_A, f) on the candidate span                      (+)
  fcon    fine peak contrast (max f - median f) / MAD f on the span    (+)
  ccon    coarse confidence (max_span s_A - median s_A) / MAD s_A      (+)   <- confidence-based deferral baseline
  extent  length of the s_A > mean+2std run containing argmax_span s_A (-)
  shift   |argmax_span f - argmax_span s_A| in points                  (-)
Sources: CF = G1 full-reference w28 on candidate spans (FULL_MEMORY_COUNTERFACTUAL) for A3 pilot20 + NAB Art6/AdEx5;
         SP = real sparse m=12 PL (P0 cache) for A3 TS2/4/5/13/23 (descriptive, n=5).
Usage: python s2_harness.py preflight|run <RUN> <OUT>
"""
import json, pathlib, sys, importlib.util
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
S1F = HERE / "s1_harness.py" if (HERE / "s1_harness.py").exists() else HERE.parent / "s1_score_to_alert" / "s1_harness.py"
spec = importlib.util.spec_from_file_location("s1", S1F); s1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s1)
K, NSUB, ALPHA = 10, 1024, 0.01
FEATS = {"agree": +1, "fcon": +1, "ccon": +1, "extent": -1, "shift": -1}
SEED, NPERM, NRAND = 20261025, 2000, 2000
_G = {}

def _init(run):
    run = pathlib.Path(run)
    p0, torch, mu, cv, eu, prep = s1.fc.setup(run)
    sys.path.insert(0, str(run / "orion_eval")); from orion.evaluation import contextual as oc
    _G.update(run=run, p0=p0, torch=torch, mu=mu, eu=eu, prep=prep, oc=oc)

def features(sA, vals, cand):
    from scipy.stats import spearmanr
    med, mad = np.median(sA), np.median(np.abs(sA - np.median(sA))) + 1e-12
    thr = sA.mean() + 2 * sA.std(); above = sA > thr; out = []
    for c, f in zip(cand, vals):
        sp = slice(c * 7, c * 7 + 28); a = sA[sp]
        rho = spearmanr(a, f)[0]; rho = 0.0 if not np.isfinite(rho) else float(rho)
        fm = np.median(f); fmad = np.median(np.abs(f - fm)) + 1e-12
        t = c * 7 + int(np.argmax(a)); L = 0
        if above[t]:
            lo, hi = t, t
            while lo > 0 and above[lo - 1]: lo -= 1
            while hi < len(sA) - 1 and above[hi + 1]: hi += 1
            L = hi - lo + 1
        out.append({"agree": rho, "fcon": float((f.max() - fm) / fmad), "ccon": float((a.max() - med) / mad), "extent": float(L),
                    "shift": float(abs(int(np.argmax(f)) - int(np.argmax(a))))})
    return out

def one(job):
    d, f, src = job
    from sklearn.metrics import average_precision_score
    eu, oc = _G["eu"], _G["oc"]
    si = s1.inputs(_G["run"], d, f, eu, _G["prep"]); T, iv, lab, sA, sB, cand = si["T"], si["iv"], si["lab"], si["sA"], si["sB"], si["cand"]
    vals = si["CF"] if src == "CF" else s1.sparse_vals(_G["run"], f, si, _G["p0"], _G["torch"], _G["mu"])
    span = max(1, int(T * 0.01)); rec = np.zeros((NSUB, 5))
    for mask in range(NSUB):
        idx = [i for i in range(K) if (mask >> i) & 1]
        h = s1.merge("REP", sA, sB, [cand[i] for i in idx], vals[idx]) if idx else sA.copy()
        a = pd.Series(h).ewm(span=span).mean().values
        det = [tuple(int(x) for x in z) for z in eu.compute_detection_intervals(h, ALPHA, smoothing=True)[0]]
        _, ofp, ofn, otp = oc.contextual_confusion_matrix(iv, det, start=0, end=T - 1, weighted=False)
        dm = np.zeros(T, bool)
        for p_, q_ in det: dm[p_:q_ + 1] = True
        rec[mask] = [otp, ofp, ofn, average_precision_score(lab, a), (dm & lab).sum()]
    return {"dataset": d, "series": f, "source": src, "rec": rec.tolist(), "feat": features(sA, vals, cand), "label_points": int(lab.sum()), "events": len(iv)}

def f1(tp, fp, fn): return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0

def shapley(v):
    from math import factorial
    w = np.array([factorial(s) * factorial(K - s - 1) / factorial(K) for s in range(K)]); pc = np.array([bin(m).count("1") for m in range(NSUB)])
    phi = np.zeros(K)
    for c in range(K):
        m0 = np.array([m for m in range(NSUB) if not (m >> c) & 1]); phi[c] = float(np.sum(w[pc[m0]] * (v[m0 | (1 << c)] - v[m0])))
    return phi

def auc(x, y):
    from scipy.stats import rankdata
    r = rankdata(x); n1 = y.sum(); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else np.nan

def analyse(res, OUT):
    rng = np.random.default_rng(SEED); rows = []
    for r in res:
        r["rec"] = np.array(r["rec"]); rec = r["rec"]; F = np.array([f1(*x[:3]) for x in rec])
        vF, vM, vFP = F, rec[:, 3], rec[:, 1]
        pF, pM, pFP = shapley(vF), shapley(vM), shapley(vFP)
        r["F"] = F
        for c in range(K):
            rows.append({"dataset": r["dataset"], "series": r["series"], "source": r["source"], "cand": c, "phi_F1": pF[c], "phi_M2": pM[c], "phi_FP": pFP[c], **r["feat"][c]})
    C = pd.DataFrame(rows); C.round(6).to_csv(OUT / "s2_candidates.csv", index=False)
    groups = {"A3_CF": lambda r: r["dataset"] == "YAHOOA3" and r["source"] == "CF", "Art_CF": lambda r: r["dataset"] == "artificialWithAnomaly",
              "AdEx_CF": lambda r: r["dataset"] == "realAdExchange", "NAB_CF": lambda r: r["dataset"] != "YAHOOA3",
              "ALL_CF": lambda r: r["source"] == "CF", "A3_SP": lambda r: r["source"] == "SP"}
    def pooled(rs, masks):
        tp = fp = fn = cov = lp = 0; m2 = []
        for r, m in zip(rs, masks):
            x = r["rec"][m]; tp += x[0]; fp += x[1]; fn += x[2]; cov += x[4]; lp += r["label_points"]; m2.append(x[3])
        return {"F1": f1(tp, fp, fn), "TP": int(tp), "FP": int(fp), "FN": int(fn), "M2p": float(np.mean(m2)), "coverage": float(cov / lp), "n": len(rs)}
    S = {"groups": {}}
    for g, sel in groups.items():
        rs = [r for r in res if sel(r)]
        if not rs: continue
        G = {"NONE": pooled(rs, [0] * len(rs)), "ALL": pooled(rs, [NSUB - 1] * len(rs))}
        orF = [int(np.lexsort((-np.array([bin(m).count("1") for m in range(NSUB)]), r["rec"][:, 3], r["F"]))[-1]) for r in rs]
        orM = [int(np.argmax(r["rec"][:, 3])) for r in rs]
        G["ORACLE_F1"] = pooled(rs, orF); G["ORACLE_M2"] = pooled(rs, orM)
        G["ceiling_gain_F1"] = G["ORACLE_F1"]["F1"] - max(G["NONE"]["F1"], G["ALL"]["F1"])
        Cg = C[C.series.isin([r["series"] for r in rs]) & (C.source == rs[0]["source"])]
        G["label_balance_phiF1"] = {"pos": int((Cg.phi_F1 > 1e-12).sum()), "neg": int((Cg.phi_F1 < -1e-12).sum()), "zero": int((Cg.phi_F1.abs() <= 1e-12).sum())}
        G["features"] = {}
        for ft, sgn in FEATS.items():
            e = {}
            for lab_name, mk in (("phiF1", lambda q: q.phi_F1), ("phiM2", lambda q: q.phi_M2)):
                Q = Cg[mk(Cg).abs() > 1e-12]; y = (mk(Q) > 0).astype(int).to_numpy(); x = sgn * Q[ft].to_numpy()
                a0 = auc(x, y); null = []
                ser = Q.series.to_numpy()
                for _ in range(NPERM):
                    xp = x.copy()
                    for s_ in np.unique(ser):
                        ii = np.where(ser == s_)[0]; xp[ii] = rng.permutation(xp[ii])
                    null.append(auc(xp, y))
                null = np.array(null); p = float((np.abs(null - 0.5) >= abs(a0 - 0.5) - 1e-12).mean()) if np.isfinite(a0) else np.nan
                e[lab_name] = {"auc": a0, "perm_p_two_sided": p, "n": int(len(y))}
            masks, sizes = [], []
            for r in rs:
                fv = np.array([sgn * r["feat"][c][ft] for c in range(K)]); inc = fv >= np.median(fv)
                masks.append(int(sum(1 << c for c in range(K) if inc[c]))); sizes.append(int(inc.sum()))
            rule = pooled(rs, masks); rnd = []
            for _ in range(NRAND):
                rm = [int(sum(1 << c for c in rng.choice(K, k, replace=False))) for k in sizes]; rnd.append(pooled(rs, rm))
            rf = np.array([x["F1"] for x in rnd]); rm2 = np.array([x["M2p"] for x in rnd])
            e["median_rule"] = rule; e["random_same_size"] = {"F1_mean": float(rf.mean()), "F1_p2.5": float(np.percentile(rf, 2.5)), "F1_p97.5": float(np.percentile(rf, 97.5)),
                                                              "M2p_mean": float(rm2.mean()), "rule_F1_percentile": float((rf < rule["F1"]).mean())}
            e["rule_minus_random_F1"] = rule["F1"] - float(rf.mean())
            G["features"][ft] = e
        S["groups"][g] = G
    A3, NB, AL = S["groups"]["A3_CF"], S["groups"]["NAB_CF"], S["groups"]["ALL_CF"]
    ceiling = bool(A3["ceiling_gain_F1"] >= 0.05 and NB["ceiling_gain_F1"] >= 0.05)
    passing = [ft for ft in FEATS if AL["features"][ft]["phiF1"]["perm_p_two_sided"] < 0.01 and AL["features"][ft]["phiF1"]["auc"] > 0.5
               and A3["features"][ft]["rule_minus_random_F1"] >= 0.02 and NB["features"][ft]["rule_minus_random_F1"] >= 0.02]
    if not ceiling or not passing: verdict = "S2_NOT_IDENTIFIABLE_STOP"
    elif passing == ["ccon"]: verdict = "S2_CONFIDENCE_DEFERRAL_ONLY"
    else: verdict = "S2_DISCRIMINABLE:" + ",".join(ft for ft in passing if ft != "ccon")
    S.update({"verdict": verdict, "ceiling_gate": ceiling, "passing_features": passing,
              "scope": "CPU-only diagnostic; CF = FULL_MEMORY_COUNTERFACTUAL; oracle uses labels and is NOT a method score; exploration sets only"})
    (OUT / "s2_summary.json").write_text(json.dumps(S, indent=1, default=float)); print(json.dumps({"verdict": verdict, "ceiling": ceiling, "passing": passing}))

def main(mode, RUN, OUT):
    RUN, OUT = pathlib.Path(RUN).resolve(), pathlib.Path(OUT).resolve(); OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(d, f, "CF") for d, f in s1.fc.SERIES] + [("YAHOOA3", f, "SP") for f in s1.P0S]
    if mode == "preflight":
        _init(RUN); eu = _G["eu"]; out = []
        for d, f, src in jobs:
            si = s1.inputs(RUN, d, f, eu, _G["prep"]); vals = si["CF"] if src == "CF" else s1.sparse_vals(RUN, f, si, _G["p0"], _G["torch"], _G["mu"])
            ft = features(si["sA"], vals, si["cand"])
            out.append({"series": f, "source": src, "K": len(si["cand"]), "vals_shape": list(vals.shape), "feat_finite": bool(all(np.isfinite(list(x.values())).all() for x in ft))})
        ok = all(o["K"] == K and o["feat_finite"] and o["vals_shape"] == [K, 28] for o in out)
        (OUT / "s2_preflight.json").write_text(json.dumps({"jobs": out, "pass": ok}, indent=1)); print(json.dumps({"pass": ok, "n": len(out)})); sys.exit(0 if ok else 3)
    with ProcessPoolExecutor(16, initializer=_init, initargs=(str(RUN),)) as ex: res = list(ex.map(one, jobs))
    analyse(res, OUT)

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
