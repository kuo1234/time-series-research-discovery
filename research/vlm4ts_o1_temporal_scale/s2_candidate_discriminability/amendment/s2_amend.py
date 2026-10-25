"""S2 review amendment (#20 Reviewer 6393576773), CPU only, NO new encodes. Protocol: ../S2_REVIEW_AMENDMENT.md (section A, sealed before run).

Re-runs the SEALED s2_harness.one() for the same 36 jobs (deterministic; only per-mask TP/FP/FN/M2'/coverage, no model calls),
checks parity against the committed s2_summary.json / s2_candidates.csv, then computes ONLY:
  (P0) the exact max of POOLED event F1 = 2*sum TP / sum(2TP+FP+FN) over the product of per-series 1024-mask choices (Dinkelbach,
       exact for a ratio of separable sums with positive denominators; cross-checked by bisection) vs the committed
       per-series-argmax heuristic ('ORACLE_F1', renamed PER_SERIES_ORACLE_HEURISTIC);
  (P1) per-feature conditional (within-series) permutation p-values re-centred on the null mean, with (extreme+1)/(N+1);
       the null draws replicate the sealed RNG stream exactly so the ORIGINAL p must be reproduced bit-for-bit (parity);
  (P1) phi_F1>0 vs phi_FP sign cross-tab;  (diag) per-series number of distinct (TP,FP,FN) outcomes over 1024 masks.
No feature direction, gate, alpha, K or rule is changed; no verdict is rewritten. Labels: offline evaluation only.
Usage: python s2_amend.py <RUN> <OUT> <committed_summary.json> <committed_candidates.csv>
"""
import json, pathlib, sys, importlib.util
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("h", HERE / "s2_harness.py"); h = importlib.util.module_from_spec(spec); spec.loader.exec_module(h)
K, NSUB, FEATS, NPERM, NRAND = h.K, h.NSUB, h.FEATS, h.NPERM, h.NRAND

def best_masks(rs, lam):
    tot_n = tot_d = 0.0; ms = []
    for r in rs:
        x = r["rec"]; num = 2 * x[:, 0]; den = 2 * x[:, 0] + x[:, 1] + x[:, 2]
        assert (den > 0).all(), "pooled-F1 solver requires every mask outcome to have 2TP+FP+FN > 0 (true when the series has >=1 event)"
        v = num - lam * den; m = int(np.lexsort((den, -v))[0])  # max v; tie -> smaller denominator
        ms.append(m); tot_n += num[m]; tot_d += den[m]
    return ms, (tot_n / tot_d if tot_d > 0 else 0.0), tot_n, tot_d

def exact_pooled(rs):
    lam, it = 0.0, 0
    while True:
        ms, f, _, _ = best_masks(rs, lam); it += 1
        if f <= lam + 1e-15 or it > 100: break
        lam = f
    lo, hi = 0.0, 1.0  # bisection cross-check: F feasible iff max sum(2TP - F*den) >= 0
    for _ in range(60):
        mid = (lo + hi) / 2; ms2, _, n2, d2 = best_masks(rs, mid)
        if n2 - mid * d2 >= -1e-12: lo = mid
        else: hi = mid
    return ms, lam, it, lo

def analyse_amend(res, S0, C0):
    rng = np.random.default_rng(h.SEED); rows = []
    for r in res:
        r["rec"] = np.array(r["rec"]); rec = r["rec"]; F = np.array([h.f1(*x[:3]) for x in rec])
        pF, pM, pFP = h.shapley(F), h.shapley(rec[:, 3]), h.shapley(rec[:, 1]); r["F"] = F
        for c in range(K):
            rows.append({"dataset": r["dataset"], "series": r["series"], "source": r["source"], "cand": c, "phi_F1": pF[c], "phi_M2": pM[c], "phi_FP": pFP[c], **r["feat"][c]})
    C = pd.DataFrame(rows)
    par = {"phi_max_abs_diff_vs_committed_csv": float(max((C[k].round(6) - C0[k]).abs().max() for k in ["phi_F1", "phi_M2", "phi_FP", "agree", "fcon", "ccon", "extent", "shift"]))}
    groups = {"A3_CF": lambda r: r["dataset"] == "YAHOOA3" and r["source"] == "CF", "Art_CF": lambda r: r["dataset"] == "artificialWithAnomaly",
              "AdEx_CF": lambda r: r["dataset"] == "realAdExchange", "NAB_CF": lambda r: r["dataset"] != "YAHOOA3",
              "ALL_CF": lambda r: r["source"] == "CF", "A3_SP": lambda r: r["source"] == "SP"}
    def pooled(rs, masks):
        tp = fp = fn = cov = lp = 0; m2 = []
        for r, m in zip(rs, masks):
            x = r["rec"][m]; tp += x[0]; fp += x[1]; fn += x[2]; cov += x[4]; lp += r["label_points"]; m2.append(x[3])
        return {"F1": h.f1(tp, fp, fn), "TP": int(tp), "FP": int(fp), "FN": int(fn), "M2p": float(np.mean(m2)), "coverage": float(cov / lp), "n": len(rs)}
    out = {"parity": par, "groups": {}}; diffs = []
    for g, sel in groups.items():
        rs = [r for r in res if sel(r)]
        if not rs: continue
        G0 = S0["groups"][g]; G = {}
        none, allr = pooled(rs, [0] * len(rs)), pooled(rs, [NSUB - 1] * len(rs))
        orF = [int(np.lexsort((-np.array([bin(m).count("1") for m in range(NSUB)]), r["rec"][:, 3], r["F"]))[-1]) for r in rs]
        heur = pooled(rs, orF)
        for a, b in ((none, G0["NONE"]), (allr, G0["ALL"]), (heur, G0["ORACLE_F1"])):
            diffs.append(max(abs(a[k] - b[k]) for k in ("F1", "TP", "FP", "FN")))
        ms, lam, it, lam_bis = exact_pooled(rs); ex = pooled(rs, ms)
        base = max(none["F1"], allr["F1"])
        E = [sorted(set((r["rec"][:, 0] + r["rec"][:, 2]).astype(int).tolist())) for r in rs]
        G.update({"NONE": none, "ALL": allr, "PER_SERIES_ORACLE_HEURISTIC": heur, "heuristic_gain_F1": heur["F1"] - base,
                  "EXACT_POOLED_ORACLE": ex, "exact_pooled_gain_F1": ex["F1"] - base, "dinkelbach_lambda": lam, "dinkelbach_iters": it,
                  "bisection_F": lam_bis, "n_series_mask_differs_from_heuristic": int(sum(a != b for a, b in zip(ms, orF))),
                  "events_TP_plus_FN_constant_per_series": bool(all(len(e) == 1 for e in E)),
                  "distinct_outcomes_per_series": {r["series"]: int(len({tuple(x[:3]) for x in r["rec"].astype(int).tolist()})) for r in rs}})
        Cg = C[C.series.isin([r["series"] for r in rs]) & (C.source == rs[0]["source"])]
        pos = Cg[Cg.phi_F1 > 1e-12]
        G["phiF1_pos_by_phiFP"] = {"phiF1_pos": int(len(pos)), "phiFP_pos": int((pos.phi_FP > 1e-12).sum()), "phiFP_le0": int((pos.phi_FP <= 1e-12).sum())}
        G["features"] = {}
        for ft, sgn in FEATS.items():
            e = {}
            for lab_name, mk in (("phiF1", lambda q: q.phi_F1), ("phiM2", lambda q: q.phi_M2)):
                Q = Cg[mk(Cg).abs() > 1e-12]; y = (mk(Q) > 0).astype(int).to_numpy(); x = sgn * Q[ft].to_numpy()
                a0 = h.auc(x, y); null = []; ser = Q.series.to_numpy()
                for _ in range(NPERM):
                    xp = x.copy()
                    for s_ in np.unique(ser):
                        ii = np.where(ser == s_)[0]; xp[ii] = rng.permutation(xp[ii])
                    null.append(h.auc(xp, y))
                null = np.array(null)
                if np.isfinite(a0):
                    p_orig = float((np.abs(null - 0.5) >= abs(a0 - 0.5) - 1e-12).mean()); mu = float(np.nanmean(null))
                    ext = int((np.abs(null - mu) >= abs(a0 - mu) - 1e-12).sum()); p_c = (ext + 1) / (NPERM + 1)
                else:
                    p_orig = mu = p_c = float("nan")
                p0 = G0["features"][ft][lab_name]["perm_p_two_sided"]
                diffs.append(0.0 if (np.isnan(p_orig) and (p0 is None or np.isnan(p0))) else abs(p_orig - p0))
                e[lab_name] = {"auc": a0, "null_mean": mu, "null_sd": float(np.nanstd(null)) if np.isfinite(a0) else float("nan"),
                               "p_original_centre_0.5": p_orig, "p_centred_null_mean_plus1": p_c, "n": int(len(y))}
            # consume the RNG exactly as the sealed analyse() does (median rule + random baselines) to keep the stream aligned
            masks, sizes = [], []
            for r in rs:
                fv = np.array([sgn * r["feat"][c][ft] for c in range(K)]); inc = fv >= np.median(fv)
                masks.append(int(sum(1 << c for c in range(K) if inc[c]))); sizes.append(int(inc.sum()))
            rule = pooled(rs, masks); rf = []
            for _ in range(NRAND):
                rm = [int(sum(1 << c for c in rng.choice(K, k, replace=False))) for k in sizes]; rf.append(pooled(rs, rm)["F1"])
            rmr = rule["F1"] - float(np.mean(rf)); diffs.append(abs(rmr - G0["features"][ft]["rule_minus_random_F1"]))
            e["rule_minus_random_F1_reproduced"] = rmr; G["features"][ft] = e
        out["groups"][g] = G
    par["summary_max_abs_diff"] = float(max(diffs)); par["pass"] = bool(par["phi_max_abs_diff_vs_committed_csv"] <= 1e-6 and par["summary_max_abs_diff"] <= 1e-9)
    return out

def main(RUN, OUT, S0p, C0p):
    OUT = pathlib.Path(OUT); OUT.mkdir(parents=True, exist_ok=True)
    S0 = json.loads(pathlib.Path(S0p).read_text()); C0 = pd.read_csv(C0p)
    jobs = [(d, f, "CF") for d, f in h.s1.fc.SERIES] + [("YAHOOA3", f, "SP") for f in h.s1.P0S]
    with ProcessPoolExecutor(16, initializer=h._init, initargs=(str(pathlib.Path(RUN).resolve()),)) as ex: res = list(ex.map(h.one, jobs))
    out = analyse_amend(res, S0, C0)
    out["scope"] = "CPU-only amendment; same 36 jobs; CF = FULL_MEMORY_COUNTERFACTUAL; oracles use labels and are NOT method scores; no verdict rewrite"
    (OUT / "s2_amend_summary.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({"parity": out["parity"], **{g: [round(v["NONE"]["F1"], 4), round(v["ALL"]["F1"], 4), round(v["PER_SERIES_ORACLE_HEURISTIC"]["F1"], 4), round(v["EXACT_POOLED_ORACLE"]["F1"], 4)] for g, v in out["groups"].items()}}))
    sys.exit(0 if out["parity"]["pass"] else 4)

if __name__ == "__main__":
    main(*sys.argv[1:5])
