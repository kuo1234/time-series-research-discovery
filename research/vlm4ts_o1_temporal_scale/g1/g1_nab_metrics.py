"""G1 NAB descriptive guardrail metrics (sealed with G1_NAB_GUARDRAIL_PROTOCOL.md; #20 Reviewer 6385145648).

Arms A (w240, Phase R scores) vs B (w28, full-width stretch) on artificialWithAnomaly (6) and realAdExchange (5).
Reuses the sealed pilot helpers (g1_pilot_metrics.py). Same metrics/mask/alphas/evaluators as the A3 confirm.
modes:
  det   <phase_r_co> <adet_co> <out>   A spot-check: art_daily_flatmiddle, exchange-2_cpc_results; max|dscore| <= 1e-4 and
                                        identical TP/FP/FN at all alphas; exit 0/5 (5 -> G1N_TECH_FAIL, no fallback rerun).
  final <phase_r_co> <b_co> <out>       per-series + per-dataset results and guardrail verdict.
GUARDRAIL (pre-registered): for EACH dataset, macro dM1(B-A) (full-length raw AUPRC) < -0.02 -> G1N_GUARDRAIL_FAIL
  (no claim of a universal fixed short window; the A3 G1_CONFIRM_PASS is unchanged); otherwise G1N_GUARDRAIL_OK.
  G1N_TECH_FAIL: missing score, B upstream-vs-recomputed count mismatch per dataset, or failed input checks.
Descriptive only: 6/5 series -> per-series values and a series-level bootstrap CI (2000, seed 20261024) that is NOT a
significance test. Also: M1mask, M2, M2mask, pooled per-alpha TP/FP/FN/P/R/F1 (repo + Orion unweighted), detections
per true event, windows/encodes.
"""
import json, pathlib, sys
import numpy as np
import pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import g1_pilot_metrics as gp
from sklearn.metrics import average_precision_score

DS = {"artificialWithAnomaly": ["art_daily_flatmiddle", "art_daily_jumpsdown", "art_daily_jumpsup", "art_daily_nojump",
                                "art_increase_spike_density", "art_load_balancer_spikes"],
      "realAdExchange": ["exchange-2_cpc_results", "exchange-2_cpm_results", "exchange-3_cpc_results",
                         "exchange-3_cpm_results", "exchange-4_cpm_results"]}
DET = {"artificialWithAnomaly": "art_daily_flatmiddle", "realAdExchange": "exchange-2_cpc_results"}
SEED, NB, MARGIN = 20261024, 2000, -0.02

def boot(d):
    rng = np.random.default_rng(SEED); n = len(d)
    m = np.array([d[rng.integers(0, n, n)].mean() for _ in range(NB)])
    return [round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)]

def det_mode(pr, ad, out):
    eu, oc, data, an = gp.setup(pr, pr); res = {}; ok = True
    for d, f in DET.items():
        gp.D = d; T, iv, _ = gp.labels(data, f, an); w, s = gp.ARMS["A"]
        a0, _ = gp.aligned(eu, pr, f, T, w, s); a1, _ = gp.aligned(eu, ad, f, T, w, s)
        if a0 is None or a1 is None:
            res[f] = "missing"; ok = False; continue
        r0 = np.load(pr / "results" / d / f / f"{f}_agg.npy"); r1 = np.load(ad / "results" / d / f / f"{f}_agg.npy")
        c0, c1 = gp.counts(eu, oc, iv, a0, T), gp.counts(eu, oc, iv, a1, T)
        same = all(c0[a][k] == c1[a][k] for a in gp.ALPHAS for k in ("TP", "FP", "FN"))
        mx = float(np.max(np.abs(r0 - r1))) if r0.shape == r1.shape else float("inf")
        res[f] = {"max_abs_dscore": mx, "counts_identical": same}; ok &= (mx <= 1e-4) and same
    res["verdict"] = "A_DETERMINISM_PASS" if ok else "A_DETERMINISM_FAIL"
    (out / "g1_nab_determinism.json").write_text(json.dumps(res, indent=2)); print(json.dumps(res)); sys.exit(0 if ok else 5)

def final_mode(pr, b_co, out):
    eu, oc, data, an = gp.setup(b_co, pr)
    rows, pa, fr, missing, mism, S = [], [], [], [], [], {"datasets": {}}
    for d, fs in DS.items():
        gp.D = d
        pooled = {arm: {a: dict(TP=0, FP=0, FN=0, otp=0, ofp=0, ofn=0) for a in gp.ALPHAS} for arm in gp.ARMS}; win = {"A": 0, "B": 0}
        for f in fs:
            T, iv, lab = gp.labels(data, f, an)
            covA = 240 + ((T - 240) // 60) * 60; covB = 28 + ((T - 28) // 7) * 7
            keep = np.arange(T) < min(covA - 2, covB)
            r = {"dataset": d, "series": f, "T": T, "events": len(iv), "label_points": int(lab.sum()), "mask_kept": int(keep.sum())}
            for arm, co in (("A", pr), ("B", b_co)):
                w, s = gp.ARMS[arm]; al, n = gp.aligned(eu, co, f, T, w, s)
                if al is None:
                    missing.append(f"{arm}/{d}/{f}"); continue
                c = gp.counts(eu, oc, iv, al, T); ew = c[gp.ALPHAS[0]]["ewma"]; win[arm] += n
                r.update({f"M1_{arm}": average_precision_score(lab, al), f"M2_{arm}": average_precision_score(lab, ew),
                          f"M1mask_{arm}": average_precision_score(lab[keep], al[keep]),
                          f"M2mask_{arm}": average_precision_score(lab[keep], ew[keep]), f"windows_{arm}": n})
                for a in gp.ALPHAS:
                    for k in ("TP", "FP", "FN", "otp", "ofp", "ofn"):
                        pooled[arm][a][k] += c[a][k]
                    for x, y in iv:
                        fr.append({"dataset": d, "arm": arm, "alpha": a,
                                   "n_det": sum(1 for p, q in c[a]["det"] if not (q < x or y < p))})
            rows.append(r)
        g = b_co / "results" / d / "vision_gpt_global_metrics_window.json"
        if g.exists():
            G = json.loads(g.read_text())
            mism += [f"{d}:{a}" for a in gp.ALPHAS if G.get(str(a)) is None or any(int(G[str(a)][k]) != pooled["B"][a][k] for k in ("TP", "FP", "FN"))]
        else:
            mism.append(f"{d}: B global json missing")
        for arm in gp.ARMS:
            for a in gp.ALPHAS:
                q = pooled[arm][a]; tp, fp, fn = q["TP"], q["FP"], q["FN"]
                pa.append({"dataset": d, "arm": arm, "alpha": a, "TP": tp, "FP": fp, "FN": fn,
                           "precision": round(tp / (tp + fp), 4) if tp + fp else 0.0, "recall": round(tp / (tp + fn), 4) if tp + fn else 0.0,
                           "F1_repo": round(gp.f1(tp, fp, fn), 4), "orion_tp": q["otp"], "orion_fp": q["ofp"], "orion_fn": q["ofn"],
                           "F1_orion_unweighted": round(gp.f1(q["otp"], q["ofp"], q["ofn"]), 4)})
        S["datasets"][d] = {"windows": win, "encodes_B": 2 * win["B"]}
    P = pd.DataFrame(rows); PA = pd.DataFrame(pa); FR = pd.DataFrame(fr)
    if not missing:
        for d in DS:
            Q = P[P.dataset == d]
            for m in ("M1", "M2", "M1mask", "M2mask"):
                dd = (Q[f"{m}_B"] - Q[f"{m}_A"]).to_numpy()
                S["datasets"][d][m] = {"macro_A": round(float(Q[f"{m}_A"].mean()), 4), "macro_B": round(float(Q[f"{m}_B"].mean()), 4),
                                       "macro_d": round(float(dd.mean()), 4), "descriptive_ci95": boot(dd), "series_positive": int((dd > 0).sum()), "n": len(dd)}
            X = PA[PA.dataset == d]
            S["datasets"][d]["F1max_repo"] = {arm: float(X[X.arm == arm].F1_repo.max()) for arm in gp.ARMS}
            S["datasets"][d]["F1max_orion_unweighted"] = {arm: float(X[X.arm == arm].F1_orion_unweighted.max()) for arm in gp.ARMS}
            S["datasets"][d]["guardrail_fail"] = S["datasets"][d]["M1"]["macro_d"] < MARGIN
        for m in ("M1", "M2", "M1mask", "M2mask"):
            P[f"d{m}"] = P[f"{m}_B"] - P[f"{m}_A"]
    S["missing"], S["b_count_mismatch"] = missing, mism
    if missing or mism:
        S["verdict"] = "G1N_TECH_FAIL"
    else:
        S["verdict"] = "G1N_GUARDRAIL_FAIL" if any(S["datasets"][d]["guardrail_fail"] for d in DS) else "G1N_GUARDRAIL_OK"
    S["scope"] = "descriptive guardrail on 6/5 NAB series; no significance or novelty claim; A3 G1_CONFIRM_PASS unchanged"
    fsum = FR.groupby(["dataset", "arm", "alpha"]).agg(events=("n_det", "size"), detected=("n_det", lambda x: int((x > 0).sum())),
           split_2plus=("n_det", lambda x: int((x >= 2).sum())), max_det=("n_det", "max")).reset_index() if len(FR) else pd.DataFrame()
    P.round(5).to_csv(out / "g1_nab_per_series.csv", index=False); PA.to_csv(out / "g1_nab_per_alpha.csv", index=False)
    fsum.to_csv(out / "g1_nab_fragmentation.csv", index=False)
    (out / "g1_nab_verdict.json").write_text(json.dumps(S, indent=2)); print(json.dumps(S, indent=1))

if __name__ == "__main__":
    mode = sys.argv[1]; p = [pathlib.Path(x).resolve() for x in sys.argv[2:5]]; p[2].mkdir(parents=True, exist_ok=True)
    det_mode(*p) if mode == "det" else final_mode(*p)
