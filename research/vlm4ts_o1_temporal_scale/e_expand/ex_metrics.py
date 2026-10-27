"""E-EXPAND metrics + pre-registered verdicts (E_EXPAND_PROTOCOL.md sections 4-5). CPU only.
Per series: AP (point labels) and VUS-PR (TSB-AD generate_curve 'opt', 250; window find_length_rank) for every raw score
(ViT ORIG/FIXED/PONLY; FIXED two-sided EWMA 'FIXED_ZP'; non-visual baselines; fusions N/V); TP/FP/FN at the paper's
three alphas after upstream causal EWMA under three counting rules (repo / appendix / Orion unweighted).
Fusions (rank-max, per-series ranks in [0,1]): N = max(r_CHRONOS, r_POLY); V = max(r_CHRONOS, r_POLY, r_FIXED).
Strata (series level, label lengths only): POINT all events <= 2; SHORT all in [3,32]; LONG all > 32; MIXED otherwise.
Usage: python ex_metrics.py <RUN> <OUT>
"""
import json, os, pathlib, sys
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(1, str(HERE.parent / "g1"))
import ex_sets, g1_pilot_metrics as gp

RUN = pathlib.Path(sys.argv[1]).resolve(); OUT = pathlib.Path(sys.argv[2]).resolve()
VIT = ["ORIG", "FIXED", "PONLY"]
NONVIS = ["DIFF", "ROLLMAD", "STL", "MP", "POLY", "SubPCA", "IForest", "ARIMA", "CHRONOS", "TIMESFM"]
W, S, SEED, NB, ALPHA_FWER = 240, 60, 20261028, 2000, 0.05
PAPER_VIT4TS = {"YAHOOA1": .614, "YAHOOA2": .892, "MSL": .543, "SMAP": .726}

def zero_phase(x):
    sp = max(1, int(len(x) * 0.01)); f = pd.Series(x).ewm(span=sp).mean().to_numpy()
    return 0.5 * (f + pd.Series(x[::-1]).ewm(span=sp).mean().to_numpy()[::-1])

def stratum(iv):
    L = [b - a + 1 for a, b in iv]
    if not L:
        return "NONE"
    if all(l <= 2 for l in L):
        return "POINT"
    if all(3 <= l <= 32 for l in L):
        return "SHORT"
    if all(l > 32 for l in L):
        return "LONG"
    return "MIXED"

def overlap(a, b):
    return not (a[1] < b[0] or b[1] < a[0])

def one(args):
    G, ds, f = args
    from TSB_AD.evaluation.metrics import generate_curve
    from TSB_AD.utils.slidingWindows import find_length_rank
    co = RUN / "VLM4TS"; eu, oc, _, _ = gp.setup(co, co); data = ex_sets.data_dir(RUN, G)
    an = pd.read_csv(data / "anomalies.csv"); an = dict(zip(an["signal"], an["events"].apply(json.loads)))
    T, iv, lab = gp.labels(data, f, an)
    x = pd.read_csv(data / f"{f}.csv")["value"].to_numpy(float); win = int(find_length_rank(x.reshape(-1, 1), rank=1))
    row = {"group": G, "dataset": ds, "family": ex_sets.family(ds), "series": f, "T": T, "events": len(iv),
           "label_points": int(lab.sum()), "stratum": stratum(iv), "vus_win": win}
    sig = {}
    z = np.load(ex_sets.vit_score_path(RUN, G, f)); n = int((T - W) / S) + 1
    for v in VIT:
        sig[v] = eu.align_anomaly_vector(z[v], T, W, S, n)
    sig["FIXED_ZP"] = zero_phase(sig["FIXED"])
    base = RUN / "e_expand" / "out" if G != "DEV" else OUT
    for d in ("baselines", "baselines_chronos", "baselines_timesfm"):
        p = base / d / G / f"{f}.npz"
        if p.exists():
            zz = np.load(p); sig.update({k: zz[k] for k in zz.files})
    r = {k: rankdata(v) / len(v) for k, v in sig.items() if k in ("CHRONOS", "POLY", "FIXED")}
    if "CHRONOS" in r and "POLY" in r:
        sig["FUSE_N"] = np.maximum(r["CHRONOS"], r["POLY"]); sig["FUSE_V"] = np.maximum(sig["FUSE_N"], r["FIXED"])
    counts = []
    for m, s in sig.items():
        if lab.any():
            row[f"AP|{m}"] = float(average_precision_score(lab, s))
            row[f"VUS|{m}"] = float(generate_curve(lab.astype(int), np.asarray(s, float), win, "opt", 250)[7])
        if m in ("FIXED_ZP", "FUSE_N", "FUSE_V"):
            continue
        for a in gp.ALPHAS:
            det, thr, _ = eu.compute_detection_intervals(s, a, smoothing=True); det = [tuple(map(int, q)) for q in det]
            rec = eu.make_window_eval_record(iv, det, threshold=thr)
            app_tp = sum(1 for q in det if any(overlap(q, t) for t in iv))
            _, ofp, ofn, otp = oc.contextual_confusion_matrix(iv, det, start=0, end=T - 1, weighted=False)
            counts.append({"group": G, "dataset": ds, "series": f, "method": m, "alpha": a, "repo_tp": int(rec["TP"]),
                           "repo_fp": int(rec["FP"]), "repo_fn": int(rec["FN"]), "app_tp": app_tp, "app_fp": len(det) - app_tp,
                           "app_fn": int(rec["FN"]), "orion_tp": otp, "orion_fp": ofp, "orion_fn": ofn})
    return row, counts

def f1(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0

def cboot(d, fam):
    """Family-cluster bootstrap of the series-pooled mean. Returns macro, CI95, one-sided p(mean<=0)."""
    d = np.asarray(d, float); fam = np.asarray(fam); ok = ~np.isnan(d); d, fam = d[ok], fam[ok]
    U = np.unique(fam); idx = {u: np.where(fam == u)[0] for u in U}; rng = np.random.default_rng(SEED); m = np.empty(NB)
    for b in range(NB):
        pick = np.concatenate([idx[u] for u in rng.choice(U, size=len(U), replace=True)]); m[b] = d[pick].mean()
    return {"macro": round(float(d.mean()), 4), "ci95": [round(float(np.quantile(m, .025)), 4), round(float(np.quantile(m, .975)), 4)],
            "p_one_sided": float((1 + (m <= 0).sum()) / (NB + 1)), "n": int(len(d)), "families": int(len(U))}

def holm(ps):
    order = np.argsort(ps); m = len(ps); rej = np.zeros(m, bool)
    for k, i in enumerate(order):
        if ps[i] <= ALPHA_FWER / (m - k):
            rej[i] = True
        else:
            break
    return rej

def main():
    jobs = [(G, ds, f) for G in ex_sets.GROUPS for ds, f in ex_sets.members(RUN, G)]
    miss = [j for j in jobs if not ex_sets.vit_score_path(RUN, j[0], j[2]).exists()]
    if miss:
        print("EX_TECH_FAIL missing ViT scores", miss[:5], len(miss)); sys.exit(7)
    with Pool(18) as p:
        res = p.map(one, sorted(jobs, key=lambda j: -os.path.getsize(ex_sets.data_dir(RUN, j[0]) / f"{j[2]}.csv")), chunksize=1)
    P = pd.DataFrame([r for r, _ in res]); C = pd.DataFrame([c for _, cs in res for c in cs])
    P.round(5).to_csv(OUT / "ex_per_series.csv", index=False)
    pooled = C.groupby(["dataset", "method", "alpha"]).sum(numeric_only=True).reset_index()
    for rule in ("repo", "app", "orion"):
        pooled[f"F1_{rule}"] = [f1(r[f"{rule}_tp"], r[f"{rule}_fp"], r[f"{rule}_fn"]) for _, r in pooled.iterrows()]
    pooled.to_csv(OUT / "ex_pooled_per_alpha.csv", index=False)
    mx = pooled.groupby(["dataset", "method"])[["F1_repo", "F1_app", "F1_orion"]].max().round(4).reset_index()
    mx.to_csv(OUT / "ex_f1max.csv", index=False)
    L = P[P.label_points > 0]; S_ = {"mode": "E-EXPAND (pre-registered)", "n_series": {g: int((P.group == g).sum()) for g in ex_sets.GROUPS},
                                      "n_without_labels": int((P.label_points == 0).sum())}
    S_["macro_by_dataset"] = {ds: {c: round(float(q[c].mean()), 4) for c in q.columns if c.startswith(("AP|", "VUS|"))}
                              for ds, q in L.groupby("dataset")}
    S_["strata_counts"] = L.groupby(["group", "stratum"]).size().unstack(fill_value=0).to_dict()
    if "P" in ex_sets.GROUPS:
        S_["R1_reproduction"] = {}
        for ds, ref in PAPER_VIT4TS.items():
            q = mx[(mx.dataset == ds) & (mx.method == "ORIG")]
            if len(q):
                got = float(q.F1_repo.iloc[0]); S_["R1_reproduction"][ds] = {"paper": ref, "ORIG_repo": got,
                                                                             "label": "REPRODUCED" if abs(got - ref) <= 0.005 else "NOT_REPRODUCED"}
    V = {}
    for G in [g for g in ("X", "DEV") if g in ex_sets.GROUPS]:
        X = L[L.group == G]; fam = X.family.to_numpy()
        S_[f"{G}_dFIXED_minus_ORIG"] = {"AP": cboot(X["AP|FIXED"] - X["AP|ORIG"], fam), "VUS": cboot(X["VUS|FIXED"] - X["VUS|ORIG"], fam)}
        strata = ["ALL"] + [s for s in ("POINT", "SHORT", "LONG", "MIXED") if (X.stratum == s).sum() >= 10 and X[X.stratum == s].family.nunique() >= 2]
        tests = []
        for st in strata:
            q = X if st == "ALL" else X[X.stratum == st]
            for b in NONVIS:
                c = f"VUS|{b}"
                if c not in q or q[c].isna().any():
                    tests.append({"stratum": st, "baseline": b, "status": "BASELINE_INCOMPLETE"}); continue
                r = cboot(q["VUS|FIXED"] - q[c], q.family.to_numpy()); tests.append({"stratum": st, "baseline": b, "status": "OK", **r})
        ok = [t for t in tests if t["status"] == "OK"]
        rej = holm(np.array([t["p_one_sided"] for t in ok])) if ok else []
        for t, rj in zip(ok, rej):
            t["holm_reject"] = bool(rj)
        passed = [st for st in strata if any(t["stratum"] == st for t in ok)
                  and all(t["holm_reject"] and t["macro"] > 0 for t in ok if t["stratum"] == st)]
        S_[f"{G}_Q1_tests"] = tests
        V[f"{G}_Q1"] = ("Q1_VISION_SPECIFIC_FOUND: " + ",".join(passed)) if passed else "Q1_NONE"
        if "VUS|FUSE_V" in X and X["VUS|FUSE_V"].notna().all():
            q2 = cboot(X["VUS|FUSE_V"] - X["VUS|FUSE_N"], fam); S_[f"{G}_Q2"] = q2
            lab2 = "Q2_VISION_INCREMENT" if (q2["macro"] > 0 and q2["ci95"][0] > 0) else "Q2_VISION_HURTS" if q2["ci95"][1] < 0 else "Q2_NO_INCREMENT"
            V[f"{G}_Q2"] = lab2 + ("" if passed else " (descriptive only: Q1_NONE)")
        else:
            V[f"{G}_Q2"] = "Q2_NOT_ASSESSED (fusion inputs incomplete)"
    S_["verdicts"] = V
    (OUT / "ex_summary.json").write_text(json.dumps(S_, indent=1)); print(json.dumps(V, indent=1))

if __name__ == "__main__":
    main()
