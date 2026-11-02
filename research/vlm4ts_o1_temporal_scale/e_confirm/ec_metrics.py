"""E-CONFIRM metrics + pre-registered verdicts (E_CONFIRM_PROTOCOL.md sections 4-5). CPU only.
Per series: ViT arms ORIG/FIXED/PONLY (raw aligned; smoothing paths causal / ZP / LC) and baselines (raw).
M1 = AP(point labels, raw); M2_<path> = AP(labels, smoothed); VUS-PR via TSB-AD generate_curve('opt', 250) with
slidingWindow = find_length_rank(value, 1); Orion-unweighted counts at fixed alphas via the sealed g1 helpers.
Usage: python ec_metrics.py <RUN> <OUT>
"""
import json, pathlib, sys
from multiprocessing import Pool
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(1, str(HERE.parent / "g1"))
import ec_sets, g1_pilot_metrics as gp

RUN = pathlib.Path(sys.argv[1]).resolve(); OUT = pathlib.Path(sys.argv[2]).resolve()
VIT = ["ORIG", "FIXED", "PONLY"]; BASE = ["DIFF", "MP", "SubPCA", "POLY", "CHRONOS"]
W, S, SEED, NB = 240, 60, 20261027, 2000

def span(T):
    return max(1, int(T * 0.01))

def causal(x):
    return pd.Series(x).ewm(span=span(len(x))).mean().to_numpy()

def zero_phase(x):
    sp = span(len(x)); f = pd.Series(x).ewm(span=sp).mean().to_numpy()
    b = pd.Series(x[::-1]).ewm(span=sp).mean().to_numpy()[::-1]; return 0.5 * (f + b)

def lag_comp(x):
    c = causal(x); L = int(round((span(len(x)) - 1) / 2))
    if L == 0:
        return c
    return np.concatenate([c[L:], np.full(L, c[-1])])

def vus_pr(lab, s, win):
    from TSB_AD.evaluation.metrics import generate_curve
    return float(generate_curve(lab.astype(int), np.asarray(s, float), win, "opt", 250)[7])

def orion_counts(eu, oc, iv, s, T, smoothing):
    out = {}
    for a in gp.ALPHAS:
        det, thr, _ = eu.compute_detection_intervals(s, a, smoothing=smoothing)
        _, ofp, ofn, otp = oc.contextual_confusion_matrix(iv, [tuple(x) for x in det], start=0, end=T - 1, weighted=False)
        out[a] = (otp, ofp, ofn)
    return out

def one(args):
    G, ds, f = args
    from TSB_AD.utils.slidingWindows import find_length_rank
    co = RUN / "VLM4TS"; eu, oc, _, _ = gp.setup(co, co)
    data = ec_sets.data_dir(RUN, G)
    an = pd.read_csv(data / "anomalies.csv"); an = dict(zip(an["signal"], an["events"].apply(json.loads)))
    T, iv, lab = gp.labels(data, f, an)
    x = pd.read_csv(data / f"{f}.csv")["value"].to_numpy(float); win = int(find_length_rank(x.reshape(-1, 1), rank=1))
    row = {"group": G, "dataset": ds, "series": f, "T": T, "events": len(iv), "label_points": int(lab.sum()), "vus_win": win}
    counts = []
    z = np.load(ec_sets.vit_score_path(RUN, G, f)); n = int((T - W) / S) + 1
    sig = {}
    for v in VIT:
        al = eu.align_anomaly_vector(z[v], T, W, S, n)
        sig[(v, "raw")] = al; sig[(v, "causal")] = causal(al); sig[(v, "ZP")] = zero_phase(al); sig[(v, "LC")] = lag_comp(al)
    for m, d in (("base", "baselines"), ("chr", "baselines_chronos")):
        p = OUT / d / G / f"{f}.npz"
        if p.exists():
            zz = np.load(p)
            for k in zz.files:
                sig[(k, "raw")] = zz[k]
    ok = lab.any()
    for (meth, path), s in sig.items():
        key = f"{meth}|{path}"
        row[f"AP|{key}"] = float(average_precision_score(lab, s)) if ok else np.nan
        if path == "raw" or meth in ("ORIG", "FIXED"):
            row[f"VUS|{key}"] = vus_pr(lab, s, win) if ok else np.nan
        if path == "raw":
            c = orion_counts(eu, oc, iv, s, T, True); tag = f"{meth}|causal_thr"
        elif path in ("ZP", "LC"):
            c = orion_counts(eu, oc, iv, s, T, False); tag = f"{meth}|{path}_thr"
        else:
            continue
        for a, (tp, fp, fn) in c.items():
            counts.append({"group": G, "series": f, "method": tag, "alpha": a, "otp": tp, "ofp": fp, "ofn": fn})
    return row, counts

def boot(d):
    d = np.asarray(d, float); d = d[~np.isnan(d)]; rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(d), size=(NB, len(d))); m = d[idx].mean(1)
    return {"macro": round(float(d.mean()), 4), "ci95": [round(float(np.quantile(m, .025)), 4), round(float(np.quantile(m, .975)), 4)],
            "n": int(len(d)), "positive": int((d > 0).sum()), "negative": int((d < 0).sum())}

def main():
    jobs = [(G, ds, f) for G in ec_sets.GROUPS for ds, f in ec_sets.members(RUN, G)]
    missing = [j for j in jobs if not ec_sets.vit_score_path(RUN, j[0], j[2]).exists()]
    if missing:
        print("EC_TECH_FAIL missing ViT scores", missing[:5], len(missing)); sys.exit(7)
    with Pool(18) as p:
        res = p.map(one, jobs, chunksize=1)
    P = pd.DataFrame([r for r, _ in res]); C = pd.DataFrame([c for _, cs in res for c in cs])
    S = {"mode": "E-CONFIRM (pre-registered); A4/NABU decide verdicts, A3/NABDEV descriptive"}
    for G in ec_sets.GROUPS:
        q = P[P.group == G]; s = {"n_series": int(len(q)), "n_without_labels": int((q.label_points == 0).sum())}
        s["macro"] = {c: round(float(q[c].mean()), 4) for c in q.columns if c.startswith(("AP|", "VUS|"))}
        s["dM1_FIXED_minus_ORIG"] = boot(q["AP|FIXED|raw"] - q["AP|ORIG|raw"])
        s["dM1_PONLY_minus_ORIG"] = boot(q["AP|PONLY|raw"] - q["AP|ORIG|raw"])
        for v in ("ORIG", "FIXED"):
            s[f"dM2_{v}_ZP_minus_LC"] = boot(q[f"AP|{v}|ZP"] - q[f"AP|{v}|LC"])
            s[f"dM2_{v}_LC_minus_causal"] = boot(q[f"AP|{v}|LC"] - q[f"AP|{v}|causal"])
            s[f"dM2_{v}_ZP_minus_causal"] = boot(q[f"AP|{v}|ZP"] - q[f"AP|{v}|causal"])
        s["dM2_ZP_FIXED_minus_ORIG"] = boot(q["AP|FIXED|ZP"] - q["AP|ORIG|ZP"])
        s["dM2_causal_FIXED_minus_ORIG"] = boot(q["AP|FIXED|causal"] - q["AP|ORIG|causal"])
        bl = [b for b in BASE if f"VUS|{b}|raw" in q.columns and q[f"VUS|{b}|raw"].notna().sum() == s["n_series"] - s["n_without_labels"]]
        s["baselines_complete"] = bl
        if bl:
            best = max(bl, key=lambda b: q[f"VUS|{b}|raw"].mean())
            s["best_baseline_VUS"] = best
            s["gap_VUS_best_baseline_minus_FIXED"] = round(float(q[f"VUS|{best}|raw"].mean() - q["VUS|FIXED|raw"].mean()), 4)
            s["gap_VUS_best_baseline_minus_FIXED_boot"] = boot(q[f"VUS|{best}|raw"] - q["VUS|FIXED|raw"])
            bestap = max(bl, key=lambda b: q[f"AP|{b}|raw"].mean())
            s["best_baseline_M1"] = bestap
            s["gap_M1_best_baseline_minus_FIXED"] = round(float(q[f"AP|{bestap}|raw"].mean() - q["AP|FIXED|raw"].mean()), 4)
        S[G] = s
    V = {}
    if "A4" not in S or "NABU" not in S:
        V["note"] = "smoke test: confirm groups absent"
    else:
        V.update(verdicts(S))
    S["verdicts"] = V
    pa = C.groupby(["group", "method", "alpha"])[["otp", "ofp", "ofn"]].sum().reset_index()
    pa["F1_orion_unweighted"] = [round(gp.f1(r.otp, r.ofp, r.ofn), 4) for r in pa.itertuples()]
    P.round(5).to_csv(OUT / "ec_per_series.csv", index=False); pa.to_csv(OUT / "ec_per_alpha.csv", index=False)
    (OUT / "ec_summary.json").write_text(json.dumps(S, indent=1)); print(json.dumps(V, indent=1))

def verdicts(S):
    V = {}
    d = S["A4"]["dM1_FIXED_minus_ORIG"]
    V["P"] = "REPAIR_CONFIRMED" if (d["macro"] >= 0.02 and d["ci95"][0] > 0) else "REPAIR_SMALL_POSITIVE" if d["ci95"][0] > 0 else "REPAIR_NOT_CONFIRMED"
    V["S1"] = "NAB_NONINFERIOR" if S["NABU"]["dM1_FIXED_minus_ORIG"]["ci95"][0] > -0.03 else "NAB_HARM_NOT_EXCLUDED"
    m = S["A4"]["dM2_FIXED_ZP_minus_LC"]["ci95"]
    V["S2"] = ("TIMING_SUFFICIENT" if (m[0] >= -0.02 and m[1] <= 0.02) else "NONTIMING_COMPONENT" if m[0] > 0
               else "LC_BETTER" if m[1] < 0 else "MECH_INCONCLUSIVE")
    V["S2_prediction_LC_gt_causal_FIXED"] = bool(S["A4"]["dM2_FIXED_LC_minus_causal"]["macro"] > 0)
    gaps = [S[G].get("gap_VUS_best_baseline_minus_FIXED") for G in ("A4", "NABU")]
    if any(g is None for g in gaps):
        V["S3"] = "S3_NOT_ASSESSED (baseline incomplete)"
    else:
        V["S3"] = "UTILITY_GAP_LARGE" if all(g > 0.10 for g in gaps) else "VISION_COMPETITIVE" if all(g <= 0 for g in gaps) else "UTILITY_MIXED"
    return V

if __name__ == "__main__":
    main()
