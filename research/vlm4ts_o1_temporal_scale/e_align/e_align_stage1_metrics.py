"""E-ALIGN Stage 1 metrics + pre-registered verdict (E_ALIGN_PROTOCOL.md section 4). CPU only.
Reads OUT/scores/<set>/<f>.npz from e_align_stage1_score.py, labels from the original run's data/raw, and (for the
recovered-fraction reference) the existing G1-B w28 `_agg.npy`. Definitions reuse the sealed g1_pilot_metrics helpers:
M1 = AP(point labels, raw aligned score); M2 = AP(labels, upstream EWMA); pooled per-alpha repo + Orion-unweighted counts.
Primary: A3 macro dM1(FIXED-ORIG) over 100 series, series-level paired bootstrap (2000, seed 20261027, percentile 95%).
Usage: python e_align_stage1_metrics.py <RUN> <OUT> [--exploratory]
"""
import ast, json, pathlib, sys
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(1, str(HERE.parent / "g1"))  # flat staging or repo layout
import g1_pilot_metrics as gp
from e_align_stage0 import arm_path

RUN = pathlib.Path(sys.argv[1]).resolve(); OUT = pathlib.Path(sys.argv[2]).resolve()
EXPLORATORY = "--exploratory" in sys.argv[3:]  # Amendment 1: Stage 0 stopped the confirmatory chain
ALPHAS = gp.ALPHAS; VARS = ["ORIG", "FIXED", "PONLY"]; SEED = 20261027; NB = 2000; R = 40
SETS = {"A3_w240": ("YAHOOA3", 240, 60), "NAB_w240": (None, 240, 60), "A3P20_w28": ("YAHOOA3", 28, 7), "A4_w240": ("YAHOOA4", 240, 60)}

def tolerance_auc(s, iv, T, k):
    ex = np.zeros(T, bool)
    for a, b in iv:
        ex[max(0, a - k): b + k + 1] = True
    out = []
    for a, b in iv:
        lo, hi = max(0, a - k), min(T - 1, b + k); l = hi - lo + 1; em = s[lo:hi + 1].max()
        rm = pd.Series(s).rolling(l).max().to_numpy(); bad = pd.Series(ex.astype(float)).rolling(l).max().to_numpy()
        ok = (~np.isnan(rm)) & (bad == 0)
        if ok.sum() < 20:
            continue
        seg = rm[ok]; out.append(((seg < em).sum() + 0.5 * (seg == em).sum()) / len(seg))
    return out

def offsets(s, iv, T):
    res = []
    for j, (a, b) in enumerate(iv):
        if b - a > 1 or any(not (y < a - R or x > b + R) for i, (x, y) in enumerate(iv) if i != j):
            continue
        lo, hi = max(0, a - R), min(T - 1, b + R); res.append(int(lo + int(np.argmax(s[lo:hi + 1])) - a))
    return res

def boot(d):
    rng = np.random.default_rng(SEED); d = np.asarray(d); idx = rng.integers(0, len(d), size=(NB, len(d)))
    m = d[idx].mean(1); return [float(np.quantile(m, .025)), float(np.quantile(m, .975))]

def main():
    co = RUN / "VLM4TS"; eu, oc, data_main, an_main = gp.setup(co, co)
    a4_raw = RUN / "e_align_a4" / "data" / "raw"
    summary, per_rows, pa_rows = {}, [], []
    for SET, (dname, w, s) in SETS.items():
        sd = OUT / "scores" / SET
        if not sd.exists():
            continue
        if SET == "A4_w240":
            data = a4_raw; an = pd.read_csv(data / "anomalies.csv"); an = dict(zip(an["signal"], an["events"].apply(ast.literal_eval)))
        else:
            data, an = data_main, an_main
        pooled = {v: {a: dict(TP=0, FP=0, FN=0, otp=0, ofp=0, ofn=0) for a in ALPHAS} for v in VARS + (["G1B"] if SET == "A3_w240" else [])}
        tol = {v: {k: [] for k in (0, 7, 15)} for v in VARS}; off = {v: {"raw": [], "ewma": []} for v in VARS}
        for p in sorted(sd.glob("*.npz")):
            f = p.stem; z = np.load(p); T, iv, lab = gp.labels(data, f, an); n = int((T - w) / s) + 1
            row = {"set": SET, "series": f, "T": T, "events": len(iv), "label_points": int(lab.sum())}
            arms = {v: eu.align_anomaly_vector(z[v], T, w, s, n) for v in VARS}
            if SET == "A3_w240":
                gb = arm_path(RUN, "B", f)
                arms["G1B"] = eu.align_anomaly_vector(np.load(gb), T, 28, 7, int((T - 28) / 7) + 1)
            for v, al in arms.items():
                c = gp.counts(eu, oc, iv, al, T); ew = c[ALPHAS[0]]["ewma"]
                row[f"M1_{v}"] = average_precision_score(lab, al) if lab.any() else np.nan
                row[f"M2_{v}"] = average_precision_score(lab, ew) if lab.any() else np.nan
                for a in ALPHAS:
                    for kk in ("TP", "FP", "FN", "otp", "ofp", "ofn"):
                        pooled[v][a][kk] += c[a][kk]
                if v in VARS and dname in ("YAHOOA3", "YAHOOA4"):
                    for k in (0, 7, 15):
                        tol[v][k] += tolerance_auc(al, iv, T, k)
                    off[v]["raw"] += offsets(al, iv, T); off[v]["ewma"] += offsets(ew, iv, T)
            per_rows.append(row)
        P = pd.DataFrame([r for r in per_rows if r["set"] == SET])
        S = {"n_series": int(len(P))}
        for v in arms:
            S[f"macro_M1_{v}"] = round(float(P[f"M1_{v}"].mean()), 4); S[f"macro_M2_{v}"] = round(float(P[f"M2_{v}"].mean()), 4)
        for v in ("FIXED", "PONLY"):
            for m in ("M1", "M2"):
                d = (P[f"{m}_{v}"] - P[f"{m}_ORIG"]).to_numpy()
                S[f"d{m}_{v}_minus_ORIG"] = {"macro": round(float(d.mean()), 4), "ci95": [round(x, 4) for x in boot(d)],
                                              "positive": int((d > 0).sum()), "negative": int((d < 0).sum())}
        if SET == "A3_w240":
            gap = float((P["M1_G1B"] - P["M1_ORIG"]).mean())
            S["G1_gap_M1_w28_minus_ORIG"] = round(gap, 4)
            S["recovered_fraction_FIXED"] = round(S["dM1_FIXED_minus_ORIG"]["macro"] / gap, 4) if gap else None
            S["recovered_fraction_PONLY"] = round(S["dM1_PONLY_minus_ORIG"]["macro"] / gap, 4) if gap else None
        if dname in ("YAHOOA3", "YAHOOA4"):
            S["tolerance_share_auc_ge_0.99"] = {v: {k: round(float(np.mean(np.array(tol[v][k]) >= 0.99)), 4) for k in tol[v]} for v in VARS}
            S["signed_offset"] = {v: {kind: {"n": len(x), "median": float(np.median(x)), "q10": float(np.quantile(x, .1)),
                                             "q90": float(np.quantile(x, .9)), "share_abs_le2": round(float(np.mean(np.abs(np.array(x)) <= 2)), 4)}
                                       for kind, x in off[v].items()} for v in VARS}
        for v in pooled:
            for a in ALPHAS:
                q = pooled[v][a]
                pa_rows.append({"set": SET, "arm": v, "alpha": a, **{k: q[k] for k in ("TP", "FP", "FN")},
                                "F1_repo": round(gp.f1(q["TP"], q["FP"], q["FN"]), 4), "orion_tp": q["otp"], "orion_fp": q["ofp"],
                                "orion_fn": q["ofn"], "F1_orion_unweighted": round(gp.f1(q["otp"], q["ofp"], q["ofn"]), 4)})
        summary[SET] = S
    # pre-registered verdicts
    V = {}
    a3 = summary.get("A3_w240")
    if a3:
        d = a3["dM1_FIXED_minus_ORIG"]; m, lo = d["macro"], d["ci95"][0]
        V["A3"] = ("A3_MATERIAL" if (m >= 0.05 and lo > 0) else "A3_MINOR" if (m >= 0.02 and lo > 0) else "A3_NEGLIGIBLE")
    a4 = summary.get("A4_w240")
    if a4:
        d = a4["dM1_FIXED_minus_ORIG"]; V["A4"] = "A4_REPLICATES" if (d["macro"] >= 0.03 and d["ci95"][0] > 0) else "A4_DOES_NOT_REPLICATE"
    if "A3" in V:
        if V["A3"] == "A3_NEGLIGIBLE":
            V["final"] = "ARTIFACT_NEGLIGIBLE"
        elif "A4" not in V:
            V["final"] = "PENDING_A4"
        elif V["A3"] == "A3_MATERIAL":
            V["final"] = "ARTIFACT_MATERIAL" if V["A4"] == "A4_REPLICATES" else "ARTIFACT_A3_ONLY"
        else:
            V["final"] = "ARTIFACT_MINOR" if V["A4"] == "A4_REPLICATES" else "ARTIFACT_MINOR_A3_ONLY"
    if EXPLORATORY:
        V = {k: f"EXPLORATORY_{v}" for k, v in V.items()}
        summary["mode"] = "EXPLORATORY_AFTER_STAGE0_STOP (Amendment 1): not a confirmation"
    summary["verdicts"] = V
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(per_rows).round(5).to_csv(OUT / "e_align_per_series.csv", index=False)
    pd.DataFrame(pa_rows).to_csv(OUT / "e_align_per_alpha.csv", index=False)
    (OUT / "e_align_summary.json").write_text(json.dumps(summary, indent=1)); print(json.dumps(summary, indent=1))

if __name__ == "__main__":
    main()
