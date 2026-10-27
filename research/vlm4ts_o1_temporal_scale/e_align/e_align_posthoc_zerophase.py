"""E-ALIGN post-hoc EXPLORATORY check (declared after Stage 1, before running this script; no tuning).
Question: does the alert-path loss of FIXED/PONLY come from the CAUSAL EWMA lag (D2)? One pre-specified variant only:
  ZP = symmetric two-sided EWMA = 0.5*(forward EWMA + reversed EWMA of the reversed series), same span = max(1, int(0.01 T)).
Thresholding then uses the unchanged upstream rule (mean + z*std, z = norm.ppf(1-alpha)) on the ZP series with
smoothing disabled. Reports M2zp = AP(labels, ZP) and pooled per-alpha repo/Orion-unweighted counts, for every arm,
next to the upstream causal-EWMA path. CPU only; reads OUT/scores/<set>/*.npz written by e_align_stage1_score.py.
Usage: python e_align_posthoc_zerophase.py <RUN> <OUT>
"""
import ast, json, pathlib, sys
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(1, str(HERE.parent / "g1"))
import g1_pilot_metrics as gp

RUN = pathlib.Path(sys.argv[1]).resolve(); OUT = pathlib.Path(sys.argv[2]).resolve()
SETS = {"A3_w240": (240, 60), "NAB_w240": (240, 60), "A3P20_w28": (28, 7)}
VARS = ["ORIG", "FIXED", "PONLY"]

def zero_phase(x):
    span = max(1, int(len(x) * 0.01)); f = pd.Series(x).ewm(span=span).mean().to_numpy()
    b = pd.Series(x[::-1]).ewm(span=span).mean().to_numpy()[::-1]; return 0.5 * (f + b)

def counts(eu, oc, iv, s, T, smoothing):
    out = {}
    for a in gp.ALPHAS:
        det, thr, sm = eu.compute_detection_intervals(s, a, smoothing=smoothing)
        rec = eu.make_window_eval_record(iv, det, threshold=thr)
        _, ofp, ofn, otp = oc.contextual_confusion_matrix(iv, [tuple(x) for x in det], start=0, end=T - 1, weighted=False)
        out[a] = dict(TP=int(rec["TP"]), FP=int(rec["FP"]), FN=int(rec["FN"]), otp=otp, ofp=ofp, ofn=ofn, sm=sm)
    return out

def main():
    co = RUN / "VLM4TS"; eu, oc, data, an = gp.setup(co, co)
    rows, pa = [], []
    for SET, (w, s) in SETS.items():
        pooled = {(v, p): {a: dict(TP=0, FP=0, FN=0, otp=0, ofp=0, ofn=0) for a in gp.ALPHAS} for v in VARS for p in ("EWMA_causal", "ZP")}
        for f in sorted((OUT / "scores" / SET).glob("*.npz")):
            name = f.stem; z = np.load(f); T, iv, lab = gp.labels(data, name, an); n = int((T - w) / s) + 1
            row = {"set": SET, "series": name}
            for v in VARS:
                al = eu.align_anomaly_vector(z[v], T, w, s, n); zp = zero_phase(al)
                for path, sig, smooth in (("EWMA_causal", al, True), ("ZP", zp, False)):
                    c = counts(eu, oc, iv, sig, T, smooth)
                    row[f"AP_{path}_{v}"] = average_precision_score(lab, c[gp.ALPHAS[0]]["sm"])
                    for a in gp.ALPHAS:
                        for k in ("TP", "FP", "FN", "otp", "ofp", "ofn"):
                            pooled[(v, path)][a][k] += c[a][k]
            rows.append(row)
        for (v, path), d in pooled.items():
            for a, q in d.items():
                pa.append({"set": SET, "arm": v, "path": path, "alpha": a, **{k: q[k] for k in ("TP", "FP", "FN", "otp", "ofp", "ofn")},
                           "F1_repo": round(gp.f1(q["TP"], q["FP"], q["FN"]), 4), "F1_orion_unweighted": round(gp.f1(q["otp"], q["ofp"], q["ofn"]), 4)})
    R = pd.DataFrame(rows); PA = pd.DataFrame(pa)
    summ = {"mode": "POST_HOC_EXPLORATORY (single pre-specified zero-phase variant)"}
    for SET in SETS:
        q = R[R.set == SET]; summ[SET] = {c: round(float(q[c].mean()), 4) for c in q.columns if c.startswith("AP_")}
    R.round(5).to_csv(OUT / "e_align_posthoc_zp_per_series.csv", index=False); PA.to_csv(OUT / "e_align_posthoc_zp_per_alpha.csv", index=False)
    (OUT / "e_align_posthoc_zp_summary.json").write_text(json.dumps(summ, indent=1)); print(json.dumps(summ, indent=1))

if __name__ == "__main__":
    main()
