"""Paper-compatible F1-max reconciliation (baseline audit, read-only). CPU only; no model is run.
Reads the SAVED E-CONFIRM / E-ALIGN score files (ViT ORIG/FIXED/PONLY + DIFF/MP/SubPCA/POLY/CHRONOS) and the labels
already used by those runs, applies the paper's post-processing (upstream causal EWMA + mu+z*sigma at the paper's
three alphas), and counts TP/FP/FN under three rules:
  repo     = upstream window_wise_metrics (TP = sum over detections of #truths overlapped)  -> reproduces Table 1
  appendix = paper appendix formula (TP = #detections overlapping any truth)
  orion    = Orion contextual_confusion_matrix(weighted=False) (TP counted per truth event)
Per DATASET (paper Table 1 granularity): pooled counts over series per alpha, F1 per alpha, F1-max over the 3 alphas.
Validation: ORIG repo F1-max must equal Phase R's reproduced Table 1 cells (A3 .614, Art .545, AdEx .615) within 5e-4.
Usage: python ec_paper_f1.py <RUN> <OUT>
"""
import json, pathlib, sys
from multiprocessing import Pool
import numpy as np, pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(1, str(HERE.parent / "g1"))
import ec_sets, g1_pilot_metrics as gp

RUN = pathlib.Path(sys.argv[1]).resolve(); OUT = pathlib.Path(sys.argv[2]).resolve()
SCORES = RUN / "e_confirm" / "out"  # archived E-CONFIRM outputs: read-only here
VIT = ["ORIG", "FIXED", "PONLY"]; BASE = ["DIFF", "MP", "SubPCA", "POLY", "CHRONOS"]; W, S = 240, 60
PAPER_VIT4TS = {"artificialWithAnomaly": .545, "realAWSCloudwatch": .400, "realAdExchange": .615, "realTraffic": .615,
                "realTweets": .597, "YAHOOA3": .614, "YAHOOA4": .565}
PHASE_R_REPRO = {"YAHOOA3": .614, "artificialWithAnomaly": .545, "realAdExchange": .615}

def overlap(a, b):
    return not (a[1] < b[0] or b[1] < a[0])

def one(args):
    G, ds, f = args
    co = RUN / "VLM4TS"; eu, oc, _, _ = gp.setup(co, co); data = ec_sets.data_dir(RUN, G)
    an = pd.read_csv(data / "anomalies.csv"); an = dict(zip(an["signal"], an["events"].apply(json.loads)))
    T, iv, _ = gp.labels(data, f, an); n = int((T - W) / S) + 1
    z = np.load(ec_sets.vit_score_path(RUN, G, f)); sig = {v: eu.align_anomaly_vector(z[v], T, W, S, n) for v in VIT}
    for d in ("baselines", "baselines_chronos"):
        zz = np.load(SCORES / d / G / f"{f}.npz")
        sig.update({k: zz[k] for k in zz.files})
    rows = []
    for m, s in sig.items():
        for a in gp.ALPHAS:
            det, thr, _ = eu.compute_detection_intervals(s, a, smoothing=True)
            det = [tuple(map(int, x)) for x in det]
            rec = eu.make_window_eval_record(iv, det, threshold=thr)
            app_tp = sum(1 for d in det if any(overlap(d, t) for t in iv)); app_fp = len(det) - app_tp
            fn = sum(1 for t in iv if not any(overlap(t, d) for d in det))
            _, ofp, ofn, otp = oc.contextual_confusion_matrix(iv, det, start=0, end=T - 1, weighted=False)
            rows.append({"group": G, "dataset": ds, "series": f, "method": m, "alpha": a, "n_det": len(det),
                         "repo_tp": int(rec["TP"]), "repo_fp": int(rec["FP"]), "repo_fn": int(rec["FN"]),
                         "app_tp": app_tp, "app_fp": app_fp, "app_fn": fn, "orion_tp": otp, "orion_fp": ofp, "orion_fn": ofn})
    return rows

def f1(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(G, ds, f) for G in ec_sets.GROUPS for ds, f in ec_sets.members(RUN, G)]
    with Pool(18) as p:
        R = pd.DataFrame([r for rs in p.map(one, jobs, chunksize=1) for r in rs])
    R.to_csv(OUT / "paper_f1_per_series_counts.csv", index=False)
    pooled = R.groupby(["dataset", "method", "alpha"]).sum(numeric_only=True).reset_index()
    for rule in ("repo", "app", "orion"):
        pooled[f"F1_{rule}"] = [f1(r[f"{rule}_tp"], r[f"{rule}_fp"], r[f"{rule}_fn"]) for _, r in pooled.iterrows()]
    pooled.to_csv(OUT / "paper_f1_pooled_per_alpha.csv", index=False)
    mx = pooled.groupby(["dataset", "method"])[["F1_repo", "F1_app", "F1_orion"]].max().round(4).reset_index()
    mx.to_csv(OUT / "paper_f1_max.csv", index=False)
    val = {}
    for ds, ref in PHASE_R_REPRO.items():
        got = float(mx[(mx.dataset == ds) & (mx.method == "ORIG")].F1_repo.iloc[0]); val[ds] = {"paper": ref, "ORIG_repo": got, "ok": abs(got - ref) <= 5e-4}
    cmp = {ds: {"paper_ViT4TS": ref, "ORIG_repo_F1max": float(mx[(mx.dataset == ds) & (mx.method == "ORIG")].F1_repo.iloc[0])} for ds, ref in PAPER_VIT4TS.items()}
    summ = {"validation_vs_phase_r": val, "validation_pass": all(v["ok"] for v in val.values()), "orig_vs_paper_table1": cmp}
    (OUT / "paper_f1_summary.json").write_text(json.dumps(summ, indent=1)); print(json.dumps(summ, indent=1))
    print(mx.pivot(index="method", columns="dataset", values="F1_repo").to_string())

if __name__ == "__main__":
    main()
