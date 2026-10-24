"""Phase R (Amendment 1) budget guard and gate evaluation. Writes derived, aggregate results only.

budget: counts rendered windows (<signal>_line_img.npy) -> expected image encodes = 2 x windows; cap 8000.
gate:   PRIMARY = 0be0fc5 evaluation.py global JSON (window_wise_metrics, TP/FP/FN pooled over signals per alpha),
        F1-max over alpha in {0.1, 0.01, 0.001}; |F1max - Table 1| <= 0.05 for EACH dataset -> R_REPRODUCED.
        Independent recomputation of the primary counts with the upstream functions (must match exactly).
        DESCRIPTIVE = Orion contextual_confusion_matrix(weighted=False) @10b76ac on the same detections; detections
        per true event. Descriptive numbers never change the gate.
Usage: python evaluate_phase_r.py {budget|gate} <checkout> <run_dir>
"""
import ast, importlib.util, json, math, os, pathlib, sys
import numpy as np
import pandas as pd

DATASETS = ["YAHOOA3", "artificialWithAnomaly", "realAdExchange"]
ALPHAS = [0.1, 0.01, 0.001]
REF = {"YAHOOA3": {0.1: 0.614, 0.01: 0.449, 0.001: 0.329, "F1max": 0.614},
       "artificialWithAnomaly": {0.1: 0.26, 0.01: 0.545, 0.001: 0.286, "F1max": 0.545},
       "realAdExchange": {0.1: 0.4, 0.01: 0.615, 0.001: 0.353, "F1max": 0.615}}
TOL, CAP, W, RATIO = 0.05, 8000, 240, 4.0

def files_of(data):
    meta = pd.read_csv(data / "datasets_multivariate.csv", header=None, names=["dataset", "files"])
    return {d: list(ast.literal_eval(meta[meta["dataset"].str.strip() == d].iloc[0]["files"])) for d in DATASETS}

def budget(co, run):
    data, res = co / "data" / "raw", co / "results"; n = {}
    for d, fs in files_of(data).items():
        n[d] = int(sum(np.load(res / d / f / f"{f}_line_img.npy", mmap_mode="r").shape[0] for f in fs))
    enc = 2 * sum(n.values()); out = {"windows": n, "expected_image_encodes": enc, "cap": CAP, "pass": enc <= CAP}
    (run / "budget.json").write_text(json.dumps(out, indent=2)); print(json.dumps(out))
    sys.exit(0 if out["pass"] else 4)

def f1(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0; r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m); return m

def gate(co, run):
    data, res = co / "data" / "raw", co / "results"
    eu = load(co / "src" / "evaluation" / "evaluation_utils.py", "eu")
    sys.path.insert(0, str(run / "orion_eval")); from orion.evaluation import contextual as oc
    an = pd.read_csv(data / "anomalies.csv"); an = dict(zip(an["signal"], an["events"].apply(ast.literal_eval)))
    rows, frag, blocked, mism, out = [], [], [], [], {}
    for d, fs in files_of(data).items():
        g = res / d / "vision_gpt_global_metrics_window.json"
        if not g.exists():
            blocked.append(f"{d}: upstream global metrics missing"); continue
        G = json.loads(g.read_text())
        pooled = {a: dict(TP=0, FP=0, FN=0, otp=0, ofp=0, ofn=0) for a in ALPHAS}
        for f in fs:
            sp = res / d / f / f"{f}_agg.npy"
            if not sp.exists():
                blocked.append(f"{d}/{f}: no score file"); continue
            ts = pd.read_csv(data / f"{f}.csv")["timestamp"].tolist(); T = len(ts)
            truth = [(int(np.searchsorted(ts, s, side="left")), int(np.searchsorted(ts, e, side="right") - 1)) for s, e in an[f]]
            step = int(W / RATIO); nw = int((T - W) / step) + 1
            aligned = eu.align_anomaly_vector(np.load(sp), T, W, step, nw)
            for a in ALPHAS:
                det, thr, _ = eu.compute_detection_intervals(aligned, a, smoothing=True)
                rec = eu.make_window_eval_record(truth, det, threshold=thr)
                for k in ("TP", "FP", "FN"):
                    pooled[a][k] += int(rec[k])
                _, ofp, ofn, otp = oc.contextual_confusion_matrix(truth, [tuple(x) for x in det], start=0, end=T - 1, weighted=False)
                pooled[a]["otp"] += otp; pooled[a]["ofp"] += ofp; pooled[a]["ofn"] += ofn
                for s, e in truth:
                    frag.append({"dataset": d, "alpha": a, "true_len": e - s + 1,
                                 "n_overlapping_detections": sum(1 for x, y in det if not (y < s or e < x))})
        per = {}
        for a in ALPHAS:
            ga = G.get(str(a)) or G.get(repr(a))
            P = pooled[a]
            if ga is None or any(int(ga[k]) != P[k] for k in ("TP", "FP", "FN")):
                mism.append({"dataset": d, "alpha": a, "upstream": ga and {k: ga[k] for k in ("TP", "FP", "FN")},
                             "recomputed": {k: P[k] for k in ("TP", "FP", "FN")}})
            src = ga if ga is not None else P
            p, r, F = f1(int(src["TP"]), int(src["FP"]), int(src["FN"]))
            op_, or_, oF = f1(P["otp"], P["ofp"], P["ofn"])
            per[a] = F
            rows.append({"dataset": d, "alpha": a, "TP": int(src["TP"]), "FP": int(src["FP"]), "FN": int(src["FN"]),
                         "precision": round(p, 4), "recall": round(r, 4), "F1_primary": round(F, 4),
                         "F1_paper": REF[d][a], "delta": round(F - REF[d][a], 4),
                         "orion_tp": P["otp"], "orion_fp": P["ofp"], "orion_fn": P["ofn"], "F1_orion_unweighted": round(oF, 4)})
        fm = max(per.values()); out[d] = {"F1max_primary": round(fm, 4), "argmax_alpha": max(per, key=per.get),
                                          "F1max_paper": REF[d]["F1max"], "delta": round(fm - REF[d]["F1max"], 4),
                                          "within_tol": abs(fm - REF[d]["F1max"]) <= TOL}
    if blocked:
        verdict = "R_DATA_OR_LICENSE_BLOCKED"
    elif all(out[d]["within_tol"] for d in DATASETS):
        verdict = "R_REPRODUCED"
    else:
        verdict = "R_REPRO_GAP_STOP"
    fr = pd.DataFrame(frag)
    fsum = (fr.groupby(["dataset", "alpha"]).agg(true_events=("true_len", "size"),
            events_detected=("n_overlapping_detections", lambda x: int((x > 0).sum())),
            events_split_2plus=("n_overlapping_detections", lambda x: int((x >= 2).sum())),
            max_detections_per_event=("n_overlapping_detections", "max")).reset_index()) if len(fr) else pd.DataFrame()
    pd.DataFrame(rows).to_csv(run / "phase_r_per_alpha.csv", index=False)
    fsum.to_csv(run / "phase_r_fragmentation.csv", index=False)
    summ = {"verdict": verdict, "tolerance": TOL, "datasets": out, "blocked": blocked,
            "primary_recompute_mismatches": mism,
            "budget": json.loads((run / "budget.json").read_text()) if (run / "budget.json").exists() else None,
            "wall": json.loads((run / "logs" / "wall.json").read_text()) if (run / "logs" / "wall.json").exists() else None}
    (run / "phase_r_verdict.json").write_text(json.dumps(summ, indent=2, default=str)); print(json.dumps(summ, default=str))

if __name__ == "__main__":
    mode, co, run = sys.argv[1], pathlib.Path(sys.argv[2]).resolve(), pathlib.Path(sys.argv[3]).resolve()
    budget(co, run) if mode == "budget" else gate(co, run)
