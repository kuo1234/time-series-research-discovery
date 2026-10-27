"""G1 A/B pilot metrics (sealed with G1_PILOT_PROTOCOL.md v2; #20 Reviewer 6383877073).

modes:
  det   <phase_r_co> <adet_co> <out>               A determinism: TS2, TS4 re-run vs Phase R scores.
                                                    PASS iff max|dscore| <= 1e-4 AND identical TP/FP/FN at all alphas.
                                                    exit 0 = PASS, 5 = FAIL.
  final <a_co> <b_co> <phase_r_co> <out> <a_src>   metrics + pilot verdict (a_src = phase_r | adet_rerun).
Arms: A w=240 s=60; B w=28 s=7 (both full-width). Upstream functions used as-is (evaluation_utils.py from <b_co>).
Common LABEL-INDEPENDENT mask per series (from T only, identical for both arms): keep t < min(covA - 2, covB),
  i.e. drop A's edge index covA-2.. and every extrapolated tail index of either arm. Main metrics use the full length.
M1 = sklearn average_precision_score(point labels, s_raw = aligned score); M2 = same on s_ewma (upstream EWMA output of
compute_detection_intervals). macro = mean over the 20 pilot series. M4 = pooled per-alpha F1 (repo count + Orion
unweighted), M5 = F1-max. Pilot verdict uses ONLY full-length macro dM1 = mean(M1_B - M1_A):
  G1P_TECH_FAIL (missing score / B upstream-vs-recomputed count mismatch) | G1P_FUTILITY_STOP (dM1 <= 0) |
  G1P_PROCEED_REQUEST (dM1 > 0). No significance claim; pilot series are never part of the G1 confirm set.
"""
import ast, importlib.util, json, pathlib, sys
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

SERIES = [f"A3Benchmark-TS{k}" for k in [2, 4, 5, 13, 23, 29, 31, 39, 42, 47, 50, 53, 59, 61, 63, 66, 71, 73, 88, 89]]
DET = ["A3Benchmark-TS2", "A3Benchmark-TS4"]
ALPHAS = [0.1, 0.01, 0.001]
ARMS = {"A": (240, 60), "B": (28, 7)}
D = "YAHOOA3"

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m); return m

def labels(data, f, an):
    ts = pd.read_csv(data / f"{f}.csv")["timestamp"].tolist(); T = len(ts)
    iv = [(int(np.searchsorted(ts, s, side="left")), int(np.searchsorted(ts, e, side="right") - 1)) for s, e in an[f]]
    lab = np.zeros(T, bool)
    for a, b in iv:
        lab[a:b + 1] = True
    return T, iv, lab

def aligned(eu, co, f, T, w, s):
    p = co / "results" / D / f / f"{f}_agg.npy"
    if not p.exists():
        return None, None
    n = int((T - w) / s) + 1
    return eu.align_anomaly_vector(np.load(p), T, w, s, n), n

def counts(eu, oc, iv, al, T):
    out = {}
    for a in ALPHAS:
        det, thr, sm = eu.compute_detection_intervals(al, a, smoothing=True)
        rec = eu.make_window_eval_record(iv, det, threshold=thr)
        _, ofp, ofn, otp = oc.contextual_confusion_matrix(iv, [tuple(x) for x in det], start=0, end=T - 1, weighted=False)
        out[a] = dict(TP=int(rec["TP"]), FP=int(rec["FP"]), FN=int(rec["FN"]), otp=otp, ofp=ofp, ofn=ofn, det=det, ewma=sm)
    return out

def f1(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0; r = tp / (tp + fn) if tp + fn else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0

def setup(any_co, phase_r_co):
    eu = load(any_co / "src" / "evaluation" / "evaluation_utils.py", "eu")
    sys.path.insert(0, str(phase_r_co.parent / "orion_eval")); from orion.evaluation import contextual as oc
    data = phase_r_co / "data" / "raw"
    an = pd.read_csv(data / "anomalies.csv"); an = dict(zip(an["signal"], an["events"].apply(ast.literal_eval)))
    return eu, oc, data, an

def det_mode(pr_co, ad_co, out):
    eu, oc, data, an = setup(pr_co, pr_co); res = {}; ok = True
    for f in DET:
        T, iv, _ = labels(data, f, an); w, s = ARMS["A"]
        a0, _ = aligned(eu, pr_co, f, T, w, s); a1, _ = aligned(eu, ad_co, f, T, w, s)
        if a0 is None or a1 is None:
            res[f] = "missing"; ok = False; continue
        r0 = np.load(pr_co / "results" / D / f / f"{f}_agg.npy"); r1 = np.load(ad_co / "results" / D / f / f"{f}_agg.npy")
        c0, c1 = counts(eu, oc, iv, a0, T), counts(eu, oc, iv, a1, T)
        same = all(c0[a][k] == c1[a][k] for a in ALPHAS for k in ("TP", "FP", "FN"))
        mx = float(np.max(np.abs(r0 - r1))) if r0.shape == r1.shape else float("inf")
        res[f] = {"max_abs_dscore": mx, "counts_identical": same}; ok &= (mx <= 1e-4) and same
    res["verdict"] = "A_DETERMINISM_PASS" if ok else "A_DETERMINISM_FAIL"
    (out / "g1_pilot_determinism.json").write_text(json.dumps(res, indent=2)); print(json.dumps(res))
    sys.exit(0 if ok else 5)

def final_mode(a_co, b_co, pr_co, out, a_src):
    eu, oc, data, an = setup(b_co, pr_co)
    per, pooled, desc, missing, frag = [], {arm: {a: dict(TP=0, FP=0, FN=0, otp=0, ofp=0, ofn=0) for a in ALPHAS} for arm in ARMS}, [], [], []
    for f in SERIES:
        T, iv, lab = labels(data, f, an)
        covA = 240 + ((T - 240) // 60) * 60; covB = 28 + ((T - 28) // 7) * 7
        keep = np.arange(T) < min(covA - 2, covB)
        row = {"series": f, "T": T, "label_points": int(lab.sum()), "events": len(iv), "mask_kept": int(keep.sum())}
        for arm, co in (("A", a_co), ("B", b_co)):
            w, s = ARMS[arm]; al, n = aligned(eu, co, f, T, w, s)
            if al is None:
                missing.append(f"{arm}/{f}"); continue
            c = counts(eu, oc, iv, al, T); ew = c[ALPHAS[0]]["ewma"]
            row.update({f"M1_{arm}": average_precision_score(lab, al), f"M2_{arm}": average_precision_score(lab, ew),
                        f"M1mask_{arm}": average_precision_score(lab[keep], al[keep]), f"M2mask_{arm}": average_precision_score(lab[keep], ew[keep]),
                        f"windows_{arm}": n})
            for a in ALPHAS:
                for k in ("TP", "FP", "FN", "otp", "ofp", "ofn"):
                    pooled[arm][a][k] += c[a][k]
                for (x, y) in iv:
                    frag.append({"arm": arm, "alpha": a, "n_det": sum(1 for p, q in c[a]["det"] if not (q < x or y < p))})
            starts = np.arange(n) * s
            ev_per_win = [sum(1 for x, y in iv if not (y < st or st + w - 1 < x)) for st in starts]
            desc.append({"series": f, "arm": arm, "windows": n, "events_per_window_mean": float(np.mean(ev_per_win)),
                         "events_per_window_max": int(np.max(ev_per_win)), "share_windows_with_event": float(np.mean(np.array(ev_per_win) > 0)),
                         **{f"raw_{q}": float(v) for q, v in zip(["mean", "std", "q50", "q95", "q99"], [al.mean(), al.std(), *np.quantile(al, [.5, .95, .99])])},
                         **{f"ewma_{q}": float(v) for q, v in zip(["mean", "std", "q50", "q95", "q99"], [ew.mean(), ew.std(), *np.quantile(ew, [.5, .95, .99])])}})
        per.append(row)
    P = pd.DataFrame(per)
    for m in ("M1", "M2", "M1mask", "M2mask"):
        if f"{m}_A" in P and f"{m}_B" in P:
            P[f"d{m}"] = P[f"{m}_B"] - P[f"{m}_A"]
    # B: upstream global JSON (20 series) must equal recomputed pooled counts
    mism = []
    g = b_co / "results" / D / "vision_gpt_global_metrics_window.json"
    if g.exists():
        G = json.loads(g.read_text())
        for a in ALPHAS:
            ga = G.get(str(a))
            if ga is None or any(int(ga[k]) != pooled["B"][a][k] for k in ("TP", "FP", "FN")):
                mism.append(a)
    else:
        mism.append("B global json missing")
    pa = []
    for arm in ARMS:
        for a in ALPHAS:
            q = pooled[arm][a]
            pa.append({"arm": arm, "alpha": a, "TP": q["TP"], "FP": q["FP"], "FN": q["FN"], "F1_repo": round(f1(q["TP"], q["FP"], q["FN"]), 4),
                       "orion_tp": q["otp"], "orion_fp": q["ofp"], "orion_fn": q["ofn"], "F1_orion_unweighted": round(f1(q["otp"], q["ofp"], q["ofn"]), 4)})
    PA = pd.DataFrame(pa)
    fr = pd.DataFrame(frag)
    FR = fr.groupby(["arm", "alpha"]).agg(events=("n_det", "size"), detected=("n_det", lambda x: int((x > 0).sum())),
                                          split_2plus=("n_det", lambda x: int((x >= 2).sum())), max_det=("n_det", "max")).reset_index() if len(fr) else pd.DataFrame()
    summ = {"a_source": a_src, "n_series": len(SERIES), "missing": missing, "b_count_mismatch": mism}
    if not missing:
        for m in ("M1", "M2", "M1mask", "M2mask"):
            summ[f"macro_{m}_A"] = round(float(P[f"{m}_A"].mean()), 4); summ[f"macro_{m}_B"] = round(float(P[f"{m}_B"].mean()), 4)
            summ[f"macro_d{m}"] = round(float(P[f"d{m}"].mean()), 4)
            summ[f"series_d{m}_positive"] = int((P[f"d{m}"] > 0).sum())
        summ["F1max_repo"] = {arm: float(PA[PA.arm == arm].F1_repo.max()) for arm in ARMS}
        summ["F1max_orion_unweighted"] = {arm: float(PA[PA.arm == arm].F1_orion_unweighted.max()) for arm in ARMS}
    if missing or mism:
        summ["verdict"] = "G1P_TECH_FAIL"
    else:
        summ["verdict"] = "G1P_PROCEED_REQUEST" if summ["macro_dM1"] > 0 else "G1P_FUTILITY_STOP"
    summ["scope_note"] = "pilot only; no significance claim; FUTILITY_STOP stops only further GPU on fixed w=28, not O1 label-free adaptive selection"
    P.round(5).to_csv(out / "g1_pilot_per_series.csv", index=False); PA.to_csv(out / "g1_pilot_per_alpha.csv", index=False)
    pd.DataFrame(desc).round(5).to_csv(out / "g1_pilot_descriptives.csv", index=False); FR.to_csv(out / "g1_pilot_fragmentation.csv", index=False)
    (out / "g1_pilot_verdict.json").write_text(json.dumps(summ, indent=2)); print(json.dumps(summ, indent=1))

if __name__ == "__main__":
    mode = sys.argv[1]; p = [pathlib.Path(x).resolve() for x in sys.argv[2:5]]
    if mode == "det":
        out = p[2]; out.mkdir(parents=True, exist_ok=True); det_mode(p[0], p[1], out)
    else:
        out = pathlib.Path(sys.argv[5]).resolve(); out.mkdir(parents=True, exist_ok=True)
        final_mode(p[0], p[1], p[2], out, sys.argv[6])
