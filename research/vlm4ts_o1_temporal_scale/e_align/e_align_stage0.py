"""E-ALIGN Stage 0 (pre-registered in E_ALIGN_PROTOCOL.md): signed peak offset of EXISTING ViT4TS scores around
Yahoo A3 point events. Zero image encodes; reads Phase R (w240) and G1-B (w28) `_agg.npy` plus the Phase R labels.

For every A3 event [a,b] with b-a <= 1 (point event) and no other event within +-R (R=40) of it:
  offset = argmax_{t in [a-R, b+R]} s(t) - a   (first index on ties)
for s = s_raw (upstream align_anomaly_vector output) and s_ewma (upstream compute_detection_intervals smoothing),
for arm A = w240/s60 (Phase R) and arm B = w28/s7 (G1-B, pilot20 + confirm80).
Primary statistic: median offset of arm A raw. Decision (fixed before running):
  |median| <= 2            -> E_ALIGN_STOP_NEGLIGIBLE   (no Stage 1)
  median <= -3             -> STAGE0_SUPPORTS_SHIFT     (run Stage 1)
  median >= +3             -> STAGE0_CONTRADICTS_DIRECTION (no Stage 1)
  otherwise (2<|m|<3)      -> STAGE0_AMBIGUOUS          (no Stage 1)
Outputs only derived aggregates (no raw values / labels / per-point scores).
Usage: python e_align_stage0.py <RUN=$HOME/vlm4ts_phase_r> <OUT>
"""
import json, pathlib, sys
import numpy as np, pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(1, str(HERE.parent / "g1"))  # flat staging or repo layout
import g1_pilot_metrics as gp  # sealed G1 helpers: labels(), load(), setup()

R = 40
PILOT = set(gp.SERIES)
ARMS = {"A": (240, 60), "B": (28, 7)}

def arm_path(run, arm, f):
    if arm == "A":
        return run / "VLM4TS" / "results" / "YAHOOA3" / f / f"{f}_agg.npy"
    root = run / ("g1_pilot" if f in PILOT else "g1_confirm") / "VLM4TS_B" / "results" / "YAHOOA3"
    return root / f / f"{f}_agg.npy"

def main(run, out):
    run, out = pathlib.Path(run).resolve(), pathlib.Path(out).resolve(); out.mkdir(parents=True, exist_ok=True)
    co = run / "VLM4TS"
    eu, oc, data, an = gp.setup(co, co)
    rows, missing, n_ev, n_excl = [], [], 0, 0
    for k in range(1, 101):
        f = f"A3Benchmark-TS{k}"
        T, iv, lab = gp.labels(data, f, an)
        S = {}
        for arm, (w, s) in ARMS.items():
            p = arm_path(run, arm, f)
            if not p.exists():
                missing.append(f"{arm}/{f}"); continue
            n = int((T - w) / s) + 1
            al = eu.align_anomaly_vector(np.load(p), T, w, s, n)
            _, _, ew = eu.compute_detection_intervals(al, 0.01, smoothing=True)
            S[arm] = {"raw": al, "ewma": ew}
        for j, (a, b) in enumerate(iv):
            n_ev += 1
            if b - a > 1:
                n_excl += 1; continue
            others = [x for i, x in enumerate(iv) if i != j]
            if any(not (y < a - R or x > b + R) for x, y in others):
                n_excl += 1; continue
            lo, hi = max(0, a - R), min(T - 1, b + R)
            rec = {"series": f, "pilot": f in PILOT, "event_start": a}
            for arm in S:
                for kind in ("raw", "ewma"):
                    seg = S[arm][kind][lo:hi + 1]
                    rec[f"{arm}_{kind}"] = int(lo + int(np.argmax(seg)) - a)
            rows.append(rec)
    D = pd.DataFrame(rows)
    summ = {"radius": R, "events_total": n_ev, "events_excluded": n_excl, "events_used": int(len(D)), "missing": missing}
    for col in [c for c in D.columns if c[:2] in ("A_", "B_")]:
        v = D[col].to_numpy()
        summ[col] = {"median": float(np.median(v)), "mean": float(np.mean(v)), "q10": float(np.quantile(v, .1)),
                     "q25": float(np.quantile(v, .25)), "q75": float(np.quantile(v, .75)), "q90": float(np.quantile(v, .9)),
                     "share_exact0": float(np.mean(v == 0)), "share_abs_le2": float(np.mean(np.abs(v) <= 2)),
                     "share_in_m16_m1": float(np.mean((v >= -16) & (v <= -1))), "share_in_p1_p16": float(np.mean((v >= 1) & (v <= 16)))}
        hist = pd.Series(v).value_counts().sort_index()
        summ[col]["hist"] = {int(k): int(x) for k, x in hist.items()}
    # per-series medians (robustness: series-level sign test)
    ps = D.groupby("series")["A_raw"].median()
    summ["A_raw_series_median_neg"] = int((ps < 0).sum()); summ["A_raw_series_median_pos"] = int((ps > 0).sum())
    summ["A_raw_series_median_zero"] = int((ps == 0).sum())
    m = summ["A_raw"]["median"]
    if missing:
        verdict = "E_ALIGN_STAGE0_TECH_FAIL"
    elif abs(m) <= 2:
        verdict = "E_ALIGN_STOP_NEGLIGIBLE"
    elif m <= -3:
        verdict = "STAGE0_SUPPORTS_SHIFT"
    elif m >= 3:
        verdict = "STAGE0_CONTRADICTS_DIRECTION"
    else:
        verdict = "STAGE0_AMBIGUOUS"
    summ["verdict"] = verdict
    summ["prediction_H_A"] = {"A_raw_median_in": [-12, -3], "A_ewma_abs_le": 3, "B_raw_median_in": [-3, 0]}
    summ["prediction_check"] = {"A_raw": bool(-12 <= m <= -3), "A_ewma": bool(abs(summ["A_ewma"]["median"]) <= 3),
                                "B_raw": bool(-3 <= summ["B_raw"]["median"] <= 0)}
    (out / "e_align_stage0_summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != "hist"}) for k, v in summ.items()}, indent=1))

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
