"""E1b (v3): are the PUBLISHED ViT4TS/VLM4TS precision/recall values consistent with per-true-interval counting?

Pure arithmetic on numbers already in this folder; no model, no data download.
Inputs:
  vlm4ts_paper_precision_recall_parsed.csv  (paper Tables 7-9, 3-decimal P/R; VLM4TS-Tweets
                                             precision swap restored as documented there)
  vlm4ts_dataset_geometry.csv               (event counts N per dataset, checked against Orion
                                             anomalies.csv and paper Table 4)
Logic: under pooled counting, R = TP/(TP+FN) and P = TP/(TP+FP) with FN = N - h, where h is the
number of true events hit. Per-true-interval counting (Orion unweighted contextual) has TP = h.
The VLM4TS repo rule counts TP once per (detection, overlapped truth) pair, so TP >= h.

v3 (Reviewer comment on #20, 2026-10-24): v2 searched only TP in [c-3, c+3] around
c = R*FN/(1-R) and FP in a +-3 window, which is NOT exhaustive (6/66 solution counts were too
low, e.g. ViT4TS MSL alpha=0.1 1,905 vs 20,305). v3 derives the complete integer bounds from the
3-decimal rounding intervals |R - TP/(TP+FN)| <= 5e-4 and |P - TP/(TP+FP)| <= 5e-4 and counts
FP solutions in closed form, with exact endpoint checks.

These are ALGEBRAIC integer solutions of the ratio equations; no interval-geometry constraint is
imposed, so not every counted solution is realisable by actual detections. Both reported
conclusions remain valid under that caveat: (i) 'no solution with TP == h' rules out
per-true-interval counting for any geometry; (ii) the maximum per-truth F1 over algebraic
solutions is an upper bound for any realisable solution.
Per-true-interval F1 for a solution is 2h / (h + FP + N); for fixed h it is maximised by the
smallest feasible FP.
Assumptions (stated, not verified here): published cells are pooled over signals with the repo
rule; N equals the Orion event count; values are rounded to 3 decimals; transcription is correct.

Usage: python e1_published_consistency.py [evidence_dir]    (runs self-tests first)
"""
import math
import pathlib
import sys

import numpy as np
import pandas as pd

EPS = 5e-4
SLACK = 1e-12


def exact_cell(P, R, n, eps=EPS):
    """Exhaustive algebraic integer solutions (TP, h, FP) for one published cell."""
    out = {"n_integer_solutions": 0, "per_truth_consistent": None, "min_extra_TP": None,
           "F1_per_truth_upper": None, "max_TP": None, "unbounded": False}
    if not (P > 0 and R > 0):
        return out
    r_lo, r_hi = max(R - eps, 0.0), R + eps
    p_lo, p_hi = max(P - eps, 1e-12), min(P + eps, 1.0)
    if r_hi >= 1:  # TP could be arbitrarily large; never happens in Tables 7-9 (max R = 0.98)
        out["unbounded"] = True
        out["n_integer_solutions"] = None
        return out
    count, consistent, best_f1, min_extra, max_tp = 0, False, None, None, 0
    for h in range(n + 1):
        fn = n - h
        if fn == 0:
            continue  # would force R == 1, outside r_hi < 1
        tp_lo = max(h, 1, math.ceil(r_lo * fn / (1 - r_lo) - 1e-9))
        tp_hi = math.floor(r_hi * fn / (1 - r_hi) + 1e-9)
        if tp_hi < tp_lo:
            continue
        tp = np.arange(tp_lo, tp_hi + 1, dtype=np.int64)
        tp = tp[np.abs(tp / (tp + fn) - R) <= eps + SLACK]
        if tp.size == 0:
            continue
        fp_lo = np.maximum(np.ceil(tp * (1 - p_hi) / p_hi - 1e-9).astype(np.int64), 0)
        fp_hi = np.floor(tp * (1 - p_lo) / p_lo + 1e-9).astype(np.int64)
        while True:  # exact check of the lower end
            bad = (fp_lo <= fp_hi) & (np.abs(tp / (tp + fp_lo) - P) > eps + SLACK)
            if not bad.any():
                break
            fp_lo = np.where(bad, fp_lo + 1, fp_lo)
        while True:  # exact check of the upper end
            bad = (fp_lo <= fp_hi) & (np.abs(tp / (tp + fp_hi) - P) > eps + SLACK)
            if not bad.any():
                break
            fp_hi = np.where(bad, fp_hi - 1, fp_hi)
        cnt = np.clip(fp_hi - fp_lo + 1, 0, None)
        ok = cnt > 0
        if not ok.any():
            continue
        count += int(cnt.sum())
        max_tp = max(max_tp, int(tp[ok].max()))
        extra = int((tp[ok] - h).min())
        min_extra = extra if min_extra is None else min(min_extra, extra)
        if (tp[ok] == h).any():
            consistent = True
        f1 = 2 * h / (h + int(fp_lo[ok].min()) + n)
        best_f1 = f1 if best_f1 is None else max(best_f1, f1)
    if count:
        out.update(n_integer_solutions=count, per_truth_consistent=consistent, min_extra_TP=min_extra,
                   F1_per_truth_upper=round(best_f1, 3), max_TP=max_tp)
    return out


def brute_force(P, R, n, tp_max, fp_max, eps=EPS):
    c = 0
    for h in range(n + 1):
        fn = n - h
        for tp in range(max(h, 1), tp_max):
            if fn == 0 or abs(tp / (tp + fn) - R) > eps + SLACK:
                continue
            for fp in range(fp_max):
                if abs(tp / (tp + fp) - P) <= eps + SLACK:
                    c += 1
    return c


def self_test():
    # (1) regression near R ~ 1: solutions far beyond the v2 window c +- 3 must be counted
    P, R, n = 0.5, 0.996, 10
    ex = exact_cell(P, R, n)
    bf = brute_force(P, R, n, tp_max=6000, fp_max=7000)
    assert ex["n_integer_solutions"] == bf, (ex, bf)
    c_center = R * n / (1 - R)  # v2 centre for h = 0
    assert ex["max_TP"] > c_center + 3, "regression case must exercise TP far from the v2 window"
    # (2) the two cells the Reviewer recomputed
    assert exact_cell(0.271, 0.978, 36)["n_integer_solutions"] == 20305
    assert exact_cell(0.543, 0.980, 200)["n_integer_solutions"] == 1117875
    # (3) small published cell, brute force with generous caps
    assert exact_cell(0.152, 0.909, 6)["n_integer_solutions"] == brute_force(0.152, 0.909, 6, 400, 2000)
    print("self-tests passed (R~1 regression, Reviewer spot checks, brute-force cross-check)")


def main():
    self_test()
    d = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    pr = pd.read_csv(d / "vlm4ts_paper_precision_recall_parsed.csv")
    n_events = pd.read_csv(d / "vlm4ts_dataset_geometry.csv").set_index("dataset")["n_events"].to_dict()
    rows = []
    for method, pcol, rcol in [("ViT4TS", "P_vit", "R_vit"), ("VLM4TS", "P_vlm_used_for_delta", "R_vlm")]:
        for _, r in pr.iterrows():
            n = int(n_events[r.dataset])
            P, R = float(r[pcol]), float(r[rcol])
            res = exact_cell(P, R, n)
            rows.append({
                "method": method, "dataset": r.dataset, "alpha": r.alpha, "N_events": n,
                "P_published": P, "R_published": R,
                "F1_published": round(2 * P * R / (P + R), 3) if P + R > 0 else 0.0,
                "n_integer_solutions": res["n_integer_solutions"],
                "per_truth_consistent": res["per_truth_consistent"],
                "min_extra_TP": res["min_extra_TP"],
                "F1_per_truth_upper": res["F1_per_truth_upper"],
                "max_TP_algebraic": res["max_TP"],
                "solution_type": "algebraic integer solutions of the rounded ratio equations (no interval-geometry constraint)",
            })
    cells = pd.DataFrame(rows)
    cells.to_csv(d / "e1_published_pr_integer_consistency.csv", index=False)
    fm = (cells.groupby(["method", "dataset"])
          .agg(F1max_published=("F1_published", "max"), F1max_per_truth_upper=("F1_per_truth_upper", "max"))
          .reset_index())
    fm["gap_lower_bound"] = (fm.F1max_published - fm.F1max_per_truth_upper).round(3)
    fm.to_csv(d / "e1_published_f1max_per_truth_bound.csv", index=False)
    for m, g in cells.groupby("method"):
        bad = int((g.per_truth_consistent == False).sum())  # noqa: E712
        none = int((g.n_integer_solutions == 0).sum())
        print(f"{m}: {bad}/{len(g)} cells have no per-truth-consistent integer solution; {none} cells have no solution at all")
    print(fm.to_string(index=False))


if __name__ == "__main__":
    main()
