"""E1b: are the PUBLISHED ViT4TS/VLM4TS precision/recall values consistent with per-true-interval counting?

Pure arithmetic on numbers already in this folder; no model, no data download.
Inputs:
  vlm4ts_paper_precision_recall_parsed.csv  (paper Tables 7-9, 3-decimal P/R; VLM4TS-Tweets
                                             precision swap restored as documented there)
  vlm4ts_dataset_geometry.csv               (event counts N per dataset, checked against Orion
                                             anomalies.csv and paper Table 4)
Logic: under pooled counting, R = TP/(TP+FN) and P = TP/(TP+FP) with FN = N - h, where h is the
number of true events hit. Per-true-interval counting (Orion unweighted contextual) has TP = h.
The VLM4TS repo rule counts TP once per (detection, overlapped truth) pair, so TP >= h.
We enumerate all integer (TP, h, FP) matching the published 3-decimal P and R (tolerance 5e-4).
If no solution has TP == h, the published cell cannot come from per-true-interval counting.
Per-true-interval F1 for a solution is 2h / (h + FP + N); we report its maximum over solutions
(an UPPER bound on the per-truth F1 implied by the published cell).
Assumptions (stated, not verified here): published cells are pooled over signals with the repo
rule; N equals the Orion event count; values are rounded to 3 decimals; transcription is correct.

Usage: python e1_published_consistency.py [evidence_dir]
"""
import math
import pathlib
import sys

import pandas as pd

TOL = 5e-4 + 1e-9


def solutions(P, R, n):
    sols = []
    if not (P > 0 and R > 0) or R >= 1:
        return sols
    for h in range(n + 1):
        fn = n - h
        c = R * fn / (1 - R)
        for tp in range(max(h, 1, math.floor(c - 3)), math.ceil(c + 3) + 1):
            if abs(tp / (tp + fn) - R) > TOL:
                continue
            fpc = tp * (1 - P) / P
            for fp in range(max(0, math.floor(fpc - 3)), math.ceil(fpc + 3) + 1):
                if abs(tp / (tp + fp) - P) <= TOL:
                    sols.append((tp, h, fp))
    return sols


def main():
    d = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    pr = pd.read_csv(d / "vlm4ts_paper_precision_recall_parsed.csv")
    n_events = pd.read_csv(d / "vlm4ts_dataset_geometry.csv").set_index("dataset")["n_events"].to_dict()
    rows = []
    for method, pcol, rcol in [("ViT4TS", "P_vit", "R_vit"), ("VLM4TS", "P_vlm_used_for_delta", "R_vlm")]:
        for _, r in pr.iterrows():
            n = int(n_events[r.dataset])
            P, R = float(r[pcol]), float(r[rcol])
            sols = solutions(P, R, n)
            rows.append({
                "method": method, "dataset": r.dataset, "alpha": r.alpha, "N_events": n,
                "P_published": P, "R_published": R,
                "F1_published": round(2 * P * R / (P + R), 3) if P + R > 0 else 0.0,
                "n_integer_solutions": len(sols),
                "per_truth_consistent": (any(tp == h for tp, h, _ in sols) if sols else None),
                "min_extra_TP": (min(tp - h for tp, h, _ in sols) if sols else None),
                "F1_per_truth_upper": (round(max(2 * h / (h + fp + n) for _, h, fp in sols), 3) if sols else None),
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
