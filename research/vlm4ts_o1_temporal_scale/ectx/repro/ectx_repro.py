"""E-CTX-0 repro supplement (Reviewer review 5754763953, section 4). CPU only and 0 encodes. Reads the retained kuo
raw files (gen/series/*.npz, score/scores/*.npz) and imports the SEALED ectx_analyze.py (f8ee9fe) unchanged.
(1) Re-computes E1/E2 with the same RNG sequence as the sealed run (default_rng(20261103): E1 bootstrap first,
    then E2) and compares them with the committed ectx_result.json.
(2) Writes per-series sufficient statistics.
(3) POSTHOC / NOT_CONFIRMED: baseline-subtracted fused time-score shift and localisation.
Row-origin attribution of the 0.25 row-quantile is NOT available: only 1-D time scores were saved, the 2-D maps
were not, and re-encoding is not authorised.
Usage: python ectx_repro.py <GEN_DIR> <SCORE_DIR> <COMMITTED_RESULT_JSON> <OUT>"""
import sys, json, csv, pathlib, numpy as np
GEN_, SC_, RES_, OUT_ = sys.argv[1:5]
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.argv = [sys.argv[0], GEN_, SC_, OUT_]           # sealed analyzer reads GEN, SC, OUT from argv[1:4]
import ectx_analyze as A
OUT = pathlib.Path(OUT_); OUT.mkdir(parents=True, exist_ok=True)

def counts(s, sel):                                 # analysable k (BENIGN + >= 1 ANOM valid) and FG admissible patches
    fg = s["fg"][A.BASEWIN]; ks, npatch = 0, []
    for k in range(15):
        idx = {int(t): i for i, (kk, t) in enumerate(zip(s["k"], s["t"])) if kk == k and s["valid"][i]}
        if A.BEN not in idx or not any(a in idx for a in A.ANOM): continue
        ks += 1; d = np.abs(A.COL - k); npatch += [int((fg & s["ident"][i] & sel(d)).sum()) for i in idx.values()]
    return ks, int(np.median(npatch)) if npatch else 0

def main():
    man, S = A.load(); rng = np.random.default_rng(A.SEED); strata = [s["bg"] for s in S]
    near = lambda d: (d >= 1) & (d <= 2); far1 = lambda d: d >= 1
    G = np.array([A.selfsig(s, "A0") for s in S])
    e1 = A.matched(S, "A0", A.D_metric, near); b1 = A.boot(e1, strata, rng)
    e2 = A.matched(S, "A0", A.far_metric, far1); b2 = A.boot(e2, strata, rng)
    com = json.loads(pathlib.Path(RES_).read_text())
    rep = {"E1_replayed": {"est": b1[0], "ci95": [b1[1], b1[2]]}, "E2_replayed": {"est": b2[0], "ci95": [b2[1], b2[2]]},
           "E1_committed": {"est": com["E1"]["delta_feat"], "ci95": com["E1"]["ci95"]},
           "E2_committed": {"est": com["E2"]["delta_FAR"], "ci95": com["E2"]["ci95"]},
           "G_bar_replayed": float(G.mean()), "G_bar_committed": com["evaluability"]["G_bar"]}
    rep["max_abs_diff"] = float(max(abs(b1[0] - com["E1"]["delta_feat"]), abs(b1[1] - com["E1"]["ci95"][0]), abs(b1[2] - com["E1"]["ci95"][1]),
                                    abs(b2[0] - com["E2"]["delta_FAR"]), abs(b2[1] - com["E2"]["ci95"][0]), abs(b2[2] - com["E2"]["ci95"][1]),
                                    abs(G.mean() - com["evaluability"]["G_bar"])))
    rep["verdict"] = "REPRODUCED_EXACT" if rep["max_abs_diff"] == 0.0 else ("REPRODUCED_WITHIN_1e-12" if rep["max_abs_diff"] <= 1e-12 else "MISMATCH")
    rows = []
    for s, g, v1, v2 in zip(S, G, e1, e2):
        ks1, np1 = counts(s, near); ks2, np2 = counts(s, far1)
        rows.append({"series": s["name"], "background": s["bg"], "seed": int(s["name"].split("_s")[-1]), "G": g, "E1": v1, "E2": v2,
                     "tau_A0_p99": A.tau(s, "A0"), "n_valid_cf": int(s["valid"].sum()), "n_analysable_k": ks1,
                     "median_fg_admissible_near_per_cf": np1, "median_fg_admissible_far_per_cf": np2,
                     "fg_patches_base": int(s["fg"][A.BASEWIN].sum())})
    with open(OUT / "ectx_per_series_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); [w.writerow(r) for r in rows]
    bg = {}
    for b in sorted(set(strata)):
        R = [r for r in rows if r["background"] == b]
        bg[b] = {"n": len(R), "E1_mean": float(np.mean([r["E1"] for r in R])), "E1_min": float(np.min([r["E1"] for r in R])),
                 "E2_mean": float(np.mean([r["E2"] for r in R])), "G_mean": float(np.mean([r["G"] for r in R]))}
    rep["per_background"] = bg
    rep["E1_positive_series"] = int(sum(r["E1"] > 0 for r in rows)); rep["E1_ge_0.10G_series"] = int(sum(r["E1"] >= 0.10 * r["G"] for r in rows))
    # leave-one-background-out sensitivity of the E1 / E2 point estimates (descriptive)
    rep["LOBO"] = {b: {"E1": float(np.mean([r["E1"] for r in rows if r["background"] != b])),
                       "E2": float(np.mean([r["E2"] for r in rows if r["background"] != b]))} for b in bg}
    # POSTHOC / NOT_CONFIRMED: baseline-subtracted fused time-score shift
    ph = {"label": "POSTHOC / NOT_CONFIRMED (does not alter sealed E1/E2)", "row_origin_attribution": "NOT_AVAILABLE_FROM_SAVED (2-D maps not saved; re-encode not authorised)"}
    for ti, typ in enumerate(A.TYPES):
        hit_abs, hit_sub, near_ratio, far_ratio = [], [], [], []
        for s in S:
            base = s["A0_t_mem"][A.BASEWIN]
            for i in np.flatnonzero((s["t"] == ti) & s["valid"]):
                k = s["k"][i]; dt = s["A0_t_cf"][i] - base; colv = dt.reshape(15, 16).mean(1)
                hit_abs.append(int(np.argmax(s["A0_t_cf"][i])) // 16 == k); hit_sub.append(int(np.argmax(dt)) // 16 == k)
                dd = np.abs(np.arange(15) - k)
                if colv[k] > 0:
                    if (dd == 1).any(): near_ratio.append(colv[dd == 1].mean() / colv[k])
                    if (dd >= 4).any(): far_ratio.append(colv[dd >= 4].mean() / colv[k])
        ph[typ] = {"argmax_in_edited_col_absolute": float(np.mean(hit_abs)), "argmax_in_edited_col_baseline_subtracted": float(np.mean(hit_sub)),
                   "median_shift_ratio_d1_over_d0": float(np.median(near_ratio)) if near_ratio else None,
                   "median_shift_ratio_d4plus_over_d0": float(np.median(far_ratio)) if far_ratio else None, "n": len(hit_abs)}
    rep["posthoc_fused"] = ph
    (OUT / "repro_check.json").write_text(json.dumps(rep, indent=1))
    print("REPRO", rep["verdict"], rep["max_abs_diff"]); print("POSTHOC", {t: ph[t] for t in A.TYPES})

if __name__ == "__main__":
    main()
