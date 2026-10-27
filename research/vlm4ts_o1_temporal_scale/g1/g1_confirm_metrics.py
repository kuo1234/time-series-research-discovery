"""G1 CONFIRM metrics + gate (sealed with G1_CONFIRM_PROTOCOL.md; #20 Reviewer 6384470478).

Reuses the sealed pilot helpers (g1_pilot_metrics.py, same directory) for alignment, upstream counts and labels.
Confirm set = A3Benchmark-TS1..100 minus the 20 pilot series (validated: exactly 80, unique, disjoint, union = 100).
modes:
  det   <phase_r_co> <adet_co> <out>               A determinism on TS1, TS3 (first two confirm series):
                                                    max|dscore| <= 1e-4 and identical TP/FP/FN at all alphas; exit 0/5.
  final <a_co> <b_co> <phase_r_co> <out> <a_src>   metrics, bootstrap, gate.
PRIMARY GATE (full-length M1 = point-level raw AUPRC, macro over the 80 confirm series; pilot series never enter):
  dM1_i = M1_B,i - M1_A,i; macro dM1 = mean_i dM1_i; 95% CI = percentile 2.5/97.5 of 2,000 series-level bootstrap
  resamples of the macro dM1 (numpy default_rng(20261024), resample series indices with replacement).
  G1_CONFIRM_PASS          : macro dM1 >= 0.05 AND CI lower > 0   (w28 overall configuration ranks better; no causal claim)
  G1_RANKING_INCONCLUSIVE  : not PASS, CI includes 0, and pooled repo F1-max B > A
  G1_NO_SIGNAL             : otherwise (includes CI lower > 0 with macro dM1 < 0.05)
  G1_TECH_FAIL             : missing score, B upstream-vs-recomputed count mismatch, or an input/config check failed
Reported alongside (never change the gate): M1mask, M2, M2mask (each with the same bootstrap), per-series AUPRC,
per-alpha pooled TP/FP/FN/precision/recall/F1 (repo + Orion unweighted), windows and image encodes per arm.
"""
import json, pathlib, sys
import numpy as np
import pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import g1_pilot_metrics as gp
from sklearn.metrics import average_precision_score

PILOT = [2, 4, 5, 13, 23, 29, 31, 39, 42, 47, 50, 53, 59, 61, 63, 66, 71, 73, 88, 89]
CONFIRM_IDX = [k for k in range(1, 101) if k not in PILOT]
assert len(CONFIRM_IDX) == 80 and len(set(CONFIRM_IDX)) == 80 and not set(CONFIRM_IDX) & set(PILOT) \
    and sorted(CONFIRM_IDX + PILOT) == list(range(1, 101))
CONFIRM = [f"A3Benchmark-TS{k}" for k in CONFIRM_IDX]
DET = ["A3Benchmark-TS1", "A3Benchmark-TS3"]
SEED, NB = 20261024, 2000

def boot(d):
    rng = np.random.default_rng(SEED); n = len(d)
    m = np.array([d[rng.integers(0, n, n)].mean() for _ in range(NB)])
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))

def det_mode(pr, ad, out):
    gp.DET = DET; gp.det_mode(pr, ad, out)

def final_mode(a_co, b_co, pr_co, out, a_src):
    eu, oc, data, an = gp.setup(b_co, pr_co)
    rows, missing = [], []
    pooled = {arm: {a: dict(TP=0, FP=0, FN=0, otp=0, ofp=0, ofn=0) for a in gp.ALPHAS} for arm in gp.ARMS}
    win = {arm: 0 for arm in gp.ARMS}
    for f in CONFIRM:
        T, iv, lab = gp.labels(data, f, an)
        covA = 240 + ((T - 240) // 60) * 60; covB = 28 + ((T - 28) // 7) * 7
        keep = np.arange(T) < min(covA - 2, covB)
        r = {"series": f, "T": T, "label_points": int(lab.sum()), "events": len(iv), "mask_kept": int(keep.sum())}
        for arm, co in (("A", a_co), ("B", b_co)):
            w, s = gp.ARMS[arm]; al, n = gp.aligned(eu, co, f, T, w, s)
            if al is None:
                missing.append(f"{arm}/{f}"); continue
            c = gp.counts(eu, oc, iv, al, T); ew = c[gp.ALPHAS[0]]["ewma"]; win[arm] += n
            r.update({f"M1_{arm}": average_precision_score(lab, al), f"M2_{arm}": average_precision_score(lab, ew),
                      f"M1mask_{arm}": average_precision_score(lab[keep], al[keep]),
                      f"M2mask_{arm}": average_precision_score(lab[keep], ew[keep]), f"windows_{arm}": n})
            for a in gp.ALPHAS:
                for k in ("TP", "FP", "FN", "otp", "ofp", "ofn"):
                    pooled[arm][a][k] += c[a][k]
        rows.append(r)
    P = pd.DataFrame(rows)
    mism = []
    g = b_co / "results" / gp.D / "vision_gpt_global_metrics_window.json"
    if g.exists():
        G = json.loads(g.read_text())
        mism = [a for a in gp.ALPHAS if G.get(str(a)) is None or any(int(G[str(a)][k]) != pooled["B"][a][k] for k in ("TP", "FP", "FN"))]
    else:
        mism = ["B global json missing"]
    pa = []
    for arm in gp.ARMS:
        for a in gp.ALPHAS:
            q = pooled[arm][a]; tp, fp, fn = q["TP"], q["FP"], q["FN"]
            pa.append({"arm": arm, "alpha": a, "TP": tp, "FP": fp, "FN": fn,
                       "precision": round(tp / (tp + fp), 4) if tp + fp else 0.0, "recall": round(tp / (tp + fn), 4) if tp + fn else 0.0,
                       "F1_repo": round(gp.f1(tp, fp, fn), 4), "orion_tp": q["otp"], "orion_fp": q["ofp"], "orion_fn": q["ofn"],
                       "F1_orion_unweighted": round(gp.f1(q["otp"], q["ofp"], q["ofn"]), 4)})
    PA = pd.DataFrame(pa)
    S = {"a_source": a_src, "n_confirm": len(CONFIRM), "missing": missing, "b_count_mismatch": mism,
         "windows": win, "image_encodes_new": {"B": 2 * win["B"]}, "encode_ratio_B_over_A": round(win["B"] / win["A"], 3) if win["A"] else None}
    if not missing:
        for m in ("M1", "M2", "M1mask", "M2mask"):
            d = (P[f"{m}_B"] - P[f"{m}_A"]).to_numpy(); P[f"d{m}"] = d; lo, hi = boot(d)
            S[m] = {"macro_A": round(float(P[f"{m}_A"].mean()), 4), "macro_B": round(float(P[f"{m}_B"].mean()), 4),
                    "macro_d": round(float(d.mean()), 4), "ci95": [round(lo, 4), round(hi, 4)], "series_positive": int((d > 0).sum())}
        S["F1max_repo"] = {arm: float(PA[PA.arm == arm].F1_repo.max()) for arm in gp.ARMS}
    if missing or mism:
        S["verdict"] = "G1_TECH_FAIL"
    else:
        dm, lo = S["M1"]["macro_d"], S["M1"]["ci95"][0]
        if dm >= 0.05 and lo > 0:
            S["verdict"] = "G1_CONFIRM_PASS"
        elif lo <= 0 <= S["M1"]["ci95"][1] and S["F1max_repo"]["B"] > S["F1max_repo"]["A"]:
            S["verdict"] = "G1_RANKING_INCONCLUSIVE"
        else:
            S["verdict"] = "G1_NO_SIGNAL"
    S["scope"] = "A3 confirm set only; w28 overall configuration vs w240 (window length, stretch, patch statistics, memory reference and window count co-vary); quality only, no efficiency claim (B ~9.5x encodes)"
    P.round(5).to_csv(out / "g1_confirm_per_series.csv", index=False); PA.to_csv(out / "g1_confirm_per_alpha.csv", index=False)
    (out / "g1_confirm_verdict.json").write_text(json.dumps(S, indent=2)); print(json.dumps(S, indent=1))

if __name__ == "__main__":
    mode = sys.argv[1]; p = [pathlib.Path(x).resolve() for x in sys.argv[2:5]]
    if mode == "det":
        p[2].mkdir(parents=True, exist_ok=True); det_mode(*p)
    elif mode == "list":
        print(" ".join(CONFIRM))
    else:
        out = pathlib.Path(sys.argv[5]).resolve(); out.mkdir(parents=True, exist_ok=True)
        final_mode(p[0], p[1], p[2], out, sys.argv[6])
