"""E-ENC metrics + pre-registered verdicts (E_ENC_PROTOCOL.md sections 4-5). CPU only.
P/X (dev, already read): arm AP/VUS-PR computed here; CLIP FIXED/ORIG/PONLY and baseline values re-read from the
committed E-EXPAND outputs (ex_per_series.csv) and PH1 (ph1_per_series.csv).
Z (confirm, first read): everything computed here -- CLIP FIXED/ORIG/PONLY, RVIT/PIX/RAWV, 10 non-visual baselines raw
and S240 (centred rolling mean, width 240).
COMP (chosen on X before Z is evaluated, rule fixed here): the arm in {RVIT, PIX, RAWV} with the highest X macro VUS-PR.
Usage: python ee_metrics.py <RUN> <OUT>
"""
import json, os, pathlib, sys
from multiprocessing import Pool
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score

HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); sys.path.insert(1, str(HERE.parent / "g1"))
import ex_sets, g1_pilot_metrics as gp

RUN = pathlib.Path(sys.argv[1]).resolve(); OUT = pathlib.Path(sys.argv[2]).resolve()
EXP = RUN / "e_expand" / "out"; PH1 = RUN / "e_expand_ph1" / "out"
ARMS = ["RVIT", "PIX", "RAWV"]; VIT = ["ORIG", "FIXED", "PONLY"]
NONVIS = ["DIFF", "ROLLMAD", "STL", "MP", "POLY", "SubPCA", "IForest", "ARIMA", "CHRONOS", "TIMESFM"]
W, S, SEED, NB = 240, 60, 20261029, 2000
# Amendment 1 (owner-approved, before any Z metric): S240 is computed on Z only for the C2 comparator, i.e. the best
# S240 baseline on X (same pre-registered selection rule, now evaluated up front from the committed PH1 outputs).
def _best_s240_from_x():
    ph = pd.read_csv(RUN / "e_expand_ph1" / "out" / "ph1_per_series.csv")
    q = ph[(ph.group == "X") & (ph.label_points > 0)]
    return max(NONVIS, key=lambda b: q[f"VUS|{b}_S240"].mean())
BEST_S240 = _best_s240_from_x()

def stratum(iv):
    L = [b - a + 1 for a, b in iv]
    if not L:
        return "NONE"
    return "POINT" if all(l <= 2 for l in L) else "SHORT" if all(3 <= l <= 32 for l in L) else "LONG" if all(l > 32 for l in L) else "MIXED"

def one(args):
    G, ds, f = args
    from TSB_AD.evaluation.metrics import generate_curve
    from TSB_AD.utils.slidingWindows import find_length_rank
    co = RUN / "VLM4TS"; eu, _, _, _ = gp.setup(co, co); data = ex_sets.data_dir(RUN, G)
    an = pd.read_csv(data / "anomalies.csv"); an = dict(zip(an["signal"], an["events"].apply(json.loads)))
    T, iv, lab = gp.labels(data, f, an)
    row = {"group": G, "dataset": ds, "family": ex_sets.family(ds), "series": f, "T": T, "label_points": int(lab.sum()), "stratum": stratum(iv)}
    if not lab.any():
        return row
    x = pd.read_csv(data / f"{f}.csv")["value"].to_numpy(float); win = int(find_length_rank(x.reshape(-1, 1), rank=1))
    n = int((T - W) / S) + 1; sig = {}
    za = np.load(OUT / "arms" / G / f"{f}.npz")
    for a in ARMS:
        sig[a] = eu.align_anomaly_vector(za[a], T, W, S, n)
    if G == "Z":
        zv = np.load(ex_sets.vit_score_path(RUN, G, f))
        for v in VIT:
            sig[v] = eu.align_anomaly_vector(zv[v], T, W, S, n)
        for d in ("baselines", "baselines_chronos", "baselines_timesfm"):
            zz = np.load(OUT / d / G / f"{f}.npz"); sig.update({k: zz[k] for k in zz.files})
        for b in [BEST_S240]:   # Amendment 1: only the C2 comparator (was: all NONVIS)
            sig[f"{b}_S240"] = pd.Series(sig[b]).rolling(240, center=True, min_periods=1).mean().to_numpy()
    for m, s in sig.items():
        row[f"AP|{m}"] = float(average_precision_score(lab, s))
        row[f"VUS|{m}"] = float(generate_curve(lab.astype(int), np.asarray(s, float), win, "opt", 250)[7])
    return row

def cboot(d, fam, cluster=True):
    d = np.asarray(d, float); fam = np.asarray(fam); ok = ~np.isnan(d); d, fam = d[ok], fam[ok]
    assert len(d) > 0, "cboot: all-NaN input"
    rng = np.random.default_rng(SEED); m = np.empty(NB)
    if cluster:
        U = np.unique(fam); idx = {u: np.where(fam == u)[0] for u in U}
        for b in range(NB):
            m[b] = d[np.concatenate([idx[u] for u in rng.choice(U, size=len(U), replace=True)])].mean()
    else:
        U = np.unique(fam)
        for b in range(NB):
            m[b] = d[rng.integers(0, len(d), len(d))].mean()
    return {"macro": round(float(d.mean()), 4), "ci95": [round(float(np.quantile(m, .025)), 4), round(float(np.quantile(m, .975)), 4)],
            "n": int(len(d)), "families": int(len(np.unique(fam))), "cluster": cluster}

def label(r, pos, neg, mid):
    return pos if r["ci95"][0] > 0 else neg if r["ci95"][1] < 0 else mid

def assemble(R):
    """Amendment 2: dev rows carry ONLY id + arm columns into the merge (attempt 1 merged dev rows that also carried
    the Z-only columns as NaN, which produced _x/_y duplicates and NaN-filled canonical columns)."""
    ids = ["group", "dataset", "family", "series", "T", "label_points", "stratum"]
    armc = [c for c in R.columns if c.startswith(("AP|", "VUS|")) and c.split("|")[1] in ARMS]
    prev = pd.read_csv(EXP / "ex_per_series.csv"); prev = prev[prev.group.isin(["P", "X"])]
    keep = ["series", "group"] + [c for c in prev.columns if c.startswith(("AP|", "VUS|")) and c.split("|")[1] in VIT + NONVIS]
    ph1 = pd.read_csv(PH1 / "ph1_per_series.csv"); ph1 = ph1[["series", "group"] + [c for c in ph1.columns if c.endswith("_S240")]]
    dev = R[R.group != "Z"][ids + armc].merge(prev[keep], on=["series", "group"], how="left").merge(ph1, on=["series", "group"], how="left")
    zc = [c for c in R.columns if not c.endswith(("_x", "_y"))]
    A = pd.concat([dev, R[R.group == "Z"][zc]], ignore_index=True)
    assert not any(c.endswith(("_x", "_y")) for c in A.columns)
    return A

def main():
    if "--from-rows" in sys.argv:   # Amendment 2: re-aggregate the per-series rows already computed by attempt 1
        R = pd.read_csv(OUT / "ee_per_series.attempt1.csv")
    else:
        jobs = [(G, ds, f) for G in ("P", "X", "Z") for ds, f in ex_sets.members(RUN, G)]
        with Pool(18) as p:
            R = pd.DataFrame(p.map(one, sorted(jobs, key=lambda j: -os.path.getsize(ex_sets.data_dir(RUN, j[0]) / f"{j[2]}.csv")), chunksize=1))
    A = assemble(R)
    A.round(5).to_csv(OUT / "ee_per_series.csv", index=False)
    L = A[A.label_points > 0]; S_ = {"mode": "E-ENC (pre-registered; Amendment 1 and 2)"}
    for G in ("P", "X", "Z"):
        q = L[L.group == G]; S_[f"{G}_n"] = int(len(q))
        S_[f"{G}_nan_check"] = {c: int(q[c].isna().sum()) for c in q.columns if c.startswith("VUS|") and q[c].isna().any()}
        S_[f"{G}_macro_VUS"] = {c[4:]: round(float(q[c].mean()), 4) for c in q.columns if c.startswith("VUS|") and q[c].notna().all()}
        S_[f"{G}_macro_AP"] = {c[3:]: round(float(q[c].mean()), 4) for c in q.columns if c.startswith("AP|") and q[c].notna().all()}
        S_[f"{G}_macro_VUS_by_stratum"] = {st: {m: round(float(g[f"VUS|{m}"].mean()), 4) for m in ["FIXED"] + ARMS} for st, g in q.groupby("stratum")}
    X = L[L.group == "X"]; Z = L[L.group == "Z"]
    for need in ["VUS|FIXED"] + [f"VUS|{a}" for a in ARMS]:
        assert X[need].notna().all() and Z[need].notna().all(), need
    comp = max(ARMS, key=lambda a: X[f"VUS|{a}"].mean()); S_["COMP_from_X"] = comp
    S_["X_CLIP_minus_arm"] = {a: cboot(X["VUS|FIXED"] - X[f"VUS|{a}"], X.family) for a in ARMS}
    best_s240 = max(NONVIS, key=lambda b: X[f"VUS|{b}_S240"].mean()); best_raw = max(NONVIS, key=lambda b: X[f"VUS|{b}"].mean())
    assert best_s240 == BEST_S240, (best_s240, BEST_S240)
    S_["best_S240_from_X"] = best_s240; S_["best_raw_from_X"] = best_raw; S_["amendment_1"] = "Z S240 computed for C2 comparator only"
    c1 = cboot(Z["VUS|FIXED"] - Z[f"VUS|{comp}"], Z.family); c1s = cboot(Z["VUS|FIXED"] - Z[f"VUS|{comp}"], Z.family, cluster=False)
    c2 = cboot(Z["VUS|FIXED"] - Z[f"VUS|{best_s240}_S240"], Z.family); c3 = cboot(Z["VUS|FIXED"] - Z[f"VUS|{best_raw}"], Z.family)
    S_["Z_C1"] = {"cluster": c1, "series_level_sensitivity": c1s}; S_["Z_C2"] = c2; S_["Z_C3"] = c3
    S_["Z_CLIP_minus_arm"] = {a: cboot(Z["VUS|FIXED"] - Z[f"VUS|{a}"], Z.family) for a in ARMS}
    S_["verdicts"] = {"C1": label(c1, "CLIP_INCREMENT_CONFIRMED", f"CLIP_WORSE_THAN_{comp}", "CLIP_INCREMENT_INCONCLUSIVE"),
                      "C1_series_level_sensitivity": label(c1s, "POS", "NEG", "INCONCLUSIVE"),
                      "C2": label(c2, "LEAD_OVER_SMOOTHED_BASELINE_CONFIRMED", "BEHIND_SMOOTHED_BASELINE", "LEAD_OVER_SMOOTHED_BASELINE_INCONCLUSIVE"),
                      "C3": label(c3, "LEAD_OVER_RAW_BASELINE_CONFIRMED", "BEHIND_RAW_BASELINE", "LEAD_OVER_RAW_BASELINE_INCONCLUSIVE")}
    (OUT / "ee_summary.json").write_text(json.dumps(S_, indent=1)); print(json.dumps(S_["verdicts"], indent=1)); print("COMP", comp, best_s240, best_raw)

if __name__ == "__main__":
    main()
