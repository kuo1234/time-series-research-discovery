"""E-EXPAND post-hoc PH1 (EXPLORATORY; declared after the pre-registered results ec4b483 and committed before running).
Question: is ViT4TS FIXED's large macro VUS-PR lead on X explained by its 240-point receptive field (smooth scores
favoured by VUS-PR on long events) rather than by visual features?
Single pre-specified variant S240: every non-visual baseline score s is replaced by its centred rolling mean of width
240 (min_periods=1) -- the same temporal support as one ViT4TS window. No other variant is run.
Reports AP / VUS-PR for the S240 baselines and repeats the Q1-style comparison (FIXED raw vs each S240 baseline, family
cluster bootstrap, Holm over all stratum x baseline tests) -- descriptive only, never a confirmatory verdict.
Pre-stated reading: if FIXED minus the best S240 baseline (macro VUS-PR, X ALL) is <= 0, the X lead is attributed to
temporal support/smoothing, not to visual features; if > 0 with CI lower > 0, a lead survives this control.
Usage: python ex_posthoc_s240.py <RUN> <OUT>
"""
import json, os, pathlib, sys
from multiprocessing import Pool
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(1, str(HERE.parent / "g1"))
import ex_sets, g1_pilot_metrics as gp
import ex_metrics as em   # cboot / holm / stratum (same definitions as the pre-registered metrics)

RUN = pathlib.Path(sys.argv[1]).resolve(); OUT = pathlib.Path(sys.argv[2]).resolve()
SRC = RUN / "e_expand" / "out"
NONVIS = em.NONVIS

def one(args):
    G, ds, f = args
    from TSB_AD.evaluation.metrics import generate_curve
    from TSB_AD.utils.slidingWindows import find_length_rank
    data = ex_sets.data_dir(RUN, G)
    an = pd.read_csv(data / "anomalies.csv"); an = dict(zip(an["signal"], an["events"].apply(json.loads)))
    T, iv, lab = gp.labels(data, f, an)
    row = {"group": G, "dataset": ds, "family": ex_sets.family(ds), "series": f, "stratum": em.stratum(iv), "label_points": int(lab.sum())}
    if not lab.any():
        return row
    x = pd.read_csv(data / f"{f}.csv")["value"].to_numpy(float); win = int(find_length_rank(x.reshape(-1, 1), rank=1))
    sig = {}
    for d in ("baselines", "baselines_chronos", "baselines_timesfm"):
        zz = np.load(SRC / d / G / f"{f}.npz"); sig.update({k: zz[k] for k in zz.files})
    for m in NONVIS:
        s = pd.Series(sig[m]).rolling(240, center=True, min_periods=1).mean().to_numpy()
        row[f"AP|{m}_S240"] = float(average_precision_score(lab, s))
        row[f"VUS|{m}_S240"] = float(generate_curve(lab.astype(int), s, win, "opt", 250)[7])
    return row

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(G, ds, f) for G in ("P", "X") for ds, f in ex_sets.members(RUN, G)]
    with Pool(18) as p:
        rows = p.map(one, sorted(jobs, key=lambda j: -os.path.getsize(ex_sets.data_dir(RUN, j[0]) / f"{j[2]}.csv")), chunksize=1)
    R = pd.DataFrame(rows); R.round(5).to_csv(OUT / "ph1_per_series.csv", index=False)
    base = pd.read_csv(SRC / "ex_per_series.csv")[["series", "group", "VUS|FIXED", "AP|FIXED"]]
    M = R.merge(base, on=["series", "group"]); M = M[M.label_points > 0]
    S = {"mode": "POST_HOC_EXPLORATORY PH1 (S240 smoothing-matched baselines)"}
    for G in ("P", "X"):
        q = M[M.group == G]
        S[f"{G}_macro_VUS"] = {c: round(float(q[c].mean()), 4) for c in q.columns if c.startswith("VUS|")}
        S[f"{G}_macro_AP"] = {c: round(float(q[c].mean()), 4) for c in q.columns if c.startswith("AP|")}
    X = M[M.group == "X"]; strata = ["ALL"] + [s for s in ("POINT", "SHORT", "LONG", "MIXED") if (X.stratum == s).sum() >= 10 and X[X.stratum == s].family.nunique() >= 2]
    tests = []
    for st in strata:
        q = X if st == "ALL" else X[X.stratum == st]
        for b in NONVIS:
            tests.append({"stratum": st, "baseline": f"{b}_S240", **em.cboot(q["VUS|FIXED"] - q[f"VUS|{b}_S240"], q.family.to_numpy())})
    rej = em.holm(np.array([t["p_one_sided"] for t in tests]))
    for t, r in zip(tests, rej):
        t["holm_reject"] = bool(r)
    S["X_tests"] = tests
    best = max(NONVIS, key=lambda b: X[f"VUS|{b}_S240"].mean())
    S["X_best_S240_baseline"] = best
    S["X_FIXED_minus_best_S240"] = em.cboot(X["VUS|FIXED"] - X[f"VUS|{best}_S240"], X.family.to_numpy())
    passed = [st for st in strata if all(t["holm_reject"] and t["macro"] > 0 for t in tests if t["stratum"] == st)]
    S["X_Q1_style_descriptive"] = ("FIXED_BEATS_ALL_S240_IN: " + ",".join(passed)) if passed else "NONE"
    (OUT / "ph1_summary.json").write_text(json.dumps(S, indent=1))
    print(json.dumps({k: S[k] for k in ("X_best_S240_baseline", "X_FIXED_minus_best_S240", "X_Q1_style_descriptive")}, indent=1))

if __name__ == "__main__":
    main()
