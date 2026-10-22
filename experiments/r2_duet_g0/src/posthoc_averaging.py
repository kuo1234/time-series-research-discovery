"""POST-HOC exploratory diagnostic (not pre-registered, NOT used for the G0 decision).
Question: is the poor per-window MSC ranking an estimation-noise problem at L=96?
For k in {1,2,4,...,64}, average the per-window score matrices of k consecutive
non-overlapping L=96 windows (disjoint groups) and compute the AUROC of each group.
Averaging k windows is NOT the DUET setting (DUET builds one mask per input window).
Output: results/posthoc_averaging.csv
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import g0_measures as gm  # noqa: E402
from run_g0 import labels_and_hops, window_scores, ROOT, RES, CFG, L, SEED  # noqa: E402

G = pickle.load(open(ROOT / "data/rivers_bavaria.p", "rb"))
rows = []
for name, spec in CFG["datasets"].items():
    df = pd.read_csv(ROOT / spec["file"], parse_dates=["date"])
    cols = [c for c in df.columns if c != "date"]; ids = [int(c) for c in cols]
    raw = df[cols].to_numpy(float); N = len(raw); ntr = int(0.7 * N)
    Z = (raw - raw[:ntr].mean(0)) / raw[:ntr].std(0)
    Y, _ = labels_and_hops(G, ids); iu = np.triu_indices(len(ids), 1); y = Y[iu]
    rng = np.random.default_rng(SEED)
    vecs = {m: [] for m in ["M0", "M1", "M2", "M3"]}
    for w in range(N // L):
        out, common, _ = window_scores(Z[w * L:(w + 1) * L].T, raw[w * L:(w + 1) * L].T, rng)
        for m in vecs:
            vecs[m].append(np.where(common[iu], out[m][0][iu], np.nan))
    for m, V in vecs.items():
        V = np.vstack(V)
        for k in [1, 2, 4, 8, 16, 32, 64]:
            aucs = []
            for g in range(V.shape[0] // k):
                P = np.nanmean(V[g * k:(g + 1) * k], 0); ok = np.isfinite(P)
                aucs.append(gm.auroc(y[ok], P[ok]))
            aucs = np.array(aucs)
            rows.append({"dataset": name, "method": m, "k_windows": k, "hours_of_data": k * L / 4,
                         "n_groups": len(aucs), "median_auroc": float(np.nanmedian(aucs)),
                         "q25": float(np.nanquantile(aucs, .25)), "q75": float(np.nanquantile(aucs, .75))})
pd.DataFrame(rows).to_csv(RES / "posthoc_averaging.csv", index=False)
print(pd.DataFrame(rows).pivot_table(index=["dataset", "k_windows"], columns="method", values="median_auroc").round(3))
