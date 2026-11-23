"""E-READ Addendum B statistics (POST-HOC). Usage: python addB_stats.py <addB dir> <dx2 csv> <prereg dir> <out.json>"""
import json, sys, pathlib
import numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent)); import eread_stats as es
D, DX2, PRE, OUT = sys.argv[1:5]; REG = (("TARGET", es.TARGET), ("GUARD", es.GUARD), ("ALL11", es.ALL11)); res = {}
dx = pd.read_csv(DX2); dx = dx[dx.arm == "ZMEAN_T60_PONLY"].set_index(["benchmark", "series"])
for split in ("DEV", "HOLD"):
    L = pd.read_csv(pathlib.Path(D) / f"addB_{split}.csv"); L = L[L.labeled]; R = res[split] = {}
    pre = pd.read_csv(pathlib.Path(PRE) / f"eread_per_series_arm_{split}_DUAL.csv"); pre = pre[pre.labeled & (pre.arm == "DUAL_MEAN")].set_index(["benchmark", "series"])
    m = L[L.arm == "Z2_DENSE_MEAN"].set_index(["benchmark", "series"]); j = m.index.intersection(dx.index)
    m2 = L[L.arm == "Z2_DEPTH_MEAN"].set_index(["benchmark", "series"]); j2 = m2.index.intersection(pre.index)
    R["parity"] = {"Z2_DENSE_MEAN_vs_DX2": {"n": int(len(j)), "dVUS": float((m.loc[j, "VUS"] - dx.loc[j, "VUS"]).abs().max()), "dAP": float((m.loc[j, "AP"] - dx.loc[j, "M1"]).abs().max())},
                   "Z2_DEPTH_MEAN_vs_DUAL_MEAN": {"n": int(len(j2)), "dVUS": float((m2.loc[j2, "VUS"] - pre.loc[j2, "VUS"]).abs().max()), "dAP": float((m2.loc[j2, "AP"] - pre.loc[j2, "AP"]).abs().max())}}
    for met in ("VUS", "AP"):
        piv = L.pivot_table(index=["benchmark", "series"], columns="arm", values=met); M = R[met] = {}
        M["means"] = {a: {reg: es.regime_mean(piv, a, bs) for reg, bs in REG} for a in piv.columns}
        for x, y in (("Z2_DENSE_MEAN", "INC"), ("Z2_DENSE_MAX", "INC"), ("Z2_DEPTH_MEAN", "INC"), ("Z2_DEPTH_MAX", "INC"), ("Z3_MEAN", "INC"), ("Z3_MAX", "INC"),
                     ("Z3_MEAN", "Z2_DENSE_MEAN"), ("Z3_MEAN", "Z2_DEPTH_MEAN"), ("Z3_MAX", "Z2_DENSE_MAX"), ("Z2_DENSE_MEAN", "Z2_DEPTH_MEAN")):
            M[f"{x}-{y}"] = {reg: es.contrast(piv, x, y, bs, x + y + reg) for reg, bs in REG}
json.dump(res, open(OUT, "w"), indent=1); print("ADDB_STATS_DONE")
