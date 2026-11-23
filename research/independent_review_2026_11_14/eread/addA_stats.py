"""E-READ Addendum A statistics (POST-HOC, descriptive). Reuses eread_stats.contrast / regime definitions.
A1: DUAL arms with DIFF / CHRONOS as the second view (addA_<SPLIT>_<LOC>.csv). A2: DX-2 dual-density arms from the committed
dx2_per_series_arm.csv restricted to the E-READ split. Usage: python addA_stats.py <dir with addA csvs> <dx2_per_series_arm.csv> <eread_split.csv> <prereg DUAL csv dir> <out.json>"""
import json, sys, pathlib
import numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent)); import eread_stats as es
D, DX2, SPL, PRE, OUT = sys.argv[1:6]; D = pathlib.Path(D); PRE = pathlib.Path(PRE)
sp = pd.read_csv(SPL).set_index(["benchmark", "series"])["split"]; REG = (("TARGET", es.TARGET), ("GUARD", es.GUARD), ("ALL11", es.ALL11)); res = {}
def block(piv, arms, inc, tag):
    return {a: {reg: es.contrast(piv, a, inc, bs, tag + a + reg) for reg, bs in REG} | {"means": {reg: es.regime_mean(piv, a, bs) for reg, bs in REG}} for a in arms}
for split in ("DEV", "HOLD"):
    R = res[split] = {}
    for met in ("VUS", "AP"):
        M = R[met] = {}
        L = pd.read_csv(PRE / f"eread_per_series_arm_{split}_DUAL.csv"); L = L[L.labeled]; piv = L.pivot_table(index=["benchmark", "series"], columns="arm", values=met)
        M["prereg_B6P"] = block(piv, ["DUAL_MAX", "DUAL_MEAN", "B6|OEWK|P|TOP25|MEAN"], es.INC, "p"); M["incumbent_means"] = {reg: es.regime_mean(piv, es.INC, bs) for reg, bs in REG}
        for loc in ("DIFF", "CHRONOS"):
            L = pd.read_csv(D / f"addA_{split}_{loc}.csv"); L = L[L.labeled]; piv = L.pivot_table(index=["benchmark", "series"], columns="arm", values=met)
            M[f"A1_{loc}"] = block(piv, ["DUAL_MAX", "DUAL_MEAN", loc], es.INC, loc)
        X = pd.read_csv(DX2); X = X[X.labeled] if "labeled" in X.columns else X; X = X[[sp.get((b, s)) == split for b, s in zip(X.benchmark, X.series)]]
        piv = X.pivot_table(index=["benchmark", "series"], columns="arm", values=("VUS" if met == "VUS" else "M1"))
        arms = [a for a in ("ZMAX_T60_FULL", "ZMEAN_T60_FULL", "ZMAX_T60_PONLY", "ZMEAN_T60_PONLY") if a in piv.columns]
        M["A2_DX2"] = block(piv, arms, "OEWK_FULL", "dx"); M["A2_n"] = int(piv["OEWK_FULL"].notna().sum()); M["A2_OEWK_FULL_means"] = {reg: es.regime_mean(piv, "OEWK_FULL", bs) for reg, bs in REG}
json.dump(res, open(OUT, "w"), indent=1); print("ADDA_DONE")
