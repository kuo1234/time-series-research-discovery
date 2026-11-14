"""E-FRAME statistics (EFRAME_PROTOCOL.md). CPU, no labels. Paired contrasts between the SAME pipeline arm under a re-rendered
variant and under the production render, reusing eread_stats.contrast (stratified series bootstrap, 10,000, seed 20261114).
Usage: python efr_stats.py <prod_per_series.csv> <prod_DUAL.csv> <out.json> <VAR>=<per_series.csv>[,<DUAL.csv>] ... [--variant V]"""
import json, sys, pathlib
import numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent)); import eread_stats as es
args = sys.argv[1:]; forced = None
if "--variant" in args: i = args.index("--variant"); forced = args[i + 1]; del args[i:i + 2]
PROD, PRODD, OUT = args[:3]; VARS = dict(a.split("=", 1) for a in args[3:])
INC, FIX, LOC = es.INC, es.FIX, "B6|OEWK|P|TOP25|MEAN"; REG = (("TARGET", es.TARGET), ("GUARD", es.GUARD), ("ALL11", es.ALL11))
def load(p):
    L = pd.read_csv(p); return L[L.labeled]
P = load(PROD); PD_ = load(PRODD); res = {"variants": {}}
for met in ("VUS", "AP"):
    base = P.pivot_table(index=["benchmark", "series"], columns="arm", values=met); based = PD_.pivot_table(index=["benchmark", "series"], columns="arm", values=met)
    for var, paths in VARS.items():
        ps = paths.split(","); V = load(ps[0]).pivot_table(index=["benchmark", "series"], columns="arm", values=met)
        R = res["variants"].setdefault(var, {}).setdefault(met, {})
        for name, arm in (("INCUMBENT_OEWK", INC), ("FIXED", FIX), ("ORIG", "ORIG"), ("LOCAL_B6P", LOC), ("FINAL_P", "FINAL|OEWK|P|TOP25|MEAN")):
            piv = pd.concat([V[arm].rename("x"), base[arm].rename("y")], axis=1).dropna()
            R[name] = {reg: es.contrast(piv, "x", "y", bs, var + name + reg) for reg, bs in REG}
            R[name]["means"] = {"variant": {reg: es.regime_mean(piv, "x", bs) for reg, bs in REG}, "production": {reg: es.regime_mean(piv, "y", bs) for reg, bs in REG}}
        if len(ps) > 1:
            VD = load(ps[1]).pivot_table(index=["benchmark", "series"], columns="arm", values=met)
            for arm in ("DUAL_MAX", "DUAL_MEAN"):
                piv = pd.concat([VD[arm].rename("x"), based[arm].rename("y"), base[INC].rename("inc")], axis=1).dropna()
                R[f"{arm}_vs_production_{arm}"] = {reg: es.contrast(piv, "x", "y", bs, var + arm + reg) for reg, bs in REG}
                R[f"{arm}_vs_production_INCUMBENT"] = {reg: es.contrast(piv, "x", "inc", bs, var + arm + "i" + reg) for reg, bs in REG}
sel = forced or max(VARS, key=lambda v: res["variants"][v]["VUS"]["INCUMBENT_OEWK"]["means"]["variant"]["ALL11"])
res["selected_variant"] = sel; res["selection"] = "given (frozen from DEV)" if forced else "argmax ALL11 VUS-PR of the incumbent pipeline on this CSV"
d = res["variants"][sel]["VUS"]["INCUMBENT_OEWK"]; res["gate_inputs"] = {reg: {"mean": d[reg]["mean"], "ci95": d[reg]["ci95"]} for reg, _ in REG}
json.dump(res, open(OUT, "w"), indent=1); print("EFR_STATS", sel, json.dumps(res["gate_inputs"]))
