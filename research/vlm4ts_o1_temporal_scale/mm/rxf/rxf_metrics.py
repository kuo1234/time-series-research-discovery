"""RX_far metrics + sealed verdicts (rxf_predictions.md). CPU. Labels opened ONLY here, after scores_manifest.json and a passing gate.
Per-series metrics are computed by the sealed MM-D mmd_metrics.one() UNCHANGED (VUS-PR primary, M2, M1, Orion counts).
Metric parity gate: every AP_* / RX_*_d* row must equal MM-D mmd_per_series_arm.csv (|d| <= 1e-9 on VUS/M2/M1; counts exact).
RX/RXF: metric per draw, then per-series mean over the 5 draws. Statistic for every contrast = mean of per-series SIGNED
differences (fixes the MM-D D3-D5 ambiguity). Bootstrap: series-level, 2000 draws, seed 20261031.
Usage: python rxf_metrics.py <RUN> <OUT> <MMD_OUT>"""
import json, pathlib, sys
from multiprocessing import Pool
import numpy as np, pandas as pd
RUN, OUT, MMD = (pathlib.Path(a).resolve() for a in sys.argv[1:4])
sys.argv = [sys.argv[0], str(RUN), str(OUT)]; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import mmd_metrics as mm
from scipy.stats import spearmanr
ND = 5; TOL = 1e-9
def dil(n):
    i = np.arange(n); e = np.minimum(i, 3) + np.minimum(n - 1 - i, 3); return float((e / (n - 1)).mean())
def main():
    assert (OUT / "scores_manifest.json").exists() and json.loads((OUT / "gate.json").read_text())["pass"]
    sc = json.loads((MMD / "scope.json").read_text()); jobs = [(s["group"], s["series"]) for s in sc["series"]]
    nw = {s["series"]: s["windows"] for s in sc["series"]}
    with Pool(16) as p: res = p.map(mm.one, jobs, chunksize=1)
    P = pd.DataFrame([r for rs in res for r in rs]); P = P[P.arm.str.startswith(("AP_", "RX_", "RXF_"))]
    P.to_csv(OUT / "rxf_per_series_arm.csv", index=False)
    # metric parity vs MM-D
    old = pd.read_csv(MMD / "mmd_per_series_arm.csv"); key = ["group", "series", "arm"]
    j = P[~P.arm.str.startswith("RXF_")].merge(old, on=key, suffixes=("", "_mmd")); par = {"rows": int(len(j))}
    for m in ("VUS", "M2", "M1"): par[m] = float(np.nanmax(np.abs(j[m] - j[f"{m}_mmd"])))
    for c in [c for c in P.columns if c.startswith(("tp_", "fp_", "fn_"))]: par[c] = float(np.max(np.abs(j[c] - j[f"{c}_mmd"])))
    par["pass"] = bool(par["rows"] == 145 * 21 and all(par[m] <= TOL for m in ("VUS", "M2", "M1")) and
                       all(v == 0 for k, v in par.items() if k.startswith(("tp_", "fp_", "fn_"))))
    (OUT / "metric_parity.json").write_text(json.dumps(par, indent=1))
    if not par["pass"]: print("RXF_METRIC_PARITY_STOP", par); sys.exit(9)
    L = P[P.labeled]; rows = []
    for fam in ("RX", "RXF"):
        for q in ("k1", "k3", "med"):
            agg = L[L.arm.str.startswith(f"{fam}_{q}_d")].groupby(["group", "series"])[["VUS", "M2", "M1"]].mean().reset_index()
            agg["arm"] = f"{fam}_{q}"; rows.append(agg)
    A = pd.concat([L[L.arm.str.startswith("AP_")][["group", "series", "arm", "VUS", "M2", "M1"]]] + rows)
    A.to_csv(OUT / "rxf_per_series_main.csv", index=False)
    C = {"A3": ["A3"], "NABDEV": ["NABDEV"], "NABU": ["NABU"], "NAB": ["NABDEV", "NABU"]}
    contr = [("AP_k3_ovl", "RXF_k3"), ("AP_k1_ovl", "RXF_k1"), ("AP_med_ovl", "RXF_med"),
             ("RXF_k3", "AP_k3_self"), ("RXF_k1", "AP_k1_self"), ("RXF_med", "AP_med_self"),
             ("RX_k3", "RXF_k3"), ("RX_k1", "RXF_k1"), ("RX_med", "RXF_med"),
             ("AP_k3_ovl", "RX_k3"), ("AP_k3_ovl", "AP_k3_self"), ("AP_k1_ovl", "AP_k1_self")]
    S = {"scope": {"n_series": sc["n_series"], "encodes": 0}, "metric_parity": par, "contrasts": {}, "macro": {}, "draw": {}}
    for cn, gs in C.items():
        q = A[A.group.isin(gs)]; S["macro"][cn] = {m: q.groupby("arm")[m].mean().round(4).to_dict() for m in ("VUS", "M2", "M1")}
        S["contrasts"][cn] = {}
        for m in ("VUS", "M2", "M1"):
            pv = q.pivot_table(index=["group", "series"], columns="arm", values=m)
            S["contrasts"][cn][m] = {f"{a} - {b}": mm.boot(pv[a] - pv[b]) for a, b in contr}
        for qq in ("k1", "k3", "med"):
            dm = L[L.group.isin(gs) & L.arm.str.startswith(f"RXF_{qq}_d")].groupby("arm").VUS.mean()
            S["draw"].setdefault(cn, {})[qq] = {"draw_means": dm.round(4).to_dict(), "sd": round(float(dm.std()), 4)}
    # predeclared descriptive: dilution share vs RX - RXF (NAB, k3 and k1)
    pv = A[A.group != "A3"].pivot_table(index=["group", "series"], columns="arm", values="VUS").reset_index()
    pv["dil"] = pv.series.map(lambda s: dil(nw[s])); S["dilution_spearman_NAB"] = {}
    for qq in ("k3", "k1"):
        r = spearmanr(pv.dil, pv[f"RX_{qq}"] - pv[f"RXF_{qq}"]); S["dilution_spearman_NAB"][qq] = {"rho": round(float(r.statistic), 3), "p": round(float(r.pvalue), 5), "n": int(len(pv))}
    # decomposition identity (per-series means): ovl - self == (ovl - RXF) + (RXF - self)
    S["decomposition_NAB_VUS"] = {"ovl-self": S["contrasts"]["NAB"]["VUS"]["AP_k3_ovl - AP_k3_self"]["mean"],
                                  "ovl-RXF": S["contrasts"]["NAB"]["VUS"]["AP_k3_ovl - RXF_k3"]["mean"],
                                  "RXF-self": S["contrasts"]["NAB"]["VUS"]["RXF_k3 - AP_k3_self"]["mean"]}
    P["base_arm"] = [a.rsplit("_d", 1)[0] if a.startswith(("RX_", "RXF_")) else a for a in P.arm]; fa = {}
    for cn, gs in C.items():
        g = P[P.group.isin(gs)].groupby("base_arm")[["tp_0.01", "fp_0.01", "fn_0.01"]].sum().astype(float)
        ri = [i for i in g.index if i.startswith(("RX_", "RXF_"))]; g.loc[ri] = g.loc[ri] / ND
        g["F1"] = 2 * g["tp_0.01"] / (2 * g["tp_0.01"] + g["fp_0.01"] + g["fn_0.01"]); fa[cn] = g.round(3).to_dict(orient="index")
    S["fixed_alpha_0.01"] = fa; S["verdicts"] = verdicts(S)
    (OUT / "rxf_summary.json").write_text(json.dumps(S, indent=1)); print(json.dumps(S["verdicts"], indent=1))
def verdicts(S):
    c = S["contrasts"]; V = {}
    f1 = c["NAB"]["VUS"]["AP_k3_ovl - RXF_k3"]; lo, hi = f1["ci95"]
    V["F1_primary"] = "TEMPORAL_EXCLUSION_CLEAN_SUPPORTED" if lo > 0 else ("FAR_RANDOM_EXCLUSION_BETTER" if hi < 0 else "NOT_DISTINGUISHABLE_FROM_FAR_RANDOM")
    f2 = c["NAB"]["VUS"]["RXF_k3 - AP_k3_self"]; lo, hi = f2["ci95"]
    V["F2_cardinality"] = ("CARDINALITY_EFFECT_PERSISTS" if lo > 0 else "CARDINALITY_REDUCTION_HURTS" if hi < 0
                           else "CARDINALITY_NULL_CLEAN" if abs(f2["mean"]) < 0.005 else "CARDINALITY_INCONCLUSIVE")
    f3 = c["NAB"]["VUS"]["RX_k3 - RXF_k3"]; lo, hi = f3["ci95"]
    V["F3_rx_contamination"] = "RX_CONTAMINATION_SUPPORTED" if lo > 0 else ("RX_CONTAMINATION_CONTRADICTED" if hi < 0 else "NOT_DISTINGUISHABLE")
    f4 = c["NAB"]["VUS"]["RXF_k1 - AP_k1_self"]; V["F4_k1_cardinality_null"] = bool(abs(f4["mean"]) < 0.005)
    V["detail"] = {"F1": {g: c[g]["VUS"]["AP_k3_ovl - RXF_k3"] for g in c}, "F2": {g: c[g]["VUS"]["RXF_k3 - AP_k3_self"] for g in c},
                   "F3": {g: c[g]["VUS"]["RX_k3 - RXF_k3"] for g in c}, "F4": f4}
    return V
if __name__ == "__main__":
    main()
