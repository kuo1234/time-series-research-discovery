"""MM-D post-hoc (NOT pre-registered): how much of the overlap set does RX remove by chance?
Reads only committed MM-D outputs (out/mmd_per_series_arm.csv, out/info.json); no labels beyond
the already-computed per-series VUS; no encode, no GPU.
For query i in a series with n windows, e_i = #{j != i : |i-j| <= 3}; RX drops e_i of the n-1 others
uniformly, so the expected share of the overlap set that RX also drops is e_i/(n-1) (hypergeometric mean).
dil = mean_i e_i/(n-1).  Usage: python mmd_posthoc_dilution.py <out_dir> <dest_dir>"""
import sys, json, numpy as np, pandas as pd
from scipy.stats import spearmanr
out, dst = sys.argv[1], sys.argv[2]
info = json.load(open(f"{out}/info.json"))
a = pd.read_csv(f"{out}/mmd_per_series_arm.csv"); a = a[a.labeled]
a["base"] = a.arm.str.replace(r"_d\d$", "", regex=True)
v = a.groupby(["group", "series", "base"]).VUS.mean().unstack().reset_index()
def dil(n):
    i = np.arange(n); e = np.minimum(i, 3) + np.minimum(n - 1 - i, 3); return float((e / (n - 1)).mean())
v["n_windows"] = [info[f"{g}/{s}"]["windows"] for g, s in zip(v.group, v.series)]
v["dil"] = v.n_windows.map(dil)
C = {"RX_k3-AP_k3_self": ("RX_k3", "AP_k3_self"), "AP_k3_ovl-RX_k3": ("AP_k3_ovl", "RX_k3"),
     "RX_k1-AP_k1_self": ("RX_k1", "AP_k1_self"), "AP_k1_ovl-RX_k1": ("AP_k1_ovl", "RX_k1")}
for k, (x, y) in C.items(): v[k] = v[x] - v[y]
def boot(d, B=2000, seed=20261031):
    r = np.random.default_rng(seed); d = np.asarray(d)
    m = np.array([d[r.integers(0, len(d), len(d))].mean() for _ in range(B)])
    return [round(float(np.quantile(m, .025)), 4), round(float(np.quantile(m, .975)), 4)]
res = {}
for g, s in [("A3", v[v.group == "A3"]), ("NAB", v[v.group != "A3"])]:
    med = float(s.dil.median()); hi = s.dil > med
    res[g] = {"n": len(s), "dil_median": round(med, 4), "dil_range": [round(s.dil.min(), 4), round(s.dil.max(), 4)],
              "n_high": int(hi.sum()), "n_low": int((~hi).sum())}
    for k in C:
        d = s[k]
        rho = spearmanr(s.dil, d) if s.dil.nunique() > 1 else None
        res[g][k] = {"spearman_rho_vs_dil": None if rho is None else round(float(rho.statistic), 3),
                     "p": None if rho is None else round(float(rho.pvalue), 5),
                     "mean_all": round(float(d.mean()), 4),
                     "mean_high_dil": round(float(d[hi].mean()), 4) if hi.any() else None,
                     "ci_high_dil": boot(d[hi]) if hi.sum() > 1 else None,
                     "mean_low_dil": round(float(d[~hi].mean()), 4), "ci_low_dil": boot(d[~hi])}
v.to_csv(f"{dst}/mmd_posthoc_dilution_per_series.csv", index=False)
json.dump(res, open(f"{dst}/mmd_posthoc_dilution.json", "w"), indent=1)
print(json.dumps(res, indent=1))
print(v[v.group != "A3"].groupby(v.dil > res["NAB"]["dil_median"]).apply(lambda s: s.group.value_counts().to_dict() | {"n_windows": sorted(set(s.n_windows))}).to_string())
