"""EA-1 analysis (CPU, read-only). Regenerates results/ea1_table.csv from committed derived files only:
results/ea1_features.csv, ../e_enc/results/ee_per_series.csv, ../e_enc/results/data_manifest.json.
Implements EA1_DECLARATION.md; implementation details not spelled out there are listed in EA1_RESULT.md erratum E1."""
import json, pathlib, sys, numpy as np, pandas as pd
from scipy.stats import spearmanr, rankdata
H = pathlib.Path(__file__).resolve().parent; EE = H.parent / "e_enc" / "results"
SEED, NB = 20261029, 2000
F = pd.read_csv(H / "results" / "ea1_features.csv")
A = pd.read_csv(EE / "ee_per_series.csv")
man = json.load(open(EE / "data_manifest.json"))["inputs"]
sha = {"Z_" + k.split("/")[-1][:-4]: v for k, v in man.items() if k.endswith(".csv") and "Eva" not in k}
fc = [c for c in F.columns if c not in ("group", "dataset", "family", "file")]
J = A.merge(F[["group", "file"] + fc].rename(columns={"file": "series"}), on=["group", "series"], how="left")
assert J[fc[0]].notna().all()
assert ((J.anom_frac * J["T"]).round() == J.label_points).all()
J = J[J.label_points > 0]
Z = J[J.group == "Z"].copy(); Z["sha"] = Z.series.map(sha); assert Z.sha.notna().all()
keep = set(Z.sort_values("series").drop_duplicates("sha").series)           # first by sorted name
main = J[(J.group == "X") | ((J.group == "Z") & J.series.isin(keep))].copy()
P = J[(J.group == "P") & (J.series != "YAHOOA1_real_49")].copy()               # A1 duplicate pair real_18 == real_49
assert len(main) == 258 and len(P) == 243
for d in (main, P):
    d["D1"] = d["VUS|FIXED"] - d["VUS|SubPCA"]; d["D2"] = d["VUS|FIXED"] - d["VUS|PIX"]
    d["log_med_len"] = np.log10(d.med_len); d["log_amp"] = np.log10(d.amp_ratio)   # monotone: Spearman-invariant
FEAT = ["logT", "acf_peak", "rough", "nonstat", "spiky", "n_events", "log_med_len", "anom_frac", "log_amp"]

def rho_boot(d, f, t):
    x = d[f].to_numpy(); y = d[t].to_numpy(); fam = d.family.to_numpy()
    ok = ~(np.isnan(x) | np.isnan(y)); x, y, fam = x[ok], y[ok], fam[ok]
    r0 = spearmanr(x, y).statistic; U = np.unique(fam); idx = {u: np.where(fam == u)[0] for u in U}
    rng = np.random.default_rng(SEED); bs = []                                  # RNG re-seeded per (feature, target)
    for _ in range(NB):
        ii = np.concatenate([idx[u] for u in rng.choice(U, len(U))]); bs.append(spearmanr(x[ii], y[ii]).statistic)
    xr = np.empty_like(x); yr = np.empty_like(y)
    for u in U:                                                                 # within-family centred ranks; singleton family -> 0
        i = idx[u]
        xr[i] = rankdata(x[i]) - rankdata(x[i]).mean() if len(i) > 1 else 0
        yr[i] = rankdata(y[i]) - rankdata(y[i]).mean() if len(i) > 1 else 0
    return round(r0, 3), [round(float(np.nanquantile(bs, .025)), 3), round(float(np.nanquantile(bs, .975)), 3)], round(float(np.corrcoef(xr, yr)[0, 1]), 3)

rows = []
for t in ("D1", "D2"):
    for f in FEAT:
        r, ci, rw = rho_boot(main, f, t); rp = spearmanr(P[f], P[t], nan_policy="omit").statistic
        rows.append(dict(target=t, feature=f, rho=r, ci_lo=ci[0], ci_hi=ci[1], rho_within_family=rw, rho_P=round(float(rp), 3),
                         candidate=bool((ci[0] > 0 or ci[1] < 0) and np.sign(rw) == np.sign(r))))
T = pd.DataFrame(rows)
out = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else H / "results" / "ea1_table.csv"
T.to_csv(out, index=False)
main["amp_tert"] = pd.qcut(main.log_amp, 3, labels=["low", "mid", "high"])
print(main.groupby("amp_tert", observed=True)[["VUS|FIXED", "VUS|SubPCA", "VUS|PIX", "D1", "D2"]].mean().round(3).to_string())
print("rho(acf_peak, rough) =", round(float(spearmanr(main.acf_peak, main.rough).statistic), 4))
