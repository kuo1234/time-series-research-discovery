"""EXT-JOIN-0 (Issue #86): zero-compute join of PUBLISHED per-series VUS-PR. No label is read and no metric is computed here.
Inputs (all committed or public):
  repo main: research/vlm4ts_o1_temporal_scale/e_expand/results/ex_per_series.csv (E-EXPAND X, 188 TSB-AD-U eval series; FIXED/ORIG = ViT4TS)
             research/vlm4ts_o1_temporal_scale/e_enc/results/ee_per_series.csv     (E-ENC Z, 84 series)
  TheDatumOrg/TSB-AD @303dffb: benchmark_exp/benchmark_eval_results/uni_mergedTable_VUS-PR.csv and
             benchmark_exp/leaderboard_results/{Uni_MMPAD,Uni_Syntropic,Uni_Time_RCD,Uni_TSPulse}.csv, CHARM_uni_mergedTable_VUS-PR.csv
Evaluator parity: our SubPCA/POLY/MP VUS equal TSB-AD's on the same series (checked below)."""
import numpy as np, pandas as pd, json, sys
J = sys.argv[1] if len(sys.argv) > 1 else "join/"
tb = pd.read_csv(J + "tsbad_uni_VUS-PR_303dffb.csv"); tb.columns = [c.strip() for c in tb.columns]; tb["key"] = tb.file.str.replace(".csv", "", regex=False).str.strip()
def lb(fn, col="VUS-PR", fcol="file"):
    d = pd.read_csv(J + fn); d.columns = [c.strip() for c in d.columns]; d["key"] = d[fcol].astype(str).str.replace(".csv", "", regex=False).str.strip(); return d[["key", col]]
mm = lb("Uni_MMPAD.csv").rename(columns={"VUS-PR": "MMPAD"}); sy = lb("Uni_Syntropic.csv").rename(columns={"VUS-PR": "Syntropic"})
rc = lb("Uni_Time_RCD.csv", fcol="filename").rename(columns={"VUS-PR": "TimeRCD_ZS"})
ch = pd.read_csv(J + "CHARM_uni_mergedTable_VUS-PR.csv"); ch.columns = [c.strip() for c in ch.columns]; ch["key"] = ch.file.str.replace(".csv", "", regex=False).str.strip(); ch = ch[["key", "CHARM_kNN", "CHARM_ZS"]]
tp = pd.read_csv(J + "Uni_TSPulse.csv"); tp.columns = [c.strip() for c in tp.columns]; tp["key"] = tp.file.str.replace(".csv", "", regex=False).str.strip(); tp = tp[["key", "TSPulse (ZS)"]]
ex = pd.read_csv(J + "ex_per_series.csv"); ee = pd.read_csv(J + "ee_per_series.csv")
X = ex[ex.group == "X"].copy(); X["key"] = X.series.str.replace("^X_", "", regex=True)
Z = ee[ee.group == "Z"].copy(); Z["key"] = Z.series.astype(str).str.replace("^[A-Z]+_", "", regex=True)
COMP = ["MMPAD", "Sub-PCA", "TimeRCD_ZS", "TSPulse (ZS)", "CHARM_ZS", "Syntropic", "CHARM_kNN"]
out = {}; rows = []
for name, D in (("X", X), ("Z", Z)):
    M = D.merge(tb[["key", "Sub-PCA", "POLY", "MatrixProfile"]], on="key").merge(mm, on="key").merge(sy, on="key").merge(ch, on="key").merge(rc, on="key").merge(tp, on="key")
    assert len(M) == len(D), (name, len(M), len(D))
    par = {o: float((M[o] - M[t]).abs().max()) for o, t in (("VUS|SubPCA", "Sub-PCA"), ("VUS|POLY", "POLY"), ("VUS|MP", "MatrixProfile"))}
    fam = M.family.to_numpy(); fs = sorted(set(fam)); g = {f: np.flatnonzero(fam == f) for f in fs}; rng = np.random.default_rng(9871)
    res = {}
    for c in COMP:
        d = (M["VUS|FIXED"] - M[c]).to_numpy(); est = np.mean([d[g[f]].mean() for f in fs])
        bt = [np.mean([d[rng.choice(g[f], len(g[f]))].mean() for f in fs]) for _ in range(10000)]
        res[c] = dict(est=float(est), ci95=[float(np.quantile(bt, .025)), float(np.quantile(bt, .975))], n_fixed_better=int((d > 0).sum()), n=int(len(d)),
                      fixed_pooled=float(M["VUS|FIXED"].mean()), comp_pooled=float(M[c].mean()))
    out[name] = dict(n=int(len(M)), families={f: int(len(g[f])) for f in fs}, evaluator_parity_max_abs=par, FIXED_minus=res,
                     family_means={a: {f: float(M[M.family == f][a].mean()) for f in fs} for a in ["VUS|FIXED", "VUS|ORIG"] + COMP})
    M["set"] = name; rows.append(M[["set", "family", "key", "VUS|ORIG", "VUS|FIXED", "Sub-PCA", "POLY", "MatrixProfile"] + [c for c in COMP if c != "Sub-PCA"]])
pd.concat(rows).to_csv("extjoin_per_series.csv", index=False)
json.dump(out, open("extjoin_summary.json", "w"), indent=1)
print(json.dumps({k: {c: (round(v["FIXED_minus"][c]["est"], 3), [round(x, 3) for x in v["FIXED_minus"][c]["ci95"]]) for c in COMP} for k, v in out.items()}))
