"""MM-R local reconciliation (CPU, label-free except for reading the already-computed MM-2 per-series metrics).
Inputs: MM-2 results (mm2_per_series.csv, mm2_counts.csv, real_info.json), MM-R VUS (mmr_vus_all_arms.csv), mm_common.py.
Outputs (out/): mmr_paired_contrasts_M1M2.csv, mmr_vus_contrasts.csv, mmr_fixed_alpha_orion.csv, mmr_phase_coverage.csv.
Bootstrap: series-level, 2000 draws, seed 20261031 (same as MM-2). Ties = |d| <= 1e-12. Series without labels are excluded.
Usage: python mmr_local.py <mm1_dir_with_mm_common> <mm2_results_dir> <out_dir>"""
import sys, json, pathlib, numpy as np, pandas as pd
MM1, R2, OUT = (pathlib.Path(a) for a in sys.argv[1:4]); sys.path.insert(0, str(MM1)); import mm_common as mc
P = pd.read_csv(R2 / "mm2_per_series.csv"); C = pd.read_csv(R2 / "mm2_counts.csv"); info = json.loads((R2 / "real_info.json").read_text())
V = pd.read_csv(OUT / "mmr_vus_all_arms.csv"); G4 = ["A3", "A4", "NABDEV", "NABU"]; SEED, NB = 20261031, 2000
def boot(d):
    d = np.asarray(d, float); d = d[~np.isnan(d)]; rng = np.random.default_rng(SEED); m = d[rng.integers(0, len(d), size=(NB, len(d)))].mean(1)
    return dict(mean=round(float(d.mean()), 4), lo=round(float(np.quantile(m, .025)), 4), hi=round(float(np.quantile(m, .975)), 4), n=len(d),
                better=int((d > 1e-12).sum()), worse=int((d < -1e-12).sum()), ties=int((np.abs(d) <= 1e-12).sum()))
PAIRS = [("PH_k3_ovl", "AP_k3_ovl"), ("PH_k3_ovl", "AP_k1_ovl"), ("PH_k3_ovl", "PH_med"), ("PH_k3_ovl", "M0"), ("AP_k1_ovl", "AP_k3_ovl"),
         ("AP_k3_ovl", "M0"), ("AP_k1_ovl", "M0"), ("AP_k3_ovl", "AP_k3_self"), ("AP_k1_ovl", "AP_k1_self"), ("AP_k3_ovl", "POLY"), ("PH_k3_ovl", "POLY"), ("AP_k3_ovl", "MP")]
base = P[P.arm.isin(["POLY", "CHRONOS", "DIFF", "MP", "SubPCA"])][["group", "series", "arm", "VUS"]]
VV = pd.concat([V, base]).pivot_table(index=["group", "series"], columns="arm", values="VUS")
rows = []
for G in G4:
    for m in ("M1", "M2", "VUS"):
        q = VV.loc[G] if m == "VUS" else P[P.group == G].pivot_table(index="series", columns="arm", values=m)
        for a, b in PAIRS: rows.append(dict(group=G, metric=m, contrast=f"{a} - {b}", **boot(q[a] - q[b])))
pd.DataFrame(rows).to_csv(OUT / "mmr_paired_contrasts.csv", index=False)
mac = [dict(group=G, arm=a, VUS=round(float(VV.loc[G][a].mean()), 4)) for G in G4 for a in VV.columns]
pd.DataFrame(mac).to_csv(OUT / "mmr_vus_macro.csv", index=False)
pa = C.groupby(["group", "arm", "alpha"])[["otp", "ofp", "ofn"]].sum().reset_index()
f1 = lambda tp, fp, fn: (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0
pa["F1"] = [round(f1(r.otp, r.ofp, r.ofn), 4) for r in pa.itertuples()]; pa.to_csv(OUT / "mmr_fixed_alpha_orion.csv", index=False)
cov = []
for k, v in info.items():
    G, s = k.split("/", 1); n = v["windows"]; Ph = v["P_hat"]; ids = range(n); ovl = [[j for j in ids if abs(i - j) > 3] for i in ids]
    def sizes(Pp):
        g = mc.phase_groups(n, 60, Pp)
        if g is None: return [len(o) for o in ovl], [True] * n
        out = [([j for j in g[i] if j in ovl[i]]) for i in ids]
        return [len(S) if len(S) >= 3 else len(ovl[i]) for i, S in zip(ids, out)], [len(S) < 3 for S in out]
    szf, fbf = sizes(Ph); szi, fbi = sizes(None if Ph is None else float(round(Ph)))
    cov.append(dict(group=G, series=s, windows=n, P_hat=Ph, P_int=None if Ph is None else int(round(Ph)), acf_h=round(v["acf_h"], 4),
                    n_phases_int=v["n_phases"], sub_patch=bool(Ph is not None and Ph < 16), gated_frac_float=round(1 - float(np.mean(fbf)), 4),
                    refset_median_float=float(np.median(szf)), refset_median_ovl=float(np.median([len(o) for o in ovl])),
                    gated_frac_int=round(1 - float(np.mean(fbi)), 4), int_contract_equals_ovl=bool(szi == [len(o) for o in ovl])))
pd.DataFrame(cov).to_csv(OUT / "mmr_phase_coverage.csv", index=False); print("MMR_LOCAL_DONE", len(rows), len(cov))
