"""Tables for R2_REVIEW_ERRATUM_1 §5 from replay_fusion.py outputs (+ contract checks against rejudge1 / PR #99 numbers).
usage: python replay_tables.py <replay_out_dir> <rejudge1_results_dir> <pr99_results_dir> <out_dir>
Paired percentile bootstrap, 4,000 draws, unit = base (DEV) or series within benchmark (REAL); fixed seeds per table row."""
import sys
from pathlib import Path
import numpy as np, pandas as pd

OUT, RJ, PR, TO = (Path(a) for a in sys.argv[1:5])
TO.mkdir(parents=True, exist_ok=True)
B = 4000
BR = ("HAAR", "DIFF1", "RICKER", "NUM_knn1_m4")
FU = ("Z", "ZC5", "RK")


def boot(x, seed):
    x = np.asarray(x, float)
    bs = x[np.random.default_rng(seed).integers(0, len(x), size=(B, len(x)))].mean(1)
    return dict(diff=x.mean(), lo=np.quantile(bs, .025), hi=np.quantile(bs, .975), n_pos=int((x > 0).sum()), n=len(x))


def paired(df, unit, a, b, col, seed):
    A = df[df.arm == a].groupby(unit)[col].mean(); Bv = df[df.arm == b].groupby(unit)[col].mean()
    return boot((A - Bv).dropna().sort_index().to_numpy(), seed)


rows, lv = [], []
# ---------------------------------------------------------------- DEV
E = pd.read_csv(OUT / "eval_dev.csv.gz")
cols = ["ap_weak_local", "vus_pr_all", "recall_weak@0.01", "cover_strong@0.01", "ap_all", "far_point@0.01", "fa_ep_per_1k@0.01"]
ws = E[E.kind == "WS"].groupby(["arm", "base"])[cols[:5]].mean().groupby("arm").mean()
nrm = E[E.kind == "N"].groupby(["arm", "base"])[["far_point@0.01", "fa_ep_per_1k@0.01"]].mean().groupby("arm").mean().add_prefix("N_")
lev = ws.join(nrm)
lev.to_csv(TO / "replay_dev_ws_levels.csv")
arms = ["BASE_LMP"] + [f"{f}_{k}" for k in BR for f in FU] + list(BR)
i = 0
for a in arms:
    if a == "BASE_LMP":
        continue
    for c in ("ap_weak_local", "vus_pr_all", "cover_strong@0.01"):
        i += 1
        rows.append(dict(set="DEV_WS", contrast=f"{a} - BASE_LMP", metric=c, **paired(E[E.kind == "WS"], "base", a, "BASE_LMP", c, 202612310000 + i)))
for k in BR:
    for f in ("ZC5", "RK"):
        for c in ("ap_weak_local", "vus_pr_all", "cover_strong@0.01"):
            i += 1
            rows.append(dict(set="DEV_WS", contrast=f"{f}_{k} - Z_{k}", metric=c, **paired(E[E.kind == "WS"], "base", f"{f}_{k}", f"Z_{k}", c, 202612310000 + i)))
# ---------------------------------------------------------------- REAL
R = pd.read_csv(OUT / "eval_real.csv.gz")
R["grp"] = R.bench.where(R.bench.isin(["A3", "A4"]), "NAB")
rl = R.groupby(["arm", "grp"])[["vus", "ap"]].mean().unstack()
rv = rl["vus"][["A3", "A4", "NAB"]].copy(); rv["macro3"] = rv.mean(1)
ra = rl["ap"][["A3", "A4", "NAB"]].copy(); ra["macro3"] = ra.mean(1)
rv.to_csv(TO / "replay_real_vus_levels.csv"); ra.to_csv(TO / "replay_real_ap_levels.csv")
for a in [x for x in arms if x != "BASE_LMP"]:
    for g in ("A3", "A4", "NAB"):
        i += 1
        rows.append(dict(set=f"REAL_{g}", contrast=f"{a} - BASE_LMP", metric="vus", **paired(R[R.grp == g], "series", a, "BASE_LMP", "vus", 202612320000 + i)))
for k in BR:
    for f in ("ZC5", "RK"):
        for g in ("A3", "A4", "NAB"):
            i += 1
            rows.append(dict(set=f"REAL_{g}", contrast=f"{f}_{k} - Z_{k}", metric="vus", **paired(R[R.grp == g], "series", f"{f}_{k}", f"Z_{k}", "vus", 202612320000 + i)))
# macro (3 benchmark equal weight) paired vs BASE_LMP: mean of three per-bench series-bootstrap draws
def macro(a, b, seed):
    rng = np.random.default_rng(seed); draws = []; pt = []
    for g in ("A3", "A4", "NAB"):
        d = R[R.grp == g]
        A = d[d.arm == a].set_index("series").vus; Bv = d[d.arm == b].set_index("series").vus
        x = (A - Bv).dropna().to_numpy(); pt.append(x.mean())
        draws.append(x[rng.integers(0, len(x), size=(B, len(x)))].mean(1))
    m = np.mean(draws, 0)
    return dict(diff=float(np.mean(pt)), lo=np.quantile(m, .025), hi=np.quantile(m, .975), n_pos=-1, n=3)
for a in [x for x in arms if x != "BASE_LMP"]:
    i += 1
    rows.append(dict(set="REAL_macro3", contrast=f"{a} - BASE_LMP", metric="vus", **macro(a, "BASE_LMP", 202612330000 + i)))
for k in BR:
    for f in ("ZC5", "RK"):
        i += 1
        rows.append(dict(set="REAL_macro3", contrast=f"{f}_{k} - Z_{k}", metric="vus", **macro(f"{f}_{k}", f"Z_{k}", 202612330000 + i)))
P = pd.DataFrame(rows); P.to_csv(TO / "replay_paired.csv", index=False)
# ---------------------------------------------------------------- z-dominance diagnostics (DEV WS)
Z = pd.read_csv(OUT / "zdiag_dev_ws.csv")
zd = Z.groupby("branch")[["sd_lmp", "sd_branch", "absmax_lmp", "absmax_branch", "frac_top2_branch_dominates", "frac_clipped_branch", "frac_clipped_lmp"]].median()
zd.to_csv(TO / "replay_zdiag_dev_ws_median.csv")
# ---------------------------------------------------------------- contract checks
chk = []
rj = pd.read_csv(RJ / "tables_dev_ws_levels.csv").set_index("arm")
for a_new, a_old in (("Z_HAAR", "LMP_HAAR"), ("Z_DIFF1", "LMP_DIFF1"), ("Z_RICKER", "LMP_RICKER"), ("BASE_LMP", "BASE_LMP"), ("HAAR", "HAAR"), ("DIFF1", "DIFF1"), ("RICKER", "RICKER")):
    for c_new, c_old in (("ap_weak_local", "ap_weak_local"), ("vus_pr_all", "vus_pr_all"), ("cover_strong@0.01", "cover_strong@0.01")):
        chk.append(dict(set="DEV_WS", arm=a_new, metric=c_new, replay=lev.loc[a_new, c_new], reference=rj.loc[a_old, c_old], source="rejudge1/tables_dev_ws_levels.csv"))
pl = pd.read_csv(PR / "dev" / "levels.csv")
for m_pr, c_new in (("ap_weak_local", "ap_weak_local"), ("vus_pr_all", "vus_pr_all")):
    v = pl[(pl.stratum == "WS") & (pl.metric == m_pr) & (pl.arm == "NUM_knn1_m4")]
    if len(v):
        chk.append(dict(set="DEV_WS", arm="NUM_knn1_m4", metric=c_new, replay=lev.loc["NUM_knn1_m4", c_new], reference=float(v.level.iloc[0]), source="PR99 results/dev/levels.csv"))
rr = pd.read_csv(RJ / "tables_real_vus_levels.csv").set_index("arm")
for a_new, a_old in (("Z_HAAR", "LMP_HAAR"), ("Z_DIFF1", "LMP_DIFF1"), ("Z_RICKER", "LMP_RICKER"), ("BASE_LMP", "BASE_LMP")):
    for g in ("A3", "A4", "NAB"):
        chk.append(dict(set="REAL", arm=a_new, metric=f"vus_{g}", replay=rv.loc[a_new, g], reference=rr.loc[a_old, g], source="rejudge1/tables_real_vus_levels.csv"))
prl = pd.read_csv(PR / "real" / "levels.csv")
for g in ("A3", "A4", "NAB"):
    v = prl[(prl.stratum == g) & (prl.metric == "vus_pr_all") & (prl.arm == "NUM_knn1_m4")]
    chk.append(dict(set="REAL", arm="NUM_knn1_m4", metric=f"vus_{g}", replay=rv.loc["NUM_knn1_m4", g], reference=float(v.level.iloc[0]), source="PR99 results/real/levels.csv"))
C = pd.DataFrame(chk); C["abs_diff"] = (C.replay - C.reference).abs(); C.to_csv(TO / "replay_contract_checks.csv", index=False)
print(C.abs_diff.max(), len(C)); print(prl.metric.unique()); print(lev.round(4).to_string()); print(rv.round(4).to_string())
