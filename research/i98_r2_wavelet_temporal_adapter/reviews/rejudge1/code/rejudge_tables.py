"""All tables quoted in R2_INDEPENDENT_REJUDGE.md, from the four eval files.
usage: python rejudge_tables.py <results_dir>
Paired percentile bootstrap, 4,000 draws, unit = base (DEV / fixtures) or series within benchmark (REAL); one fixed seed per table."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(sys.argv[1])
B = 4000


def boot(x, seed):
    x = np.asarray(x, float)
    bs = x[np.random.default_rng(seed).integers(0, len(x), size=(B, len(x)))].mean(1)
    return dict(diff=x.mean(), lo=np.quantile(bs, .025), hi=np.quantile(bs, .975), n_pos=int((x > 0).sum()), n=len(x))


def paired(df, unit, a, b, col, seed):
    A = df[df.arm == a].groupby(unit)[col].mean()
    Bv = df[df.arm == b].groupby(unit)[col].mean()
    return boot((A - Bv).dropna().sort_index().to_numpy(), seed)


# ---------------------------------------------------------------- DEV (30 bases x 53 conditions)
E = pd.read_csv(R / "dev" / "eval_dev.csv.gz")
cols = ["ap_weak_local", "ap_weak_halo", "ap_all", "vus_pr_all", "recall_weak@0.01", "cover_strong@0.01"]
lev = E[E.kind == "WS"].groupby(["arm", "base"])[cols].mean().groupby("arm").mean()
lev.to_csv(R / "tables_dev_ws_levels.csv")
rows = []
for i, (a, b) in enumerate([("LMP_HAAR", "BASE_LMP"), ("LMP_HAAR", "LMP_FIR"), ("LMP_HAAR", "LMP_DIL"), ("HAAR", "FIR"), ("HAAR", "DIL"),
                            ("LMP_RICKER", "LMP_DIL"), ("LMP_RICKER", "LMP_FIR"), ("LMP_RICKER", "LMP_HAAR"), ("RICKER", "DIL"),
                            ("LMP_MORLET_E", "LMP_HAAR_E"), ("LMP_HAAR", "LMP_DIFF1"), ("LMP_HAAR", "BASE_P")]):
    for j, c in enumerate(["ap_weak_local", "ap_weak_halo", "vus_pr_all", "cover_strong@0.01"]):
        rows.append(dict(set="DEV_WS", contrast=f"{a} - {b}", metric=c, **paired(E[E.kind == "WS"], "base", a, b, c, 202612300100 + 10 * i + j)))

# ---------------------------------------------------------------- REAL (244 scored series)
ER = pd.read_csv(R / "eval_real.csv.gz")
ER["grp"] = ER.bench.where(ER.bench.isin(["A3", "A4"]), "NAB")
lv = ER.groupby(["arm", "grp"]).vus.mean().unstack()[["A3", "A4", "NAB"]]
lv["macro3"] = lv.mean(1)
lv.to_csv(R / "tables_real_vus_levels.csv")
for i, (a, b) in enumerate([("LMP_HAAR", "BASE_LMP"), ("LMP_DIFF1", "BASE_LMP"), ("LMP_HAAR", "LMP_DIFF1"), ("LMP_HAAR", "LMP_FIR"),
                            ("LMP_RICKER", "LMP_DIL"), ("LMP_HAAR", "LMP_HAAR_PFX"), ("HAAR", "DIFF1")]):
    for j, g in enumerate(["A3", "A4", "NAB"]):
        rows.append(dict(set=f"REAL_{g}", contrast=f"{a} - {b}", metric="vus", **paired(ER[ER.grp == g], "series", a, b, "vus", 202612300200 + 10 * i + j)))

# ---------------------------------------------------------------- independent clean-frequency fixture (numeric only)
EF = pd.read_csv(R / "eval_freq.csv")
EF.pivot_table(index="arm", columns="cond", values="ap").to_csv(R / "tables_freq_ap_levels.csv")
for i, (a, b) in enumerate([("MORLET_E", "FIR"), ("MORLET_E", "DIL"), ("MORLET_E", "HAAR_E"), ("HAAR", "FIR"), ("RICKER", "FIR")]):
    for j, c in enumerate(["FUP", "FDOWN", "PHASE", "AMP"]):
        rows.append(dict(set=f"FREQ_{c}", contrast=f"{a} - {b}", metric="ap", **paired(EF[EF.cond == c], "base", a, b, "ap", 202612300300 + 10 * i + j)))

# ---------------------------------------------------------------- PR #99 frequency fixture with sealed CLIP scores
FQ = pd.read_csv(R / "eval_r2fixture.csv")
FQ.pivot_table(index="arm", columns="fam", values="vus").to_csv(R / "tables_r2fixture_vus_levels.csv")
for i, (a, b) in enumerate([("MORLET_E", "BASE_LMP"), ("LMP_MORLET_E", "BASE_LMP"), ("MORLET_E", "FIR"), ("LMP_MORLET_E", "LMP_FIR"),
                            ("HAAR", "FIR"), ("LMP_HAAR", "BASE_LMP")]):
    for j, f in enumerate(["BURST", "FREQ", "PHASE"]):
        rows.append(dict(set=f"R2FIX_{f}", contrast=f"{a} - {b}", metric="vus", **paired(FQ[FQ.fam == f], "base", a, b, "vus", 202612300400 + 10 * i + j)))

pd.DataFrame(rows).to_csv(R / "tables_paired.csv", index=False)
print(len(rows))
