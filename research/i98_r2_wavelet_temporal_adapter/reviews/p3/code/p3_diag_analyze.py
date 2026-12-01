"""P3 phase A analysis: readout x adapter decomposition (descriptive; H1/H2 are exposed development sets).
usage: python p3_diag_analyze.py <eval_rows_diagA.csv.gz> <out_dir>"""
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
E = pd.read_csv(sys.argv[1])
OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
E["seed"] = E.seed.astype(str)
first = E.cond.str.split("|").str[0]
E["fam"] = np.where(E.set.isin(["E1", "H1"]), first, E.cond)
E.loc[E.cond.isin(["N0", "N1"]), "fam"] = "N"
E.loc[E.cond.str.startswith("BEN"), "fam"] = "BEN"
E["armro"] = E.arm + "|" + E.readout
SETS = {"VAL-WS": ("VAL", "WS"), "VAL-WEAK": ("VAL", "WEAK"), "VAL-FQT": ("VAL", "FQT"), "VAL-STRONG": ("VAL", "STRONG"),
        "H1-WS": ("H1", "WS"), "H1-W": ("H1", "W"), "H2-BURST": ("H2", "BURST"), "H2-FREQ": ("H2", "FREQ"), "H2-PHASE": ("H2", "PHASE"),
        "E1-WS": ("E1", "WS"), "E2-FREQ": ("E2", "FREQ")}
M = ["vus_pr_all", "ap_weak_local", "ap_all", "far_point@0.01"]
S = E.groupby(["set", "fam", "base", "cond", "armro"], as_index=False)[M].mean()
BF = S.groupby(["set", "fam", "base", "armro"], as_index=False)[M].mean()


def lv(st, fam, arm, m):
    return BF[(BF.set == st) & (BF.fam == fam) & (BF.armro == arm)].set_index("base")[m]


def boot(x, key, B=10000):
    x = np.asarray(x, float)
    r = np.random.default_rng(202612600000 + zlib.crc32(key.encode()) % 10_000_000)
    bs = x[r.integers(0, len(x), size=(B, len(x)))].mean(1)
    return float(x.mean()), float(np.quantile(bs, .025)), float(np.quantile(bs, .975)), len(x)


ROS = ("LMP", "L", "M", "P3")
rows = []
# 1. level table per readout
lev = []
for sn, (st, fam) in SETS.items():
    for arm in ("BASE", "P1NONE", "A2", "A3", "A4", "A4a25", "A4a50", "A4a75"):
        for ro in ROS:
            for m in ("vus_pr_all", "ap_weak_local"):
                v = lv(st, fam, f"{arm}|{ro}", m)
                if len(v):
                    lev.append(dict(set=sn, arm=arm, readout=ro, metric=m, value=float(v.mean())))
    for c in ("BASE_LMP|-", "RK(LMP+NUM_knn1_m4)|-", "RK(LMP+GO_STFT)|-", "RK(LMP+SPEC_CENT)|-", "SPEC_CENT|-", "GO_STFT|-", "RK(LMP+A4)|LMP"):
        for m in ("vus_pr_all", "ap_weak_local"):
            v = lv(st, fam, c, m)
            if len(v):
                lev.append(dict(set=sn, arm=c, readout="-", metric=m, value=float(v.mean())))
LV = pd.DataFrame(lev)
LV.to_csv(OUT / "diagA_levels.csv", index=False)
# 2. contrasts: adapter effect within the same readout; base readout differences; alpha
C = []
for sn, (st, fam) in SETS.items():
    for m in ("vus_pr_all", "ap_weak_local"):
        pairs = []
        for ro in ROS:
            pairs += [(f"A4-BASE@{ro}", f"A4|{ro}", f"BASE|{ro}"), (f"P1NONE-BASE@{ro}", f"P1NONE|{ro}", f"BASE|{ro}"),
                      (f"A4-P1NONE@{ro}", f"A4|{ro}", f"P1NONE|{ro}")]
        pairs += [(f"BASE@{ro}-BASE@LMP", f"BASE|{ro}", "BASE|LMP") for ro in ("L", "M", "P3")]
        pairs += [(f"A4a{a}-BASE@LMP", f"A4a{a}|LMP", "BASE|LMP") for a in ("25", "50", "75")]
        for name, a, b in pairs:
            x = (lv(st, fam, a, m) - lv(st, fam, b, m)).dropna()
            if len(x) >= 3:
                d, lo, hi, n = boot(x.to_numpy(), f"{sn}|{name}|{m}")
                C.append(dict(set=sn, contrast=name, metric=m, diff=d, lo=lo, hi=hi, n=n))
        # adapter x readout interaction: (A4-BASE)@P3 - (A4-BASE)@LMP
        x = ((lv(st, fam, "A4|P3", m) - lv(st, fam, "BASE|P3", m)) - (lv(st, fam, "A4|LMP", m) - lv(st, fam, "BASE|LMP", m))).dropna()
        if len(x) >= 3:
            d, lo, hi, n = boot(x.to_numpy(), f"{sn}|int|{m}")
            C.append(dict(set=sn, contrast="INT (A4-BASE)@P3 - (A4-BASE)@LMP", metric=m, diff=d, lo=lo, hi=hi, n=n))
CC = pd.DataFrame(C)
CC.to_csv(OUT / "diagA_contrasts.csv", index=False)
with open(OUT / "diagA_summary.txt", "w") as f:
    for m in ("vus_pr_all", "ap_weak_local"):
        t = LV[(LV.metric == m) & (LV.readout != "-")].pivot_table(index=["arm", "readout"], columns="set", values="value").round(3)
        f.write(f"## levels {m}\n{t.to_string()}\n\n")
        t = LV[(LV.metric == m) & (LV.readout == "-")].pivot_table(index="arm", columns="set", values="value").round(3)
        f.write(f"## controls {m}\n{t.to_string()}\n\n")
        x = CC[CC.metric == m].copy()
        x["v"] = x.apply(lambda r: f"{r['diff']:+.3f} [{r.lo:+.3f},{r.hi:+.3f}]", axis=1)
        f.write(f"## contrasts {m}\n{x.pivot(index='contrast', columns='set', values='v').to_string()}\n\n")
print((OUT / "diagA_summary.txt").read_text())
