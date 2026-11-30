"""Pre-registered analysis (PILOT_PROTOCOL §6).  usage: python analyze_pilot_v2.py <eval_rows.csv.gz> <out_dir>
Seeds are averaged within base first; paired percentile bootstrap (4,000 draws, unit = base) for every contrast; the decision rules are
applied mechanically to C1-C5 on E1-WS, E2-FREQ, E2-BURST, E2-PHASE."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

E = pd.read_csv(sys.argv[1])
OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
B = 4000

E["fam"] = np.where(E.set == "E1", E.cond.str.split("|").str[0], E.cond)          # E1: WS/W/S/N0..; E2: BURST/FREQ/PHASE/N0/N1
E.loc[(E.set == "E1") & E.cond.isin(["N0", "N1"]), "fam"] = "N"
E.loc[(E.set == "E1") & E.cond.str.startswith("BEN"), "fam"] = "BEN"
E.loc[(E.set == "E2") & E.cond.isin(["N0", "N1"]), "fam"] = "N"
E["armro"] = E.arm + "|" + E.readout
SETS = {"E1-WS": ("E1", "WS"), "E2-FREQ": ("E2", "FREQ"), "E2-BURST": ("E2", "BURST"), "E2-PHASE": ("E2", "PHASE")}
M = ["ap_weak_local", "vus_pr_all", "ap_all", "cover_strong@0.01", "cover_weak@0.01", "recall_weak@0.01", "far_point@0.01", "fa_ep_per_1k@0.01"]
M = [m for m in M if m in E.columns]

# seed-mean within (set, base, cond, arm, readout)
S = E.groupby(["set", "fam", "base", "cond", "armro"], as_index=False)[M].mean()
base_fam = S.groupby(["set", "fam", "base", "armro"], as_index=False)[M].mean()       # mean over conditions of the family, per base


import zlib


def boot(x, seed):
    """4,000-draw percentile bootstrap (protocol) + a 40,000-draw check; seeds are a deterministic function of (set, contrast, metric),
    NOT of the order in which contrasts are listed (an earlier version used a running counter, which moved a borderline CI bound across 0)."""
    x = np.asarray(x, float)
    bs = x[np.random.default_rng(seed).integers(0, len(x), size=(B, len(x)))].mean(1)
    bl = x[np.random.default_rng(seed + 1).integers(0, len(x), size=(40000, len(x)))].mean(1)
    return float(x.mean()), float(np.quantile(bs, .025)), float(np.quantile(bs, .975)), int((x > 0).sum()), len(x), float(np.quantile(bl, .025)), float(np.quantile(bl, .975))


def level(sfam, arm, m):
    d = base_fam[(base_fam.set == sfam[0]) & (base_fam.fam == sfam[1]) & (base_fam.armro == arm)]
    return d.set_index("base")[m]


rows, k = [], 0
CONTR = {
    "C1 AD-MOR - BASE_LMP": ("AD-MOR|LMP", "BASE_LMP|-"),
    "C2 AD-MOR - RK(LMP+GO_MORLET)": ("AD-MOR|LMP", "RK(LMP+GO_MORLET)|-"),
    "C3 AD-MOR - AD-NONE": ("AD-MOR|LMP", "AD-NONE|LMP"),
    "C4 AD-MOR - AD-STFT": ("AD-MOR|LMP", "AD-STFT|LMP"),
    "C5 AD-MOR - AD-MOR[gshift]": ("AD-MOR|LMP", "AD-MOR[gshift]|LMP"),
    "x1 AD-MOR - AD-MOR[g0]": ("AD-MOR|LMP", "AD-MOR[g0]|LMP"),
    "x2 AD-MOR - AD-RAWD": ("AD-MOR|LMP", "AD-RAWD|LMP"),
    "x3 AD-MOR - AD-NUMONLY": ("AD-MOR|LMP", "AD-NUMONLY|LMP"),
    "x4 AD-MOR - ZC5(LMP+GO_MORLET)": ("AD-MOR|LMP", "ZC5(LMP+GO_MORLET)|-"),
    "x5 RK(LMP+AD-MOR) - BASE_LMP": ("RK(LMP+AD-MOR)|LMP", "BASE_LMP|-"),
    "x6 RK(LMP+AD-MOR) - RK(LMP+GO_MORLET)": ("RK(LMP+AD-MOR)|LMP", "RK(LMP+GO_MORLET)|-"),
    "p1 AD-MOR[P] - BASE_P": ("AD-MOR|P", "BASE_P|-"),
    "p2 AD-NONE[P] - BASE_P": ("AD-NONE|P", "BASE_P|-"),
    "p3 AD-MOR[P] - AD-NONE[P]": ("AD-MOR|P", "AD-NONE|P"),
    "g1 GO_MORLET - GO_STFT": ("GO_MORLET|-", "GO_STFT|-"),
    # ---- post hoc / exploratory (NOT in the frozen protocol; added after seeing the C1-C5 results to check what the simple controls do)
    "h1 AD-MOR - RK(LMP+GO_STFT)": ("AD-MOR|LMP", "RK(LMP+GO_STFT)|-"),
    "h2 AD-STFT - RK(LMP+GO_STFT)": ("AD-STFT|LMP", "RK(LMP+GO_STFT)|-"),
    "h3 AD-NONE - BASE_LMP": ("AD-NONE|LMP", "BASE_LMP|-"),
    "h4 AD-STFT - BASE_LMP": ("AD-STFT|LMP", "BASE_LMP|-"),
    "h5 AD-STFT - AD-NONE": ("AD-STFT|LMP", "AD-NONE|LMP"),
    "h6 AD-RAWD - AD-NONE": ("AD-RAWD|LMP", "AD-NONE|LMP"),
    "h7 AD-MOR - RK(LMP+NUM)": ("AD-MOR|LMP", "RK(LMP+NUM)|-"),
    "h8 AD-MOR - GO_RAWD": ("AD-MOR|LMP", "GO_RAWD|-"),
    "h9 RK(LMP+GO_STFT) - BASE_LMP": ("RK(LMP+GO_STFT)|-", "BASE_LMP|-"),
    "h10 RK(LMP+GO_MORLET) - BASE_LMP": ("RK(LMP+GO_MORLET)|-", "BASE_LMP|-"),
}
for sname, sfam in SETS.items():
    for cname, (a, b) in CONTR.items():
        for m in M:
            try:
                x = (level(sfam, a, m) - level(sfam, b, m)).dropna()
            except Exception:
                continue
            if len(x) < 3:
                continue
            d, lo, hi, npos, n, lo4, hi4 = boot(x.to_numpy(), 202612400000 + 2 * (zlib.crc32(f"{sname}|{cname}|{m}".encode()) % 10_000_000))
            rows.append(dict(set=sname, contrast=cname, prereg=cname[0] == "C", metric=m, diff=d, lo=lo, hi=hi, n_pos=npos, n=n, lo_40k=lo4, hi_40k=hi4))
P = pd.DataFrame(rows)
P.to_csv(OUT / "paired.csv", index=False)

# levels
lv = base_fam.groupby(["set", "fam", "armro"])[M].mean().reset_index()
lv.to_csv(OUT / "levels.csv", index=False)

# per-seed contrasts on the primary metric (seed spread)
S2 = E.groupby(["set", "fam", "base", "armro", "seed"], as_index=False)[M].mean()
sp = []
for sname, (st, fam) in SETS.items():
    for seed in sorted(E[E.seed != "-"].seed.unique()):
        for a, b in (("AD-MOR|LMP", "BASE_LMP|-"), ("AD-NONE|LMP", "BASE_LMP|-"), ("AD-MOR|LMP", "AD-NONE|LMP")):
            def lv_(arm):
                d = S2[(S2.set == st) & (S2.fam == fam) & (S2.armro == arm) & (S2.seed.isin([str(seed), "-"]))]
                return d.groupby("base")["vus_pr_all"].mean()
            x = (lv_(a) - lv_(b)).dropna()
            sp.append(dict(set=sname, seed=seed, contrast=f"{a} - {b}", metric="vus_pr_all", diff=float(x.mean()), n=len(x)))
pd.DataFrame(sp).to_csv(OUT / "seed_spread.csv", index=False)

# ---------------------------------------------------------------- decision rules (protocol §6), mechanical
def row(s, c, m="vus_pr_all"):
    r = P[(P.set == s) & (P.contrast.str.startswith(c)) & (P.metric == m)]
    return r.iloc[0] if len(r) else None


dec = {}
for s in SETS:
    c = {n: row(s, n) for n in ("C1", "C2", "C3", "C4", "C5")}
    ok = all(c[n] is not None for n in c)
    inc = bool(ok and c["C1"].lo > 0 and c["C2"].lo > 0 and c["C3"].lo > 0 and c["C5"]["diff"] > 0)
    wav = bool(inc and c["C4"].lo > 0)
    cov = None
    if s == "E1-WS":
        r = row(s, "C1", "cover_strong@0.01")
        cov = None if r is None else float(r["diff"])
    dec[s] = dict(contrasts={n: (None if c[n] is None else dict(diff=float(c[n]["diff"]), lo=float(c[n].lo), hi=float(c[n].hi))) for n in c},
                  increment=inc, wavelet_specific=wav, e1_strong_cov_diff=cov)
# cost guards (E1/E2 normals): realised FAR and false episodes of AD-MOR vs BASE_LMP
g = []
for st in ("E1", "E2"):
    for m in ("far_point@0.01", "fa_ep_per_1k@0.01"):
        if m in base_fam.columns:
            a = base_fam[(base_fam.set == st) & (base_fam.fam == "N") & (base_fam.armro == "AD-MOR|LMP")][m].mean()
            b = base_fam[(base_fam.set == st) & (base_fam.fam == "N") & (base_fam.armro == "BASE_LMP|-")][m].mean()
            g.append(dict(set=st, metric=m, ad_mor=float(a), base_lmp=float(b), ratio=float(a / b) if b > 0 else None))
dec["guards"] = g
(OUT / "decision.json").write_text(json.dumps(dec, indent=1))
print(json.dumps(dec, indent=1)[:3000])
