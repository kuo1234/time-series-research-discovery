"""Pre-registered P2 analysis (P2_PROTOCOL §6).  usage: python p2_analyze.py <eval_rows_p2.csv.gz> <out_dir>
Seeds averaged within base first; paired percentile bootstrap, 10,000 draws, unit = base, seed = hash(set, contrast, metric).
Sets: H1-WS, H2-BURST/FREQ/PHASE (confirmation); E1-WS, E2-* (development, descriptive only).  Decision rules applied to H only."""
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

E = pd.read_csv(sys.argv[1])
OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
B = 10000
E["seed"] = E.seed.astype(str)
first = E.cond.str.split("|").str[0]
E["fam"] = np.where(E.set.isin(["E1", "H1"]), first, E.cond)
E.loc[E.cond.isin(["N0", "N1"]), "fam"] = "N"
E.loc[E.cond.str.startswith("BEN"), "fam"] = "BEN"
E["armro"] = E.arm + "|" + E.readout
SETS = {"H1-WS": ("H1", "WS"), "H1-W": ("H1", "W"), "H2-BURST": ("H2", "BURST"), "H2-FREQ": ("H2", "FREQ"), "H2-PHASE": ("H2", "PHASE"),
        "E1-WS": ("E1", "WS"), "E2-BURST": ("E2", "BURST"), "E2-FREQ": ("E2", "FREQ"), "E2-PHASE": ("E2", "PHASE")}
M = [m for m in ["vus_pr_all", "ap_weak_local", "ap_all", "recall_weak@0.01", "cover_strong@0.01", "far_point@0.01", "fa_ep_per_1k@0.01"] if m in E.columns]
S = E.groupby(["set", "fam", "base", "cond", "armro"], as_index=False)[M].mean()
BF = S.groupby(["set", "fam", "base", "armro"], as_index=False)[M].mean()

L = lambda a: f"{a}|LMP"
CONTR = {
    "K1 A4 - BASE_LMP": (L("A4"), "BASE_LMP|-"),
    "K2 A4 - P1NONE": (L("A4"), L("P1NONE")),
    "K3a A2 - A1 (EB)": (L("A2"), L("A1")),
    "K3b A3 - A1 (GP)": (L("A3"), L("A1")),
    "K3c A4 - A1 (EB+GP)": (L("A4"), L("A1")),
    "K4a A5 - A4 (guide MOR)": (L("A5"), L("A4")),
    "K4b A5 - A6 (MOR vs STFT)": (L("A5"), L("A6")),
    "K5a A4 - RK(LMP+NUM)": (L("A4"), "RK(LMP+NUM)|-"),
    "K5b A4 - RK(LMP+GO_STFT)": (L("A4"), "RK(LMP+GO_STFT)|-"),
    "K5c A5 - RK(LMP+NUM)": (L("A5"), "RK(LMP+NUM)|-"),
    "K5d A5 - RK(LMP+GO_STFT)": (L("A5"), "RK(LMP+GO_STFT)|-"),
    # descriptive (not used by the decision rules)
    "d1 A1 - P1NONE (val change only)": (L("A1"), L("P1NONE")),
    "d2 A5 - BASE_LMP": (L("A5"), "BASE_LMP|-"),
    "d3 A6 - BASE_LMP": (L("A6"), "BASE_LMP|-"),
    "d4 RK(LMP+A4) - BASE_LMP": ("RK(LMP+A4)|LMP", "BASE_LMP|-"),
    "d5 RK(LMP+NUM) - BASE_LMP": ("RK(LMP+NUM)|-", "BASE_LMP|-"),
    "d6 RK(LMP+GO_STFT) - BASE_LMP": ("RK(LMP+GO_STFT)|-", "BASE_LMP|-"),
    "d7 A4[P] - BASE_P": ("A4|P", "BASE_P|-"),
    "d8 P1MOR - BASE_LMP": (L("P1MOR"), "BASE_LMP|-"),
    "d9 A2 - BASE_LMP": (L("A2"), "BASE_LMP|-"),
    "d10 A3 - BASE_LMP": (L("A3"), "BASE_LMP|-"),
    "d11 RK(LMP+A5) - BASE_LMP": ("RK(LMP+A5)|LMP", "BASE_LMP|-"),
}


def level(st, fam, arm, m):
    return BF[(BF.set == st) & (BF.fam == fam) & (BF.armro == arm)].set_index("base")[m]


def boot(x, seed):
    x = np.asarray(x, float)
    bs = x[np.random.default_rng(seed).integers(0, len(x), size=(B, len(x)))].mean(1)
    return float(x.mean()), float(np.quantile(bs, .025)), float(np.quantile(bs, .975)), int((x > 0).sum()), len(x)


rows = []
for sname, (st, fam) in SETS.items():
    for cname, (a, b) in CONTR.items():
        for m in M:
            x = (level(st, fam, a, m) - level(st, fam, b, m)).dropna()
            if len(x) < 3:
                continue
            d, lo, hi, npos, n = boot(x.to_numpy(), 202612500000 + 2 * (zlib.crc32(f"{sname}|{cname}|{m}".encode()) % 10_000_000))
            rows.append(dict(set=sname, contrast=cname, prereg=cname[0] == "K", metric=m, diff=d, lo=lo, hi=hi, n_pos=npos, n=n))
P = pd.DataFrame(rows)
P.to_csv(OUT / "paired.csv", index=False)
BF.groupby(["set", "fam", "armro"])[M].mean().reset_index().to_csv(OUT / "levels.csv", index=False)

# per-seed contrasts
S2 = E.groupby(["set", "fam", "base", "armro", "seed"], as_index=False)[M].mean()
sp = []
for sname, (st, fam) in SETS.items():
    for seed in ("0", "1", "2"):
        for cname in ("K1 A4 - BASE_LMP", "K2 A4 - P1NONE", "K4a A5 - A4 (guide MOR)", "K5b A4 - RK(LMP+GO_STFT)"):
            a, b = CONTR[cname]
            def lv(arm):
                d = S2[(S2.set == st) & (S2.fam == fam) & (S2.armro == arm) & (S2.seed.isin([seed, "-"]))]
                return d.groupby("base")
            for m in ("vus_pr_all", "ap_weak_local"):
                x = (lv(a)[m].mean() - lv(b)[m].mean()).dropna()
                if len(x):
                    sp.append(dict(set=sname, seed=seed, contrast=cname, metric=m, diff=float(x.mean()), n=len(x)))
pd.DataFrame(sp).to_csv(OUT / "seed_spread.csv", index=False)


def r(s, c, m="vus_pr_all"):
    q = P[(P.set == s) & (P.contrast.str.startswith(c + " ")) & (P.metric == m)]
    return None if q.empty else q.iloc[0]


dec = {}
k1w, k1v, k2w = r("H1-WS", "K1", "ap_weak_local"), r("H1-WS", "K1"), r("H1-WS", "K2", "ap_weak_local")
dec["rule1_negative_transfer_fixed_H1WS"] = dict(
    value=bool(k1w is not None and k1w.lo > -0.05 and k1v.lo > -0.02 and k2w.lo > 0),
    K1_weak_local=[k1w["diff"], k1w.lo, k1w.hi], K1_vus=[k1v["diff"], k1v.lo, k1v.hi], K2_weak_local=[k2w["diff"], k2w.lo, k2w.hi])
for fam in ("BURST", "FREQ", "PHASE"):
    s = f"H2-{fam}"
    k1, k5a, k5b = r(s, "K1"), r(s, "K5a"), r(s, "K5b")
    k4a, k4b = r(s, "K4a"), r(s, "K4b")
    dec[f"rule2_increment_{s}"] = dict(K1_lo_pos=bool(k1.lo > 0), beats_simple=bool(k1.lo > 0 and k5a.lo > 0 and k5b.lo > 0),
                                       K1=[k1["diff"], k1.lo, k1.hi], K5a=[k5a["diff"], k5a.lo, k5a.hi], K5b=[k5b["diff"], k5b.lo, k5b.hi])
    dec[f"rule3_guide_{s}"] = dict(guide=bool(k4a.lo > 0), constant_q=bool(k4a.lo > 0 and k4b.lo > 0),
                                   K4a=[k4a["diff"], k4a.lo, k4a.hi], K4b=[k4b["diff"], k4b.lo, k4b.hi])
g = []
for st in ("H1", "H2"):
    for m in ("far_point@0.01", "fa_ep_per_1k@0.01"):
        for arm in (L("A4"), L("A5")):
            a = BF[(BF.set == st) & (BF.fam == "N") & (BF.armro == arm)][m].mean()
            b = BF[(BF.set == st) & (BF.fam == "N") & (BF.armro == "BASE_LMP|-")][m].mean()
            g.append(dict(set=st, metric=m, arm=arm, value=float(a), base_lmp=float(b), ratio=float(a / b) if b > 0 else None, ok=bool(a <= 2 * b)))
cs = r("H1-WS", "K1", "cover_strong@0.01")
dec["rule4_guards"] = dict(rows=g, H1WS_strong_cov_diff=None if cs is None else float(cs["diff"]),
                           ok=bool(all(x["ok"] for x in g if x["arm"] == L("A4")) and (cs is None or cs["diff"] >= -0.05)))
(OUT / "decision.json").write_text(json.dumps(dec, indent=1, default=float))
print(json.dumps(dec, indent=1, default=float))
