"""Pre-registered P3 analysis on H3 (P3_PROTOCOL §6).  usage: python p3_analyze.py <eval_rows_h3.csv.gz> <h3_score_dir> <out_dir>
Q1-Q4 paired bootstrap (10,000, unit = base, seed averaged within base), decision rules 1-5, per-seed contrasts, and the #101-contract matched
realised FP-budget ORACLE (diagnostic only)."""
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "adapter_pilot" / "code"))
import numeric_controls as nc  # noqa: E402

E = pd.read_csv(sys.argv[1], dtype={"seed": str})
SD, OUT = Path(sys.argv[2]), Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)
first = E.cond.str.split("|").str[0]
E["fam"] = np.where(E.set == "H3D", first, E.cond)
E.loc[E.cond.isin(["N0", "N1"]), "fam"] = "N"
E.loc[E.cond.str.startswith("BEN"), "fam"] = "BEN"
E["armro"] = E.arm + "|" + E.readout
SETS = {"H3D-WS": ("H3D", "WS"), "H3D-W": ("H3D", "W"), "H3F-FREQ": ("H3F", "FREQ"), "H3F-PHASE": ("H3F", "PHASE"), "H3F-BURST": ("H3F", "BURST"),
        "H3F-FREQX": ("H3F", "FREQX")}
M = [m for m in ["vus_pr_all", "ap_weak_local", "ap_all", "recall_weak@0.01", "cover_strong@0.01", "far_point@0.01", "fa_ep_per_1k@0.01"] if m in E.columns]
S = E.groupby(["set", "fam", "base", "cond", "armro"], as_index=False)[M].mean()
BF = S.groupby(["set", "fam", "base", "armro"], as_index=False)[M].mean()
L = lambda a: f"{a}|LMP"
CONTR = {
    "Q1 C1 - BASE_LMP": (L("C1"), "BASE_LMP|-"),
    "Q2 C1 - C2": (L("C1"), L("C2")),
    "Q3 R4F - A4F": (L("R4F"), L("A4F")),
    "Q4a C1 - RK(LMP+NUM)": (L("C1"), "RK(LMP+NUM_knn1_m4)|-"),
    "Q4b C1 - RK(LMP+GO_STFT)": (L("C1"), "RK(LMP+GO_STFT)|-"),
    "Q4c C1 - RK(LMP+SPEC_CENT)": (L("C1"), "RK(LMP+SPEC_CENT)|-"),
    "d1 C2 - BASE_LMP": (L("C2"), "BASE_LMP|-"),
    "d2 R4F - BASE_LMP": (L("R4F"), "BASE_LMP|-"),
    "d3 A4F - BASE_LMP": (L("A4F"), "BASE_LMP|-"),
    "d4 RK(LMP+C1) - BASE_LMP": ("RK(LMP+C1)|LMP", "BASE_LMP|-"),
    "d5 BASE_P3 - BASE_LMP": ("BASE|P3", "BASE_LMP|-"),
    "d6 C1[P3] - BASE_P3": ("C1|P3", "BASE|P3"),
    "d7 RK(LMP+SPEC_CENT) - BASE_LMP": ("RK(LMP+SPEC_CENT)|-", "BASE_LMP|-"),
    "d8 RK(LMP+NUM) - BASE_LMP": ("RK(LMP+NUM_knn1_m4)|-", "BASE_LMP|-"),
    "d9 RK(LMP+GO_STFT) - BASE_LMP": ("RK(LMP+GO_STFT)|-", "BASE_LMP|-"),
    "d10 C2 - RK(LMP+SPEC_CENT)": (L("C2"), "RK(LMP+SPEC_CENT)|-"),
}


def lv(st, fam, arm, m):
    return BF[(BF.set == st) & (BF.fam == fam) & (BF.armro == arm)].set_index("base")[m]


def boot(x, key, B=10000):
    x = np.asarray(x, float)
    r = np.random.default_rng(202612700000 + 2 * (zlib.crc32(key.encode()) % 10_000_000))
    bs = x[r.integers(0, len(x), size=(B, len(x)))].mean(1)
    return float(x.mean()), float(np.quantile(bs, .025)), float(np.quantile(bs, .975)), int((x > 0).sum()), len(x)


rows = []
for sn, (st, fam) in SETS.items():
    for cn, (a, b) in CONTR.items():
        for m in M:
            x = (lv(st, fam, a, m) - lv(st, fam, b, m)).dropna()
            if len(x) >= 3:
                d, lo, hi, npos, n = boot(x.to_numpy(), f"{sn}|{cn}|{m}")
                rows.append(dict(set=sn, contrast=cn, prereg=cn[0] == "Q", metric=m, diff=d, lo=lo, hi=hi, n_pos=npos, n=n))
P = pd.DataFrame(rows)
P.to_csv(OUT / "paired.csv", index=False)
BF.groupby(["set", "fam", "armro"])[M].mean().reset_index().to_csv(OUT / "levels.csv", index=False)

S2 = E.groupby(["set", "fam", "base", "armro", "seed"], as_index=False)[M].mean()
sp = []
for sn, (st, fam) in SETS.items():
    for seed in "012":
        for cn in ("Q1 C1 - BASE_LMP", "Q2 C1 - C2", "Q3 R4F - A4F", "Q4c C1 - RK(LMP+SPEC_CENT)"):
            a, b = CONTR[cn]
            g = lambda arm: S2[(S2.set == st) & (S2.fam == fam) & (S2.armro == arm) & S2.seed.isin([seed, "-"])].groupby("base")
            for m in ("vus_pr_all", "ap_weak_local"):
                x = (g(a)[m].mean() - g(b)[m].mean()).dropna()
                if len(x):
                    sp.append(dict(set=sn, seed=seed, contrast=cn, metric=m, diff=float(x.mean()), n=len(x)))
pd.DataFrame(sp).to_csv(OUT / "seed_spread.csv", index=False)


def r(s, c, m="vus_pr_all"):
    q = P[(P.set == s) & (P.contrast.str.startswith(c + " ")) & (P.metric == m)]
    return None if q.empty else q.iloc[0]


def ci(x):
    return None if x is None else [float(x["diff"]), float(x.lo), float(x.hi)]


dec = {}
w, v = r("H3D-WS", "Q1", "ap_weak_local"), r("H3D-WS", "Q1")
dec["rule1_ws_safe"] = dict(value=bool(w.lo > -0.05 and v.lo > -0.02), weak_local=ci(w), vus=ci(v))
g = []
for fam in ("N", "BEN"):
    for m in ("far_point@0.01", "fa_ep_per_1k@0.01"):
        a = BF[(BF.set == "H3D") & (BF.fam == fam) & (BF.armro == L("C1"))][m].mean()
        b = BF[(BF.set == "H3D") & (BF.fam == fam) & (BF.armro == "BASE_LMP|-")][m].mean()
        g.append(dict(fam=fam, metric=m, c1=float(a), base_lmp=float(b), ok=bool(a <= 2 * b + 1e-12)))
for fam in ("N",):
    for m in ("far_point@0.01", "fa_ep_per_1k@0.01"):
        a = BF[(BF.set == "H3F") & (BF.fam == fam) & (BF.armro == L("C1"))][m].mean()
        b = BF[(BF.set == "H3F") & (BF.fam == fam) & (BF.armro == "BASE_LMP|-")][m].mean()
        g.append(dict(fam="H3F-N", metric=m, c1=float(a), base_lmp=float(b), ok=bool(a <= 2 * b + 1e-12)))
cs = r("H3D-WS", "Q1", "cover_strong@0.01")
dec["rule2_cost"] = dict(value=bool(all(x["ok"] for x in g) and cs["diff"] >= -0.05), rows=g, ws_strong_cov=ci(cs))
for s in ("H3F-FREQ", "H3F-FREQX", "H3F-PHASE", "H3F-BURST"):
    q1, q4 = r(s, "Q1"), [r(s, c) for c in ("Q4a", "Q4b", "Q4c")]
    dec[f"rule3_4_{s}"] = dict(Q1_lo_pos=bool(q1.lo > 0), beats_all_simple=bool(q1.lo > 0 and all(x.lo > 0 for x in q4)),
                               Q1=ci(q1), Q4a=ci(q4[0]), Q4b=ci(q4[1]), Q4c=ci(q4[2]))
q2w, q2f = r("H3D-WS", "Q2", "ap_weak_local"), r("H3F-FREQ", "Q2")
dec["rule5_readout_alignment"] = dict(value=bool((q2w.lo > 0 and q2f["diff"] > -0.02) or (q2f.lo > 0 and q2w["diff"] > -0.02)),
                                      Q2_ws_weak_local=ci(q2w), Q2_freq_vus=ci(q2f), Q3_ws_weak_local=ci(r("H3D-WS", "Q3", "ap_weak_local")),
                                      Q3_freq_vus=ci(r("H3F-FREQ", "Q3")))

# ---- #101-contract matched realised FP-budget oracle (diagnostic only)
labels = json.loads((SD / "labels.json").read_text())
Bz = np.load(SD / "scores" / "baselines.npz")
base = {}
for k in Bz.files:
    sk, nm = k.rsplit("::", 1)
    base.setdefault(nm, {})[sk] = Bz[k]
SRC = {("BASE_LMP", "-"): base["BASE_LMP"]}
for c in ("NUM_knn1_m4", "GO_STFT", "SPEC_CENT"):
    SRC[(f"RK(LMP+{c})", "-")] = {sk: nc.fuse("RK", base["BASE_LMP"][sk], base[c][sk]) for sk in base["BASE_LMP"]}
for arm in ("C1", "C2"):
    for sd in "012":
        D = np.load(SD / "scores" / f"{arm}_s{sd}.npz")
        SRC[(arm, sd)] = {k.rsplit("::", 1)[0]: D[k] for k in D.files if k.endswith("::LMP")}


def tau_cal(arrs, far=0.01):
    v = np.sort(np.concatenate([np.asarray(a, float) for a in arrs]))[::-1]
    k = int(np.floor(far * len(v)))
    return float(v[k]) if k < len(v) else float("-inf")


def bg8(lab):
    m = np.zeros(lab["T"], bool)
    for e in lab["events"]:
        m[max(0, e["start"] - 8):e["end"] + 8] = True
    return ~m


keys = {}
for sk in labels:
    s, b, c = sk.split("|", 2)
    keys.setdefault((s, b), []).append((sk, c))
mr = []
for (st, b), kc in keys.items():
    pool = lambda per: [per[sk] for (s2, b2), kk in keys.items() if s2 == st and b2 != b for sk, c in kk if c in ("N0", "N1")]
    ref = SRC[("BASE_LMP", "-")]
    rt = tau_cal(pool(ref))
    for (arm, sd), per in SRC.items():
        tn = tau_cal(pool(per))
        for sk, c in kc:
            lab = labels[sk]
            if not lab["events"]:
                continue
            bg, s = bg8(lab), np.asarray(per[sk], float)
            Bud = int((np.asarray(ref[sk]) > rt)[bg].sum())
            v = np.sort(s[bg])[::-1]
            tm = float("-inf") if Bud >= len(v) else float(v[Bud])
            for mode, tau in (("nominal_lobo", tn), ("matched_budget", tm)):
                o = dict(set=st, base=b, cond=c, fam=("WS" if c.startswith("WS") else "W" if c.startswith("W|") else c), arm=arm, seed=sd, mode=mode,
                         budget=Bud, fp=int((s > tau)[bg].sum()))
                for cls in ("weak", "strong"):
                    sp_ = [(e["start"], e["end"]) for e in lab["events"] if e["cls"] == cls]
                    o[f"recall_{cls}"] = float(np.mean([s[max(0, a - 8):b_ + 8].max() > tau for a, b_ in sp_])) if sp_ else np.nan
                mr.append(o)
MR = pd.DataFrame(mr)
MR.to_csv(OUT / "matched_fp_rows.csv.gz", index=False, compression="gzip")
pb = MR.groupby(["set", "fam", "base", "arm", "mode"], as_index=False)[["fp", "recall_weak", "recall_strong"]].mean()
mp_rows = []
for (st, fam, mode), gdf in pb.groupby(["set", "fam", "mode"]):
    rref = gdf[gdf.arm == "BASE_LMP"].set_index("base")
    for arm in gdf.arm.unique():
        if arm == "BASE_LMP":
            continue
        a = gdf[gdf.arm == arm].set_index("base")
        for m in ("recall_weak", "recall_strong", "fp"):
            x = (a[m] - rref[m]).dropna()
            if len(x) >= 3:
                d, lo, hi, npos, n = boot(x.to_numpy(), f"mfp|{st}|{fam}|{mode}|{arm}|{m}")
                mp_rows.append(dict(set=st, fam=fam, mode=mode, arm=arm, metric=m, diff_vs_BASE_LMP=d, lo=lo, hi=hi, n=n,
                                    arm_level=float(a[m].mean()), base_level=float(rref[m].mean())))
pd.DataFrame(mp_rows).to_csv(OUT / "matched_fp_paired.csv", index=False)
(OUT / "decision.json").write_text(json.dumps(dec, indent=1, default=float))
print(json.dumps(dec, indent=1, default=float))
