"""Erratum item 4 (ORACLE, DIAGNOSTIC ONLY; uses event labels; not deployable): per-series matched REALISED FP-budget scalar oracle, following the
#101 contract (R6B_REVIEW_ERRATUM_1 s3, erratum1/code/e1_oracle.py):
  bg8 = points outside +-8 of every event; strict '>' alarm; budget B = the reference method's realised bg8 FP count on THE SAME series;
  oracle tau = lowest scalar tau with #(bg8 score > tau) <= B  ->  tau = (B+1)-th largest bg8 score (v[B]); B=0 -> max bg8; B >= n_bg8 -> -inf.
  Ties at v[B] are not alarms, so the achieved count can be < B (reported as shortfall, never claimed equal).
Reference = BASE_LMP at its nominal LOBO 1% tau (pool of the other bases' N0/N1 of the same set).  Arms (LMP readout) : BASE_LMP, A4, P1NONE, RK(LMP+NUM),
RK(LMP+GO_STFT).  Also reports the P1/P2 'oracle_own' tau (own base N0/N1 at 1%) applied to the event series to show its realised FP there.
Sets: H1 (WS, W) and H2 (BURST, FREQ, PHASE).  Writes results/matched_fp_rows.csv.gz, matched_fp_validation.csv, matched_fp_summary.csv, matched_fp_paired.csv."""
import json
import sys

import numpy as np
import pandas as pd
import common as C

sys.path.insert(0, str(C.ROOT / "adapter_pilot" / "code"))
import numeric_controls as nc  # noqa: E402

TOL, GAP, FAR = 8, 8, 0.01
labels = json.loads((C.SCORES / "labels.json").read_text())


def tau_cal(arrs, far=FAR):
    v = np.sort(np.concatenate([np.asarray(a, float).ravel() for a in arrs]))[::-1]
    k = int(np.floor(far * len(v)))
    return float(v[k]) if k < len(v) else float("-inf")


def tau_budget(s, bg, B):
    v = np.sort(np.asarray(s, float)[bg])[::-1]
    return float("-inf") if B >= len(v) else float(v[B])


def masks(L):
    T = L["T"]
    m = np.zeros(T, bool)
    for e in L["events"]:
        m[max(0, e["start"] - TOL):min(T, e["end"] + TOL)] = True
    return ~m


def episodes(alarm):
    idx = np.flatnonzero(alarm)
    out = []
    if len(idx):
        s = p = idx[0]
        for i in idx[1:]:
            if i - p - 1 > GAP:
                out.append((int(s), int(p) + 1)); s = i
            p = i
        out.append((int(s), int(p) + 1))
    return out


def metrics(s, L, tau):
    T = L["T"]
    bg = masks(L)
    alarm = s > tau
    ev = L["events"]
    o = dict(fp=int(alarm[bg].sum()), far_point=float(alarm[bg].mean()))
    hit = {}
    for cls in ("weak", "strong"):
        sp = [(e["start"], e["end"]) for e in ev if e["cls"] == cls]
        hit[cls] = [s[max(0, a - TOL):min(T, b + TOL)].max() > tau for a, b in sp]
        o[f"recall_{cls}"] = float(np.mean(hit[cls])) if sp else np.nan
        o[f"cover_{cls}"] = float(np.mean([alarm[a:b].mean() for a, b in sp])) if sp else np.nan
    o["joint_recall"] = float(all(hit["weak"] + hit["strong"])) if (hit["weak"] and hit["strong"]) else np.nan
    evmask = ~bg
    o["fa_ep_per_1k"] = 1000.0 * sum(1 for a, b in episodes(alarm) if not evmask[a:b].any()) / T
    return o


# ---- sources: arm -> {key: score}
Bz = np.load(C.SCORES / "baselines.npz")
base = {}
for k in Bz.files:
    sk, nm = k.rsplit("::", 1)
    base.setdefault(nm, {})[sk] = Bz[k]
SRC = {("BASE_LMP", "-"): base["BASE_LMP"],
       ("RK(LMP+NUM)", "-"): {sk: nc.fuse("RK", base["BASE_LMP"][sk], base["NUM_knn1_m4"][sk]) for sk in base["BASE_LMP"]},
       ("RK(LMP+GO_STFT)", "-"): {sk: nc.fuse("RK", base["BASE_LMP"][sk], base["GO_STFT"][sk]) for sk in base["BASE_LMP"]}}
for arm in ("A4", "P1NONE"):
    for sd in "012":
        D = np.load(C.SCORES / f"{arm}_s{sd}.npz")
        SRC[(arm, sd)] = {k.rsplit("::", 1)[0]: D[k] for k in D.files if k.endswith("::LMP")}

FAM = lambda st, cond: "WS" if (st == "H1" and cond.startswith("WS")) else ("W" if (st == "H1" and cond.startswith("W|")) else cond)
keys = {}
for sk in labels:
    s, b, c = sk.split("|", 2)
    if s in ("H1", "H2"):
        keys.setdefault((s, b), []).append((sk, c))


def nominal(per, st, b):
    pool = [per[sk] for (s, bb), kc in keys.items() if s == st and bb != b for sk, c in kc if c in ("N0", "N1")]
    return tau_cal(pool)


def own(per, st, b):
    return tau_cal([per[sk] for sk, c in keys[(st, b)] if c in ("N0", "N1")])


rows = []
for (st, b), kc in keys.items():
    ref = SRC[("BASE_LMP", "-")]
    ref_tau = nominal(ref, st, b)
    for (arm, sd), per in SRC.items():
        t_nom, t_own = nominal(per, st, b), own(per, st, b)
        for sk, c in kc:
            if c in ("N0", "N1", "BEN_LVL", "BEN_AMP") or labels[sk]["kind"] == "normal":
                continue
            L, s, sr = labels[sk], np.asarray(per[sk], float), np.asarray(ref[sk], float)
            bg = masks(L)
            Bud = int((sr > ref_tau)[bg].sum())            # reference realised bg8 FP count on this series
            t_m = tau_budget(s, bg, Bud)
            for mode, tau in (("nominal_lobo", t_nom), ("oracle_own_N", t_own), ("matched_budget", t_m)):
                rows.append(dict(set=st, base=b, cond=c, fam=FAM(st, c), arm=arm, seed=sd, mode=mode, tau=tau, budget=Bud,
                                 n_bg8=int(bg.sum()), **metrics(s, L, tau)))
R = pd.DataFrame(rows)
R["shortfall"] = np.where(R["mode"] == "matched_budget", R.budget - R.fp, np.nan)
R.to_csv(C.OUT / "matched_fp_rows.csv.gz", index=False, compression="gzip")

# ---- validation of the own re-implementation against eval_rows_p2 (nominal LOBO, 1%)
E = pd.read_csv(C.EVAL_ROWS, dtype={"seed": str, "readout": str})
E = E[E.readout.isin(["LMP", "-"])]
N = R[R["mode"] == "nominal_lobo"].merge(E, on=["set", "base", "cond", "arm", "seed"], suffixes=("", "_e"))
val = []
for mine, theirs in (("tau", "tau@0.01"), ("far_point", "far_point@0.01"), ("recall_weak", "recall_weak@0.01"), ("cover_weak", "cover_weak@0.01"),
                     ("cover_strong", "cover_strong@0.01"), ("fa_ep_per_1k", "fa_ep_per_1k@0.01")):
    d = (N[mine] - N[theirs]).abs()
    val.append(dict(metric=theirs, n_rows=int(d.notna().sum()), max_abs_diff=float(d.max())))
V = pd.DataFrame(val)
V["n_rows_mine_nominal"] = int((R["mode"] == "nominal_lobo").sum())
V.to_csv(C.OUT / "matched_fp_validation.csv", index=False)
print(V)

# ---- summaries: seed mean within (base,cond) -> cond mean within base -> boot over bases
MET = ["fp", "far_point", "recall_weak", "cover_weak", "recall_strong", "cover_strong", "joint_recall", "fa_ep_per_1k", "budget", "shortfall"]
sc = R.groupby(["set", "fam", "base", "cond", "arm", "mode"], as_index=False)[MET].mean()
pb = sc.groupby(["set", "fam", "base", "arm", "mode"], as_index=False)[MET].mean()
pb.to_csv(C.OUT / "matched_fp_per_base.csv", index=False)
S = pb.groupby(["set", "fam", "arm", "mode"], as_index=False)[MET].mean()
S["n_bases"] = pb.groupby(["set", "fam", "arm", "mode"]).base.nunique().values
S.to_csv(C.OUT / "matched_fp_summary.csv", index=False)
rows = []
for (st, fam, mode), g in pb.groupby(["set", "fam", "mode"]):
    for arm in g.arm.unique():
        if arm == "BASE_LMP":
            continue
        a = g[g.arm == arm].set_index("base")
        r = g[g.arm == "BASE_LMP"].set_index("base")
        for m in ("recall_weak", "cover_weak", "recall_strong", "cover_strong", "joint_recall", "fa_ep_per_1k", "fp", "far_point"):
            x = (a[m] - r[m]).dropna()
            if len(x) < 3:
                continue
            d, lo, hi, npos, n = C.boot(x.to_numpy(), C.seed_of(st, fam, arm, mode, m))
            rows.append(dict(set=st, fam=fam, mode=mode, arm=arm, metric=m, diff_vs_BASE_LMP=d, lo=lo, hi=hi, n_pos=npos, n=n))
P = pd.DataFrame(rows)
P.to_csv(C.OUT / "matched_fp_paired.csv", index=False)
pd.set_option("display.width", 250)
print(S[S.fam.isin(["WS", "BURST", "FREQ", "PHASE", "W"])].round(3).to_string())
print(P[P["mode"] == "matched_budget"].round(3).to_string())
