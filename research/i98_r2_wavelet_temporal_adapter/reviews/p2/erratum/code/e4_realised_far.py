"""Erratum item 4: (a) validate the own re-implementation against eval_rows.csv.gz, (b) realised FAR / false episodes at the nominal LOBO 1% tau
(N0/N1/BEN), (c) ORACLE matched-FAR diagnostic (tau from the held-out base's OWN N0/N1, or pooled over all bases of the set) -- NOT deployable.
Writes results/far_validation.csv, far_rows.csv.gz, far_summary.csv."""
import zlib
import numpy as np
import pandas as pd
import common as C

ARMS_REPORT = [("BASE_LMP", "-"), ("BASE_P", "-"), ("AD-MOR", "LMP"), ("AD-MOR", "P"), ("AD-NONE", "LMP"), ("AD-NONE", "P"),
               ("AD-STFT", "LMP"), ("AD-STFT", "P"), ("RK(LMP+NUM)", "-"), ("RK(LMP+GO_STFT)", "-"), ("NUM_knn1_m4", "-")]
MODES = ("nominal_lobo", "oracle_own", "oracle_pool")

labels = C.load_labels()
src = C.load_arms()
bases = {}
for sk in labels:
    s, b, c = sk.split("|", 2)
    bases.setdefault(s, {}).setdefault(b, []).append(sk)

rows = []
for (arm, ro, seed), per in src.items():
    for st, bd in bases.items():
        if not all(sk in per for b in bd for sk in bd[b] if sk.split("|", 2)[2] in C.NORMAL):
            continue
        norm = {b: [per[sk] for sk in bd[b] if sk.split("|", 2)[2] in C.NORMAL] for b in bd}
        pooled = C.calibrate_tau([a for b in bd for a in norm[b]])
        for b, sks in bd.items():
            taus = {"nominal_lobo": C.calibrate_tau([a for o in bd if o != b for a in norm[o]]),
                    "oracle_own": C.calibrate_tau(norm[b]), "oracle_pool": pooled}
            for sk in sks:
                cond = sk.split("|", 2)[2]
                for mode, tau in taus.items():
                    if mode != "nominal_lobo" and (arm, ro) not in ARMS_REPORT:
                        continue
                    rows.append(dict(set=st, base=b, cond=cond, arm=arm, readout=ro, seed=seed, mode=mode, tau=tau,
                                     **C.thresh_metrics(per[sk], labels[sk], tau)))
R = pd.DataFrame(rows)
R.to_csv(C.OUT / "far_rows.csv.gz", index=False, compression="gzip")

# ---- (a) validation against P1 eval_rows
E = pd.read_csv(C.EVAL_ROWS, dtype={"seed": str, "readout": str})
N = R[R["mode"] == "nominal_lobo"]
K = ["set", "base", "cond", "arm", "readout", "seed"]
mp = {"far_point": "far_point@0.01", "fa_ep_per_1k": "fa_ep_per_1k@0.01", "tau": "tau@0.01", "recall_weak": "recall_weak@0.01",
      "cover_weak": "cover_weak@0.01", "cover_strong": "cover_strong@0.01"}
M = N.merge(E[K + list(mp.values())], on=K, suffixes=("", "_p1"))
val = []
for scope, sel in (("BASE_LMP", M.arm == "BASE_LMP"), ("AD-MOR[LMP]", (M.arm == "AD-MOR") & (M.readout == "LMP")), ("all arms", M.arm == M.arm)):
    d = M[sel]
    for mine, theirs in mp.items():
        diff = (d[mine] - d[theirs]).abs()
        val.append(dict(scope=scope, metric=theirs, n_rows=int(diff.notna().sum()), max_abs_diff=float(diff.max()),
                        n_rows_diff_gt_1e9=int((diff > 1e-9).sum())))
V = pd.DataFrame(val)
V["n_nominal_rows_mine"] = len(N)
V["n_matched_to_eval_rows"] = len(M)
V.to_csv(C.OUT / "far_validation.csv", index=False)
print(V.to_string())

# ---- (b)/(c) summaries by family, per-base mean over (conds, seeds), bootstrap over bases
def fam(st, cond):
    if cond in C.NORMAL:
        return "N"
    if cond.startswith("BEN"):
        return cond
    return cond.split("|")[0] if st == "E1" else cond


R["fam"] = [fam(s, c) for s, c in zip(R.set, R.cond)]
MET = ["far_point", "fa_ep_per_1k", "recall_weak", "cover_weak", "recall_strong", "cover_strong"]
pb = R.groupby(["set", "fam", "arm", "readout", "mode", "base"], as_index=False)[MET].mean()
out = []
for (st, f, arm, ro, mode), g in pb.groupby(["set", "fam", "arm", "readout", "mode"]):
    if (arm, ro) not in ARMS_REPORT:
        continue
    for m in MET:
        x = g[m].dropna().to_numpy()
        if len(x) == 0:
            continue
        mean, lo, hi = C.boot_ci(x, seed=zlib.crc32(f"{st}|{f}|{arm}|{ro}|{mode}|{m}".encode()) % 10**7)
        out.append(dict(set=st, fam=f, arm=arm, readout=ro, mode=mode, metric=m, mean=mean, lo=lo, hi=hi, n_bases=len(x)))
S = pd.DataFrame(out)
S.to_csv(C.OUT / "far_summary.csv", index=False)
print(len(S))
