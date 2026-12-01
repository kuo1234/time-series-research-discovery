"""Erratum item 3: sensitivity of the E2-BURST VUS-PR contrasts (existing eval_rows only).  Unit = base (n=12); seed-mean within base unless stated.
Writes results/burst_bootstrap_sensitivity.csv, burst_per_seed.csv, burst_loo.csv, burst_per_base.csv, burst_exact_tests.csv"""
import itertools
import zlib
import numpy as np
import pandas as pd
from scipy import stats
import common as C

E = pd.read_csv(C.EVAL_ROWS, dtype={"seed": str, "readout": str})
E = E[(E.set == "E2") & (E.cond == "BURST")]
M = "vus_pr_all"
ARMS = {"MOR": ("AD-MOR", "LMP"), "NONE": ("AD-NONE", "LMP"), "STFT": ("AD-STFT", "LMP"), "LMP": ("BASE_LMP", "-"),
        "RKSTFT": ("RK(LMP+GO_STFT)", "-"), "RKMOR": ("RK(LMP+GO_MORLET)", "-"), "g0": ("AD-MOR[g0]", "LMP"), "gsh": ("AD-MOR[gshift]", "LMP")}
CONTR = {"C3 AD-MOR - AD-NONE": ("MOR", "NONE"), "h1 AD-MOR - RK(LMP+GO_STFT)": ("MOR", "RKSTFT"), "C1 AD-MOR - BASE_LMP": ("MOR", "LMP"),
         "C2 AD-MOR - RK(LMP+GO_MORLET)": ("MOR", "RKMOR"), "C4 AD-MOR - AD-STFT": ("MOR", "STFT"), "C5 AD-MOR - AD-MOR[gshift]": ("MOR", "gsh")}


def sel(k, seed=None):
    a, r = ARMS[k]
    d = E[(E.arm == a) & (E.readout == r)]
    if seed is not None and r != "-":
        d = d[d.seed == seed]
    return d.groupby("base")[M].mean()


def diff(c, seed=None):
    a, b = CONTR[c]
    return (sel(a, seed) - sel(b, seed)).dropna()


def pboot(x, B, seed):
    x = np.asarray(x)
    m = x[np.random.default_rng(seed).integers(0, len(x), size=(B, len(x)))].mean(1)
    return float(np.quantile(m, .025)), float(np.quantile(m, .975))


# --- (1) bootstrap B / RNG sensitivity (plus P1's own crc32 seeds and a 2,000,000-draw limit)
rows = []
for c in CONTR:
    x = diff(c).to_numpy()
    p1seed = 202612400000 + 2 * (zlib.crc32(f"E2-BURST|{c}|{M}".encode()) % 10_000_000)
    for B in (4000, 40000):
        los = []
        for rs in (1, 2, 3, 4, 5):
            lo, hi = pboot(x, B, 20261200 + rs)
            los.append(lo)
            rows.append(dict(contrast=c, B=B, rng_seed=20261200 + rs, mean=x.mean(), lo=lo, hi=hi))
        lo, hi = pboot(x, B, p1seed if B == 4000 else p1seed + 1)
        rows.append(dict(contrast=c, B=B, rng_seed=p1seed if B == 4000 else p1seed + 1, mean=x.mean(), lo=lo, hi=hi, note="P1 analyze_pilot_v2 seed"))
    # near-exact limit: chunked 2M draws
    ms = np.concatenate([x[np.random.default_rng(777 + i).integers(0, len(x), size=(100000, len(x)))].mean(1) for i in range(20)])
    rows.append(dict(contrast=c, B=2_000_000, rng_seed=777, mean=x.mean(), lo=float(np.quantile(ms, .025)), hi=float(np.quantile(ms, .975)), note="limit"))
BS = pd.DataFrame(rows)
BS["note"] = BS["note"].fillna("")
BS.to_csv(C.OUT / "burst_bootstrap_sensitivity.csv", index=False)

# --- (2) exact / alternative tests (n=12): exact sign-flip permutation, t interval, Wilcoxon
ex = []
for c in CONTR:
    x = diff(c).to_numpy()
    n = len(x)
    signs = np.array(list(itertools.product([-1, 1], repeat=n)))
    perm = (signs * x).mean(1)
    p_two = float((np.abs(perm) >= abs(x.mean()) - 1e-15).mean())
    t = stats.ttest_1samp(x, 0)
    se = x.std(ddof=1) / np.sqrt(n)
    tc = stats.t.ppf(.975, n - 1)
    w = stats.wilcoxon(x)
    ex.append(dict(contrast=c, n=n, mean=x.mean(), n_pos=int((x > 0).sum()), t_lo=x.mean() - tc * se, t_hi=x.mean() + tc * se,
                   t_p=float(t.pvalue), signflip_p_exact=p_two, wilcoxon_p=float(w.pvalue)))
pd.DataFrame(ex).to_csv(C.OUT / "burst_exact_tests.csv", index=False)

# --- (3) per-training-seed contrasts with CIs (+ base x seed cluster bootstrap on the seed-mean contrast)
ps = []
for c in ("C3 AD-MOR - AD-NONE", "h1 AD-MOR - RK(LMP+GO_STFT)", "C1 AD-MOR - BASE_LMP"):
    for seed in ("0", "1", "2"):
        x = diff(c, seed).to_numpy()
        los = [pboot(x, 40000, 20261200 + r)[0] for r in range(1, 6)]
        his = [pboot(x, 40000, 20261200 + r)[1] for r in range(1, 6)]
        ps.append(dict(contrast=c, seed=seed, mean=x.mean(), lo_min=min(los), lo_max=max(los), hi_min=min(his), hi_max=max(his), n_pos=int((x > 0).sum()), n=len(x)))
    # cluster bootstrap: resample bases AND training seeds (3, with replacement, shared across arms); percentile
    a, b = CONTR[c]
    mat = np.stack([(sel(a, s) - sel(b, s)).dropna().to_numpy() for s in ("0", "1", "2")], 1)      # [12 bases, 3 seeds]
    rng = np.random.default_rng(20261299)
    bi = rng.integers(0, mat.shape[0], size=(40000, mat.shape[0]))
    si = rng.integers(0, 3, size=(40000, 3))
    vals = np.array([mat[bi[i]][:, si[i]].mean() for i in range(40000)])
    ps.append(dict(contrast=c, seed="base+seed cluster bootstrap", mean=mat.mean(), lo_min=float(np.quantile(vals, .025)), lo_max=float(np.quantile(vals, .025)),
                   hi_min=float(np.quantile(vals, .975)), hi_max=float(np.quantile(vals, .975)), n_pos=np.nan, n=12))
pd.DataFrame(ps).to_csv(C.OUT / "burst_per_seed.csv", index=False)

# --- (4) leave-one-base-out influence + per-base diffs
lo_rows, pb = [], []
for c in ("C3 AD-MOR - AD-NONE", "h1 AD-MOR - RK(LMP+GO_STFT)"):
    d = diff(c)
    for b, v in d.items():
        pb.append(dict(contrast=c, base=b, diff=v))
    for b in d.index:
        x = d.drop(b).to_numpy()
        los = [pboot(x, 40000, 20261200 + r)[0] for r in range(1, 6)]
        lo_rows.append(dict(contrast=c, left_out=b, diff_left_out=float(d[b]), mean_without=x.mean(), lo_min=min(los), lo_max=max(los),
                            hi=pboot(x, 40000, 20261201)[1]))
LOO = pd.DataFrame(lo_rows)
LOO.to_csv(C.OUT / "burst_loo.csv", index=False)
pd.DataFrame(pb).to_csv(C.OUT / "burst_per_base.csv", index=False)
print(BS.groupby(["contrast", "B"]).lo.agg(["min", "max"]))
print(pd.DataFrame(ex).round(4).to_string())
print(pd.DataFrame(ps).round(4).to_string())
print(LOO.round(4).to_string())
print(pd.DataFrame(pb).pivot(index="base", columns="contrast", values="diff").round(4))
