"""I96 P1 erratum 2: build the summary tables from committed CSVs (no scores, no encoder).

Inputs (relative to the study dir): reviews/p1/results/{gap_by_base,gap_by_condition,eval_conditions}.csv[.gz] and
reviews/erratum2/results/{own_kappa.csv, e2_matched_far_conditions.csv.gz} (the latter two from e2_replay.py on kuo).
Outputs in reviews/erratum2/results/:
  gap_within_series.csv     event minus same-series halo/background projected gap (base means; 6 bases)
  gap_shift_vs_N0.csv       background projected gap minus aligned N0, by condition kind
  kappa_gap_corr.csv        Spearman(kappa, background gap minus N0) over S/WS conditions, overall and by strong type
  insample_far.csv          LOBO-threshold far_point@0.01 on non-event points of W/S/WS series, per arm
  e2_matched_far_paired.csv paired base-level contrasts at a per-series matched 1% non-event FAR (descriptive)
Bootstrap: 2,000 resamples of the six base deltas, numpy default_rng(20261130).
Usage: python reviews/erratum2/code/e2_tables.py   (run from the study dir)
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

P1 = Path("reviews/p1/results")
E2 = Path("reviews/erratum2/results")
SEED = 20261130


def boot(d, rng, n=2000):
    d = np.asarray(d, float)
    m = [rng.choice(d, len(d)).mean() for _ in range(n)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def gap_tables():
    g = pd.read_csv(P1 / "gap_by_base.csv")
    q = g[g.gap == "projected"]
    obs = q[q.comparison == "observed"].pivot_table(index=["kind", "region"], columns="base", values="mean")
    rows = []
    for kind, ev, ref in [("WS", "weak", "weak_halo"), ("WS", "weak", "background"), ("WS", "strong", "strong_halo"),
                          ("WS", "strong", "background"), ("S", "strong", "strong_halo"), ("S", "strong", "background"),
                          ("W", "weak", "weak_halo"), ("W", "weak", "background")]:
        d = obs.loc[(kind, ev)] - obs.loc[(kind, ref)]
        rows.append(dict(kind=kind, event=ev, reference=ref, mean=d.mean(), min=d.min(), max=d.max(),
                         n_bases_gt0=int((d > 0).sum()), n_bases=len(d)))
    pd.DataFrame(rows).to_csv(E2 / "gap_within_series.csv", index=False)
    sh = q[(q.comparison == "minus_aligned_N0") & (q.region == "background")].pivot_table(
        index="kind", columns="base", values="mean")
    out = pd.DataFrame(dict(mean=sh.mean(1), min=sh.min(1), max=sh.max(1), n_bases_lt0=(sh < 0).sum(1)))
    out.to_csv(E2 / "gap_shift_vs_N0.csv")


def kappa_corr():
    gc = pd.read_csv(P1 / "gap_by_condition.csv")
    kp = pd.read_csv(E2 / "own_kappa.csv")
    bg = gc[(gc.gap == "projected") & (gc.comparison == "minus_aligned_N0") & (gc.region == "background")]
    m = bg[["base", "condition", "mean"]].merge(kp, left_on=["base", "condition"], right_on=["base", "cond"])
    m = m[m.kind_c.isin(["S", "WS"])].copy()
    m["strong"] = m.condition.str.split("|").str[-2]
    rows = []
    subsets = [("S+WS", m), ("S", m[m.kind_c == "S"]), ("WS", m[m.kind_c == "WS"])]
    subsets += [(f"S+WS {s}", x) for s, x in m.groupby("strong")]
    for name, x in subsets:
        x = x.copy()
        x["rk"], x["rg"] = x.groupby("base").kappa.rank(), x.groupby("base")["mean"].rank()
        rows.append(dict(subset=name, n_conditions=len(x), kappa_mean=x.kappa.mean(),
                         bg_gap_minus_N0_mean=x["mean"].mean(), spearman=spearmanr(x.kappa, x["mean"]).statistic,
                         spearman_within_base_rank=spearmanr(x.rk, x.rg).statistic))
    pd.DataFrame(rows).to_csv(E2 / "kappa_gap_corr.csv", index=False)


def insample_far():
    c = pd.read_csv(P1 / "eval_conditions.csv.gz")
    x = c[c.kind_c.isin(["W", "S", "WS"])]
    t = x.groupby(["kind_c", "arm", "base"])["far_point@0.01"].mean().groupby(["kind_c", "arm"]).mean().unstack(0)
    t.to_csv(E2 / "insample_far.csv")


def matched_far():
    mf = pd.read_csv(E2 / "e2_matched_far_conditions.csv.gz")
    rng = np.random.default_rng(SEED)
    pairs = [("SHARED_TOKEN", "SHARED_VIEW"), ("SHARED_VIEW", "INDEP_VIEW"), ("SHARED_TOKEN", "ZFUSE_P"),
             ("SHARED_TOKEN", "ZFUSE_TINT"), ("INDEP_VIEW", "ZFUSE_P"), ("INDEP_VIEW", "ZFUSE_TINT"),
             ("INDEP_VIEW", "RAWFUSE_TINT"), ("RAWFUSE_TINT", "ZFUSE_TINT"), ("TILE_P", "INDEP_VIEW"),
             ("TILE_P", "SHARED_TOKEN")]
    rows = []
    for kind, metrics in (("WS", ("recall_weak", "cover_weak", "cover_strong", "joint_recall")),
                          ("W", ("recall_weak", "cover_weak")), ("S", ("cover_strong",))):
        for metric in metrics:
            s = mf[mf.kind_c == kind].pivot_table(index=["base", "cond"], columns="arm", values=metric)
            lv = s.groupby(level="base").mean()
            for a, b in pairs:
                d = (lv[a] - lv[b]).to_numpy()
                lo, hi = boot(d, rng)
                rows.append(dict(kind_c=kind, metric=metric, arm_a=a, arm_b=b, level_a=lv[a].mean(),
                                 level_b=lv[b].mean(), mean=d.mean(), lo=lo, hi=hi, n_bases_gt0=int((d > 0).sum()),
                                 n_bases_lt0=int((d < 0).sum())))
    pd.DataFrame(rows).to_csv(E2 / "e2_matched_far_paired.csv", index=False)
    lv = mf.groupby(["kind_c", "arm", "base"])[["recall_weak", "cover_weak", "cover_strong", "joint_recall",
                                                "far_point"]].mean().groupby(["kind_c", "arm"]).mean()
    lv.to_csv(E2 / "e2_matched_far_levels.csv")


if __name__ == "__main__":
    gap_tables()
    kappa_corr()
    insample_far()
    matched_far()
    print("ok")
