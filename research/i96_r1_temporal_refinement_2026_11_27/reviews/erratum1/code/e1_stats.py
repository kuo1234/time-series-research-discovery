"""Shared paired statistics for Erratum 1 (pure numpy/pandas + the vendored #94 bootstrap).

DEV  : unit = base.  Two arms are paired at the ROW level first ((base, cond) rows where both values are finite), then the
       per-base mean of the differences is bootstrapped with i94_eval.paired_bootstrap (B=2000, seed 202612990001), i.e.
       both arms always use the identical condition set.
Real : unit = series, within benchmark; percentile bootstrap identical to eval_real.boot (B=4000, seed 202612990096).
       MACRO = mean of the three benchmark mean differences; its CI resamples series within each benchmark independently
       (stratified, same B/seed).
Column names: frac_boot_gt0 = share of bootstrap means > 0 (NOT a win rate); frac_units_gt0 = share of bases/series with a
positive paired difference; n = number of paired units."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
for cand in (HERE.parents[2] / "code" / "vendor_i94", Path.home() / "i96_r1" / "code_v5" / "vendor_i94"):
    if (cand / "i94_eval.py").exists():
        sys.path.insert(0, str(cand))
        break
import i94_eval as ev  # noqa: E402

REAL_B, REAL_SEED = 4000, 202612990096


def dev_pair(df, a, b, metric, mask=None):
    d = df if mask is None else df[mask]
    x = d[d.arm == a].set_index(["base", "cond"])[metric].astype(float)
    y = d[d.arm == b].set_index(["base", "cond"])[metric].astype(float)
    j = pd.concat([x.rename("a"), y.rename("b")], axis=1, join="inner")
    j = j[np.isfinite(j.a) & np.isfinite(j.b)]
    if j.empty:
        return {"mean": np.nan, "lo": np.nan, "hi": np.nan, "n": 0, "frac_boot_gt0": np.nan, "frac_units_gt0": np.nan,
                "n_rows": 0, "level_a": np.nan, "level_b": np.nan}
    pb = j.groupby(level="base").mean()
    r = ev.paired_bootstrap(pb.a.to_dict(), pb.b.to_dict())
    diff = pb.a - pb.b
    return {"mean": r["mean"], "lo": r["lo"], "hi": r["hi"], "n": r["n_bases"], "frac_boot_gt0": r["frac_gt0"],
            "frac_units_gt0": float((diff > 0).mean()), "n_rows": len(j), "level_a": float(pb.a.mean()),
            "level_b": float(pb.b.mean())}


def _boot_means(d, rng, B):
    return d[rng.integers(0, len(d), (B, len(d)))].mean(1)


def real_pair(df, a, b, metric, bench):
    p = df[df.bench == bench].pivot(index="series", columns="arm", values=metric)
    if a not in p or b not in p:
        return {"mean": np.nan, "lo": np.nan, "hi": np.nan, "n": 0, "frac_boot_gt0": np.nan, "frac_units_gt0": np.nan}
    j = p[[a, b]].dropna()
    d = (j[a] - j[b]).to_numpy(float)
    if len(d) == 0:
        return {"mean": np.nan, "lo": np.nan, "hi": np.nan, "n": 0, "frac_boot_gt0": np.nan, "frac_units_gt0": np.nan}
    m = _boot_means(d, np.random.default_rng(REAL_SEED), REAL_B)
    return {"mean": float(d.mean()), "lo": float(np.quantile(m, 0.025)), "hi": float(np.quantile(m, 0.975)), "n": len(d),
            "frac_boot_gt0": float((m > 0).mean()), "frac_units_gt0": float((d > 0).mean()),
            "level_a": float(j[a].mean()), "level_b": float(j[b].mean())}


def real_macro(df, a, b, metric, benches=("A3", "A4", "NAB")):
    rng = np.random.default_rng(REAL_SEED)
    pts, boots, ns, levels, wins = [], [], [], [], []
    for bench in benches:
        p = df[df.bench == bench].pivot(index="series", columns="arm", values=metric)
        if a not in p or b not in p:
            return {"mean": np.nan, "lo": np.nan, "hi": np.nan, "n": 0, "frac_boot_gt0": np.nan}
        j = p[[a, b]].dropna()
        d = (j[a] - j[b]).to_numpy(float)
        if len(d) == 0:
            return {"mean": np.nan, "lo": np.nan, "hi": np.nan, "n": 0, "frac_boot_gt0": np.nan}
        pts.append(d.mean())
        boots.append(_boot_means(d, rng, REAL_B))
        ns.append(len(d))
        levels.append((j[a].mean(), j[b].mean()))
        wins.append(int((d > 0).sum()))
    m = np.mean(boots, axis=0)
    return {"mean": float(np.mean(pts)), "lo": float(np.quantile(m, 0.025)), "hi": float(np.quantile(m, 0.975)),
            "n": int(sum(ns)), "frac_boot_gt0": float((m > 0).mean()),
            "frac_units_gt0": sum(wins) / sum(ns), "level_a": np.mean(levels, axis=0)[0],
            "level_b": np.mean(levels, axis=0)[1]}


def fmt(r, nd=4):
    if not np.isfinite(r.get("mean", np.nan)):
        return "–"
    return f"{r['mean']:+.{nd}f} [{r['lo']:+.{nd}f}, {r['hi']:+.{nd}f}]"


def md(df, floatfmt=".4f"):
    cols = [str(c) for c in df.columns]
    f = lambda v: format(v, floatfmt) if isinstance(v, (float, np.floating)) else str(v)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(f(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)
