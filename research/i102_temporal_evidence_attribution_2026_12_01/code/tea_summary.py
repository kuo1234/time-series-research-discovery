"""tea_summary.py -- base-level aggregation of rows.csv.gz: mean over conditions within base, then across bases;
n positive / n negative bases and a 2,000-draw base bootstrap interval (n = 6 bases: descriptive only).

usage: python tea_summary.py <rows.csv.gz> <out_dir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BOOT, SEED = 2000, 202612010102


def boot_ci(x, rng):
    x = np.asarray(x, float)
    if len(x) < 2:
        return np.nan, np.nan
    m = rng.choice(x, size=(BOOT, len(x)), replace=True).mean(1)
    return np.quantile(m, [0.025, 0.975])


def summarise(df, by):
    rng = np.random.default_rng(SEED)
    per_base = df.groupby(by + ["base"], dropna=False)["value"].mean().reset_index()
    out = []
    for key, g in per_base.groupby(by, dropna=False):
        lo, hi = boot_ci(g.value, rng)
        out.append(dict(zip(by, key if isinstance(key, tuple) else (key,)), mean=g.value.mean(), lo=lo, hi=hi,
                        n_pos=int((g.value > 0).sum()), n_neg=int((g.value < 0).sum()), n_base=len(g)))
    return pd.DataFrame(out)


def main():
    rows, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(rows)
    summarise(df, ["arm", "analysis", "quantity", "region"]).to_csv(out / "summary_all.csv", index=False)
    summarise(df, ["arm", "analysis", "quantity", "region", "kind", "strong"]).to_csv(out / "summary_by_type.csv",
                                                                                     index=False)
    summarise(df[df.kind == "WS"], ["arm", "analysis", "quantity", "region", "pos"]).to_csv(out / "summary_ws_pos.csv",
                                                                                           index=False)


if __name__ == "__main__":
    main()
