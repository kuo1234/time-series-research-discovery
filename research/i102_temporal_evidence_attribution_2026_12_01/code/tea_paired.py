"""tea_paired.py -- base-paired contrasts for Phase 2 (WS/W/S, legit LOBO operating point and matched-budget oracle).

usage: python tea_paired.py <eval_dir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from tea_summary import boot_ci

PAIRS = (("CWD", "LMP"), ("CWD", "OVL_MIN"), ("CWD", "ZFUSE"), ("CWD", "TILE"), ("CWD", "LMP_DIFF1"),
         ("OVL_MIN", "LMP"), ("ZFUSE", "LMP"), ("TILE", "LMP"), ("LMP_DIFF1", "LMP"))
LEGIT = ("recall_weak@0.01", "cover_strong@0.01", "far_point@0.01", "fa_ep_per_1k@0.01", "ap_weak_local",
         "ap_weak_masked", "ap_strong_masked", "vus_pr_all")


def paired(df, metrics, keys):
    rng = np.random.default_rng(202612010102)
    rows = []
    for (a, b) in PAIRS:
        for key, g in df.groupby(keys):
            pa = g[g.method == a].groupby("base")[metrics].mean()
            pb = g[g.method == b].groupby("base")[metrics].mean()
            for m in metrics:
                d = (pa[m] - pb[m]).dropna()
                if d.empty:
                    continue
                lo, hi = boot_ci(d.values, rng)
                rows.append(dict(contrast=f"{a}-{b}", **dict(zip(keys, key if isinstance(key, tuple) else (key,))),
                                 metric=m, a=pa[m].mean(), b=pb[m].mean(), diff=d.mean(), lo=lo, hi=hi,
                                 n_pos=int((d > 1e-12).sum()), n_neg=int((d < -1e-12).sum())))
    return pd.DataFrame(rows)


def main():
    ed = Path(sys.argv[1])
    ev = pd.read_csv(ed / "eval.csv.gz")
    paired(ev[ev.kind.isin(["W", "S", "WS", "N0", "N1", "BEN_LVL", "BEN_AMP"])], list(LEGIT), ["kind"]).to_csv(
        ed / "paired_legit.csv", index=False)
    b = pd.read_csv(ed / "budget_oracle.csv.gz")
    paired(b, ["hit_weak", "cover_strong"], ["kind", "budget"]).to_csv(ed / "paired_budget.csv", index=False)


if __name__ == "__main__":
    main()
