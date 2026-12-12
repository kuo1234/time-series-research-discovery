"""Main-model analysis of the S4_BENCH full run (official harness outputs).

Inputs : stage4/results/bench_v1/per_series_metrics.csv.gz  (long: series_id, dataset, family, method, metric, value, scope)
         stage4/data_manifests/dev_split_v1.csv              (series_id, dataset, group_id, group_family, split)
Cohorts (no double counting of the 238 UCR series that exist in both archives):
  UCR    : UCR-Archive-2021 (250)            statistic unit = group_id (49 source groups)
  TSBNU  : TSB-AD-U excluding the UCR family  statistic unit = group_id
  EVA    : TSB-AD-U official Eva list (350)   descriptive leaderboard view
Usage: python analyze_bench.py [DEV-A|DEV-B|ALL] [metric=VUS-PR] [scope=whole_series]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

S4 = Path(__file__).resolve().parents[2]
RES = S4 / "results/bench_v1"


def load(split="DEV-A", metric="VUS-PR", scope="whole_series"):
    m = pd.read_csv(RES / "per_series_metrics.csv.gz")
    m = m[(m.metric == metric) & (m.scope == scope)].copy()
    m["key"] = m.series_id.astype(str).str.split("::").str[-1].str.replace(r"\.(csv|txt)$", "", regex=True)
    sp = pd.read_csv(S4 / "data_manifests/dev_split_v1.csv")
    sp["key"] = sp.series_id.astype(str).str.replace(r"\.(csv|txt)$", "", regex=True)
    sp["ds"] = sp.dataset.map({"UCR2021": "UCR-Archive-2021", "TSB-AD-U": "TSB-AD-U"}).fillna(sp.dataset)
    m["ds"] = m.dataset
    m = m.merge(sp[["key", "ds", "group_id", "group_family", "split"]], on=["key", "ds"], how="left")
    if split != "ALL":
        m = m[m.split == split]
    w = m.pivot_table(index=["key", "ds", "family", "group_id", "group_family", "split"], columns="method", values="value").reset_index()
    return w


def cohort(w, name):
    if name == "UCR":
        return w[w.ds == "UCR-Archive-2021"]
    if name == "TSBNU":
        return w[(w.ds == "TSB-AD-U") & (~w.family.astype(str).str.upper().str.startswith("UCR"))]
    return w


def group_boot(df, a, b, n=10000, seed=202712060401):
    d = df[["group_id", a, b]].dropna()
    g = d.groupby("group_id")[[a, b]].mean()
    diff = (g[a] - g[b]).values
    if len(diff) == 0:
        return dict(n_groups=0)
    rng = np.random.default_rng(seed)
    bs = np.array([rng.choice(diff, len(diff)).mean() for _ in range(n)])
    return dict(n_series=len(d), n_groups=len(diff), mean_a=g[a].mean(), mean_b=g[b].mean(), diff=diff.mean(),
                lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), pos=int((diff > 0).sum()), neg=int((diff < 0).sum()))


def main():
    split = sys.argv[1] if len(sys.argv) > 1 else "DEV-A"
    metric = sys.argv[2] if len(sys.argv) > 2 else "VUS-PR"
    scope = sys.argv[3] if len(sys.argv) > 3 else "whole_series"
    w = load(split, metric, scope)
    methods = [c for c in w.columns if c not in ("key", "ds", "family", "group_id", "group_family", "split")]
    out = []
    for coh in ("UCR", "TSBNU"):
        c = cohort(w, coh)
        print(f"\n=== {split} {coh} {metric}/{scope}: series={len(c)} groups={c.group_id.nunique()}")
        gm = c.groupby("group_id")[methods].mean().mean().sort_values(ascending=False)
        print(gm.round(3).to_string())
        anchors = [x for x in ("AP_k3_ovl", "FIXED") if x in methods]
        for cand in [x for x in methods if x.startswith("AP_k3_ovl_") or x.startswith("AP_k1_ovl")]:
            for an in anchors:
                r = group_boot(c, cand, an)
                r.update(cohort=coh, a=cand, b=an)
                out.append(r)
        for base in [x for x in methods if x in ("MatrixProfile", "MP", "Sub_PCA", "POLY", "IForest", "KShapeAD", "Sub_KNN",
                                                   "MSDISCORD", "ABJOIN", "NUM_knn1_m4", "DIFF", "lvl")]:
            for cand in [x for x in ("AP_k3_ovl", "AP_k3_ovl_PCW", "AP_k3_ovl_W") if x in methods]:
                r = group_boot(c, cand, base)
                r.update(cohort=coh, a=cand, b=base)
                out.append(r)
    o = pd.DataFrame(out)
    cols = ["cohort", "a", "b", "n_series", "n_groups", "mean_a", "mean_b", "diff", "lo", "hi", "pos", "neg"]
    o = o[[c for c in cols if c in o.columns]]
    print("\n" + o.round(3).to_string())
    o.to_csv(Path(__file__).with_name(f"bench_{split}_{metric}_{scope}.csv".replace("/", "_")), index=False)


if __name__ == "__main__":
    main()
