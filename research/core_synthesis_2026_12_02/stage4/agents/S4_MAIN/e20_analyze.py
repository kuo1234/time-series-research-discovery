"""E20 analysis: equal-neighbour-count decomposition of k3 -> x30 (group-level paired bootstrap, 10,000).
count effect   : o30 - k3 (order statistic), x30 - m3 (mean)
aggregation    : m3 - k3 (3 neighbours), x30 - o30 (30% neighbours)
total          : x30 - k3 ; rarity vs none: x30 - xall
geometry x stat: (PCW_a - PCW_b) - (RAW_a - RAW_b)"""
import glob
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(HERE / "e20_s*.csv")))]).drop_duplicates("series")
d.to_csv(HERE / "e20_all.csv", index=False)


def gboot(sub, col_a, col_b, col_c=None, col_d=None, n=10000, seed=202712070200):
    cols = [c for c in (col_a, col_b, col_c, col_d) if c]
    g = sub.groupby("group")[cols].mean()
    diff = (g[col_a] - g[col_b]).values
    if col_c:
        diff = diff - (g[col_c] - g[col_d]).values
    rng = np.random.default_rng(seed)
    bs = rng.choice(diff, (n, len(diff))).mean(1)
    return dict(groups=len(diff), diff=diff.mean(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5),
                pos=int((diff > 0).sum()), neg=int((diff < 0).sum()))


rows = []
for met in ("VUS_PR", "AUC_PR"):
    for strat, sub in [("ALL", d)] + list(d.groupby("stratum")):
        means = {f"{sp}_{k}": sub.groupby("group")[f"{sp}_{k}|{met}"].mean().mean()
                 for sp in ("RAW", "PCW") for k in ("k3", "m3", "o30", "x30", "xall")}
        print(f"\n[{met}] {strat}: n={len(sub)} groups={sub.group.nunique()} " + " ".join(f"{k}={v:.3f}" for k, v in means.items()))
        for sp in ("RAW", "PCW"):
            for name, a, b in (("count|order  o30-k3", "o30", "k3"), ("count|mean   x30-m3", "x30", "m3"),
                               ("aggr|3       m3-k3", "m3", "k3"), ("aggr|30%     x30-o30", "x30", "o30"),
                               ("total        x30-k3", "x30", "k3"), ("rarity       x30-xall", "x30", "xall")):
                r = gboot(sub, f"{sp}_{a}|{met}", f"{sp}_{b}|{met}")
                rows.append(dict(metric=met, stratum=strat, space=sp, contrast=name, **r))
                print(f"  {sp} {name}: {r['diff']:+.3f} [{r['lo']:+.3f},{r['hi']:+.3f}] {r['pos']}/{r['neg']}")
        for name, a, b in (("PCWxstat total  (x30-k3)", "x30", "k3"), ("PCWxstat count|order (o30-k3)", "o30", "k3"),
                           ("PCWxstat aggr|3 (m3-k3)", "m3", "k3"), ("PCWxstat count|mean (x30-m3)", "x30", "m3")):
            r = gboot(sub, f"PCW_{a}|{met}", f"PCW_{b}|{met}", f"RAW_{a}|{met}", f"RAW_{b}|{met}")
            rows.append(dict(metric=met, stratum=strat, space="PCW-RAW", contrast=name, **r))
            print(f"  {name}: {r['diff']:+.3f} [{r['lo']:+.3f},{r['hi']:+.3f}] {r['pos']}/{r['neg']}")
pd.DataFrame(rows).to_csv(HERE / "e20_contrasts.csv", index=False)
