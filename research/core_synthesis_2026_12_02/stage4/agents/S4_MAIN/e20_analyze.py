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
d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(HERE / "e20_s*.csv")))])
# fail-closed (S4_REVIEW R3 §1.9/§2.2): exactly the 289 list entries, no conflicting duplicates, all arms finite
L = pd.read_csv(HERE / "e20_list.csv").set_index("name")
ARMS = [f"{sp}_{k}|{m}" for sp in ("RAW", "PCW") for k in ("k3", "m3", "o30", "x30", "xall") for m in ("VUS_PR", "AUC_PR")]
dup = d[d.series.duplicated(keep=False)]
conflict = dup.groupby("series")[ARMS].nunique().gt(1).any(axis=1)
problems = [f"conflicting_duplicate:{s}" for s in conflict[conflict].index]
d = d.drop_duplicates("series")
problems += [f"missing:{s}" for s in sorted(set(L.index) - set(d.series))]
problems += [f"unexpected:{s}" for s in sorted(set(d.series) - set(L.index))]
problems += [f"group:{s}" for s, g in zip(d.series, d.group) if s in L.index and L.loc[s, "group"] != g]
problems += [f"nonfinite:{s}" for s in d.series[~np.isfinite(d[ARMS].values).all(1)]]
if problems:
    raise SystemExit(f"E20 FAIL-CLOSED: {len(problems)} problems, first {problems[:5]}")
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
        for sp in ("RAW", "PCW"):        # count x aggregation interaction I = (x30-o30)-(m3-k3) = (x30-m3)-(o30-k3)
            r = gboot(sub, f"{sp}_x30|{met}", f"{sp}_o30|{met}", f"{sp}_m3|{met}", f"{sp}_k3|{met}")
            rows.append(dict(metric=met, stratum=strat, space=sp, contrast="countXaggr I", **r))
            print(f"  {sp} countXaggr I=(x30-o30)-(m3-k3): {r['diff']:+.3f} [{r['lo']:+.3f},{r['hi']:+.3f}] {r['pos']}/{r['neg']}")
        g3 = sub.groupby("group")[[f"{sp}_{k}|{met}" for sp in ("RAW", "PCW") for k in ("k3", "m3", "o30", "x30")]].mean()
        I = {sp: (g3[f"{sp}_x30|{met}"] - g3[f"{sp}_o30|{met}"]) - (g3[f"{sp}_m3|{met}"] - g3[f"{sp}_k3|{met}"]) for sp in ("RAW", "PCW")}
        dd = (I["PCW"] - I["RAW"]).values
        bs = np.random.default_rng(202712070201).choice(dd, (10000, len(dd))).mean(1)
        r = dict(groups=len(dd), diff=dd.mean(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), pos=int((dd > 0).sum()), neg=int((dd < 0).sum()))
        rows.append(dict(metric=met, stratum=strat, space="PCW-RAW", contrast="geomXcountXaggr", **r))
        print(f"  geom x count x aggr (I_PCW - I_RAW): {r['diff']:+.3f} [{r['lo']:+.3f},{r['hi']:+.3f}] {r['pos']}/{r['neg']}")
        for name, a, b in (("PCWxstat total  (x30-k3)", "x30", "k3"), ("PCWxstat count|order (o30-k3)", "o30", "k3"),
                           ("PCWxstat aggr|3 (m3-k3)", "m3", "k3"), ("PCWxstat count|mean (x30-m3)", "x30", "m3")):
            r = gboot(sub, f"PCW_{a}|{met}", f"PCW_{b}|{met}", f"RAW_{a}|{met}", f"RAW_{b}|{met}")
            rows.append(dict(metric=met, stratum=strat, space="PCW-RAW", contrast=name, **r))
            print(f"  {name}: {r['diff']:+.3f} [{r['lo']:+.3f},{r['hi']:+.3f}] {r['pos']}/{r['neg']}")
pd.DataFrame(rows).to_csv(HERE / "e20_contrasts.csv", index=False)
