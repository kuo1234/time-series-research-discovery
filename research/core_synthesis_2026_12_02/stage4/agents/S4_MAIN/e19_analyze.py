"""E19 analysis: recurrence-plot (RP) vs line-plot representation x geometry (raw/PCW) x neighbour statistic (k3/x30).
Group-level paired bootstrap (10,000) per stratum of the E18 list.  Line-plot arms from e18_split_all.csv."""
import glob
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
rp = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(HERE / "e19_rp_s[0-9].csv")))])
ln = pd.read_csv(HERE / "e18_split_all.csv")
ln = ln[["series"] + [c for c in ln.columns if c.split("|")[0] in ("RAW_k3", "RAW_x30", "PCW_k3", "PCW_x30")]]
ln.columns = ["series"] + ["LP_" + c for c in ln.columns[1:]]
d = rp.merge(ln, on="series", how="inner")
for met in ("VUS_PR", "AUC_PR"):
    arms = ["LP_RAW_k3", "LP_RAW_x30", "LP_PCW_k3", "LP_PCW_x30", "RP_RAW_k3", "RP_RAW_x30", "RP_PCW_k3", "RP_PCW_x30"]
    d[f"ORACLE_LPPCWx30_RPPCWk3|{met}"] = d[[f"LP_PCW_x30|{met}", f"RP_PCW_k3|{met}"]].max(1)
    d[f"ORACLE_LPPCWk3_RPPCWk3|{met}"] = d[[f"LP_PCW_k3|{met}", f"RP_PCW_k3|{met}"]].max(1)


def gboot(df, a, b, n=10000, seed=202712070190):
    g = df.groupby("group")[[a, b]].mean()
    diff = (g[a] - g[b]).values
    rng = np.random.default_rng(seed)
    bs = rng.choice(diff, (n, len(diff))).mean(1)
    return dict(groups=len(diff), A=g[a].mean(), B=g[b].mean(), diff=diff.mean(), lo=np.percentile(bs, 2.5),
                hi=np.percentile(bs, 97.5), pos=int((diff > 0).sum()), neg=int((diff < 0).sum()))


pairs = [("RP_RAW_k3", "LP_RAW_k3"), ("RP_PCW_k3", "LP_PCW_k3"), ("RP_PCW_x30", "LP_PCW_x30"),
         ("RP_PCW_k3", "RP_RAW_k3"), ("RP_PCW_x30", "RP_RAW_x30"), ("RP_RAW_x30", "RP_RAW_k3"),
         ("RP_PCW_x30", "RP_PCW_k3"), ("RP_PCW_k3", "LP_PCW_x30"),
         ("ORACLE_LPPCWx30_RPPCWk3", "LP_PCW_x30"), ("ORACLE_LPPCWk3_RPPCWk3", "LP_PCW_k3")]
rows = []
for met in ("VUS_PR", "AUC_PR"):
    for strat, sub in [("ALL", d)] + list(d.groupby("src")):
        means = {a: sub.groupby("group")[f"{a}|{met}"].mean().mean() for a in
                 ["LP_RAW_k3", "LP_RAW_x30", "LP_PCW_k3", "LP_PCW_x30", "RP_RAW_k3", "RP_RAW_x30", "RP_PCW_k3", "RP_PCW_x30"]}
        print(f"\n[{met}] {strat}: n={len(sub)} groups={sub.group.nunique()} " +
              " ".join(f"{k}={v:.3f}" for k, v in means.items()))
        for a, b in pairs:
            r = gboot(sub, f"{a}|{met}", f"{b}|{met}")
            rows.append(dict(metric=met, stratum=strat, a=a, b=b, **r))
            print(f"  {a} - {b}: {r['diff']:+.3f} [{r['lo']:+.3f},{r['hi']:+.3f}] {r['pos']}/{r['neg']}")
pd.DataFrame(rows).to_csv(HERE / "e19_contrasts.csv", index=False)
d.to_csv(HERE / "e19_rp_all.csv", index=False)
