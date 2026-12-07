"""E21 evaluation, exactly as frozen in MAIN_LOG ("E21 規則凍結").
tau chosen on DEV-A only (E20 metrics); evaluated on DEV-B (E21 metrics).  Group-level paired bootstrap 10,000."""
import glob
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROTO_DEVB = {"G6d6389bc3b33", "G79bab158ebeb", "G7f61bb3c10e6", "Gc47be4b1840e"}
st = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(HERE / "e21_s*.csv")))]).drop_duplicates("series")
e20 = pd.read_csv(HERE / "e20_all.csv")
A = st[st.split == "DEV-A"].drop(columns=[c for c in st.columns if "|" in c]).merge(
    e20[["series"] + [f"{sp}_{k}|{m}" for sp in ("RAW", "PCW") for k in ("k3", "x30") for m in ("VUS_PR", "AUC_PR")]],
    on="series", how="inner")
B = st[st.split == "DEV-B"].copy()
print("DEV-A", len(A), A.group.nunique(), "| DEV-B", len(B), B.group.nunique())


def gmean(df, col):
    return df.groupby("group")[col].mean().mean()


def route(df, sp, tau, met):
    return np.where(df[f"{sp}_RR"] < tau, df[f"{sp}_k3|{met}"], df[f"{sp}_x30|{met}"])


def choose_tau(df, sp, met="VUS_PR"):
    qs = np.arange(5, 100, 5)
    cands = np.percentile(df[f"{sp}_RR"], qs)
    vals = []
    for t in cands:
        tmp = df[["group"]].copy()
        tmp["r"] = route(df, sp, t, met)
        vals.append(gmean(tmp, "r"))
    vals = np.array(vals)
    best = np.where(vals >= vals.max() - 1e-9)[0]
    i = best[len(best) // 2]
    return cands[i], qs[i], vals, cands


def gboot(df, a, b, n=10000, seed=202712070210):
    g = df.groupby("group")[[a, b]].mean()
    diff = (g[a] - g[b]).values
    bs = np.random.default_rng(seed).choice(diff, (n, len(diff))).mean(1)
    return dict(groups=len(diff), A=g[a].mean(), B=g[b].mean(), diff=diff.mean(), lo=np.percentile(bs, 2.5),
                hi=np.percentile(bs, 97.5), pos=int((diff > 0).sum()), neg=int((diff < 0).sum()))


rows = []
for sp in ("PCW", "RAW"):
    tau, q, vals, cands = choose_tau(A, sp)
    print(f"\n=== {sp} router: tau={tau:.4f} (DEV-A q{q}); DEV-A routed={vals.max():.3f} "
          f"k3={gmean(A, f'{sp}_k3|VUS_PR'):.3f} x30={gmean(A, f'{sp}_x30|VUS_PR'):.3f}")
    print("    DEV-A curve:", " ".join(f"q{qq}:{v:.3f}" for qq, v in zip(range(5, 100, 5), vals)))
    for nm, df in (("DEV-A", A), ("DEV-B", B)):
        for met in ("VUS_PR", "AUC_PR"):
            df = df.copy()
            df[f"ROUTE|{met}"] = route(df, sp, tau, met)
            df[f"ORACLE|{met}"] = df[[f"{sp}_k3|{met}", f"{sp}_x30|{met}"]].max(axis=1)
            for strat, sub in [("ALL", df)] + list(df.groupby("stratum")) + (
                    [("ALL-noPROTO", df[~df.group.isin(PROTO_DEVB)])] if nm == "DEV-B" else []):
                for b in (f"PCW_x30|{met}", f"PCW_k3|{met}", f"RAW_k3|{met}", f"{sp}_x30|{met}", f"{sp}_k3|{met}"):
                    if b in (f"PCW_x30|{met}", f"PCW_k3|{met}") and sp == "RAW" and b.startswith("PCW_k3"):
                        continue
                    r = gboot(sub, f"ROUTE|{met}", b)
                    rows.append(dict(router=sp, split=nm, metric=met, stratum=strat, vs=b, tau=tau, **r))
                orc = gmean(sub, f"ORACLE|{met}")
                ref = gmean(sub, f"{sp}_x30|{met}")
                rt = gmean(sub, f"ROUTE|{met}")
                frac_k3 = float((sub[f"{sp}_RR"] < tau).mean())
                rows.append(dict(router=sp, split=nm, metric=met, stratum=strat, vs="ORACLE_GAP_CLOSED", tau=tau,
                                 A=rt, B=orc, diff=(rt - ref) / (orc - ref) if orc > ref else np.nan, groups=sub.group.nunique(),
                                 pos=frac_k3))
res = pd.DataFrame(rows)
res.to_csv(HERE / "e21_results.csv", index=False)
show = res[(res.metric == "VUS_PR") & (res.vs.isin(["PCW_x30|VUS_PR", "PCW_k3|VUS_PR", "RAW_k3|VUS_PR", "RAW_x30|VUS_PR", "ORACLE_GAP_CLOSED"]))]
for _, r in show.iterrows():
    if r.vs == "ORACLE_GAP_CLOSED":
        print(f"  [{r.router}] {r.split:5s} {r.stratum:12s} routed={r.A:.3f} oracle={r.B:.3f} gap_closed={r['diff']:+.2f} frac_k3={r.pos:.2f}")
    else:
        print(f"  [{r.router}] {r.split:5s} {r.stratum:12s} ROUTE - {r.vs:15s} {r['diff']:+.3f} [{r.lo:+.3f},{r.hi:+.3f}] {r.pos:.0f}/{r.neg:.0f} (g={r.groups})")
for nm, df in (("DEV-A", A), ("DEV-B", B)):
    g = df.groupby("group").agg(RR=("PCW_RR", "mean"), d=("PCW_x30|VUS_PR", "mean"), k=("PCW_k3|VUS_PR", "mean"))
    print(nm, "Spearman(group RR_PCW, PCW_x30-PCW_k3) =", round(g.RR.corr(g.d - g.k, method="spearman"), 3))
