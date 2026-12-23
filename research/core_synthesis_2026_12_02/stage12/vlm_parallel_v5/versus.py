"""Paired per-file VUS-PR of our sealed curves against every per-file result shipped with TSB-AD 2d7471eb (U Eva 350)."""
import csv, os, sys
from pathlib import Path
import numpy as np, pandas as pd

TSB, U = Path(os.environ["TSB_SRC"]), Path(os.environ["U_PREV"])


def boot(d, src, seed=4218402, n=10000):
    """Source-clustered bootstrap of the mean over files, and the smallest mean after leaving one source out (pp)."""
    g = pd.DataFrame(dict(d=100 * np.asarray(d), s=list(src), n=1)).groupby("s").sum().sort_index(); a, c = g.d.to_numpy(), g.n.to_numpy()
    ix = np.random.Generator(np.random.PCG64(seed)).integers(0, len(a), (n, len(a)))
    lo, hi = np.quantile(a[ix].sum(1) / c[ix].sum(1), [.025, .975]); drop = (a.sum() - a) / (c.sum() - c)
    return dict(delta=a.sum() / c.sum(), lo=lo, hi=hi, drop_min=drop.min(), drop_source=g.index[drop.argmin()], files=int(c.sum()), sources=len(a))


def names():
    """Anonymous key -> official file name, from the private roster."""
    r = pd.read_csv(U / "private/roster_private.csv"); col = next(c for c in r.columns if r[c].astype(str).str.endswith(".csv").all())
    return dict(zip(r.key, r[col].map(lambda s: Path(s).name)))


def board():
    out = {}
    for p in sorted((TSB / "benchmark_exp/leaderboard_results").glob("Uni_*.csv")) + [TSB / "benchmark_exp/benchmark_eval_results/uni_mergedTable_VUS-PR.csv"]:
        t = pd.read_csv(p); f = next((c for c in t.columns if t[c].astype(str).str.endswith(".csv").all()), None)
        if f is None: print("no file column", p.name, list(t.columns)[:5]); continue
        t = t.assign(f=t[f].map(lambda s: Path(s).name)).drop_duplicates("f").set_index("f")
        if p.name.startswith("Uni_"):
            if "VUS-PR" in t: out[p.stem[4:]] = t["VUS-PR"]
            elif p.stem[4:] in t: out[p.stem[4:]] = t[p.stem[4:]]
            else: print("no VUS-PR", p.name, list(t.columns)[:8])
        else:
            for c in t.columns:
                if c not in (f, "ts_len", "anomaly_len", "num_anomaly", "avg_anomaly_len", "anomaly_ratio", "point_anomaly", "seq_anomaly") and pd.api.types.is_numeric_dtype(t[c]): out[c] = t[c]
    return out


if __name__ == "__main__":
    h = pd.read_csv(Path.home() / "m2_n0_cpu_v1/out/historical.csv").set_index("key"); nm = names(); h["f"] = h.index.map(nm); B = board(); rows = []
    for m, s in B.items():
        v = h.f.map(s)
        if v.notna().sum() < 350: print("incomplete", m, int(v.notna().sum())); continue
        for sc, ok in (("U350", h.overlap >= 0), ("U279", h.overlap == 0)):
            rows.append(dict(scope=sc, method=m, theirs=v[ok].mean(), M2=h.M2[ok].mean(), **boot((h.M2 - v)[ok], h.source[ok]), wins=int((h.M2 > v)[ok].sum())))
    t = pd.DataFrame(rows).sort_values(["scope", "theirs"], ascending=[False, False]); t.to_csv(Path(os.environ["VWORK"]) / "public/versus_board.csv", index=False)
    print(t.groupby("scope").head(16).round(4).to_string()); print({s: int((x.theirs > x.M2).sum()) for s, x in t.groupby("scope")})
