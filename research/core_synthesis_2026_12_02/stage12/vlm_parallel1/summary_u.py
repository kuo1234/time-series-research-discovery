"""Aggregate sealed, anonymous U results. Positive paired differences favor FULL."""
import json
from functools import lru_cache

import numpy as np
import pandas as pd

import score_u as U


@lru_cache(None)
def draws(n):
    indices = np.random.Generator(np.random.PCG64(4218402)).integers(0, n, (10000, n))
    return np.array([np.bincount(row, minlength=n) for row in indices])


def pair(a, b, c, d, sign=1):
    """Rebuild each ratio of sums for every source draw and omission."""
    g = pd.concat([a, b, c, d], axis=1).sort_index()
    assert g.notna().all().all() and g.index.is_unique
    x = g.to_numpy(float)
    def delta(total):
        l, m, r, n = total.T
        with np.errstate(divide="ignore", invalid="ignore"):
            return sign * (l/m-r/n)
    total = x.sum(0)
    bs = delta(draws(len(x)) @ x)
    drop = delta(total-x)
    valid = int(np.isfinite(bs).sum())
    ok = valid == len(bs) and np.isfinite(drop).all() and np.isfinite(delta(total))
    lo, hi = np.quantile(bs, [.025, .975]) if ok else (np.nan, np.nan)
    status = "INSUFFICIENT" if not ok else "GAIN" if min(lo, drop.min(), delta(total)) > 0 else "NO_STABLE_GAIN"
    with np.errstate(divide="ignore", invalid="ignore"):
        result = dict(left=total[0]/total[1], right=total[2]/total[3], delta=delta(total),
                      lo=lo, hi=hi, valid=valid, drop_min=drop.min(), drop_max=drop.max(),
                      sources=len(x), status=status, direction=sign)
    return result, dict(zip(g.index, drop))


def f1(t):
    fixed = t[t.alpha.isin(["0.1", "0.01", "0.001"])]
    g = fixed.groupby(["source", "alpha"]).sum(numeric_only=True)
    denom = dict(author=2*g.TP+g.FP+g.FN, match=g.boxes+g.events)
    out = pd.DataFrame(index=g.index.get_level_values("source").unique())
    for k, tp in [("author", g.TP), ("match", g.match)]:
        values = (2*tp/denom[k]).fillna(0).unstack().sort_index(axis=1, ascending=False)
        out[k+"_max"] = values.max(axis=1)
        out[k+"_alpha"] = values.idxmax(axis=1)
        out[k+"_ties"] = values.apply(lambda v: "|".join(v.index[v == v.max()]), axis=1)
        for col in values:
            out[k+"_"+col] = values[col]
            out[k+"_zero_"+col] = denom[k].unstack()[col].eq(0)
    return out


def collapse(t):
    """Keep the 20 repetitions in the sealed files. Compare their mean per key."""
    t = t.copy()
    t.loc[t.arm.str.startswith("PERM"), "arm"] = "PERM"
    keys = ["source", "key", "smooth", "arm"] + (["alpha"] if "alpha" in t else [])
    g = t.groupby(keys)
    size = g.size()
    assert (size == np.where(size.index.get_level_values("arm") == "PERM", 20, 1)).all()
    return g.mean(numeric_only=True).reset_index()


def summarize(files, alarms, out):
    paired, leave, summary, f1_rows, sources = [], [], [], [], []
    for panel, size in (("U350", 350), ("U279", 279)):
        def select(t):
            part = t if panel == "U350" else t[t.u279]
            assert part.key.nunique() == size and part.source.nunique() == (23 if size == 350 else 21)
            return collapse(part)
        files_p, alarms_p = select(files), select(alarms)
        for smooth in U.SMOOTH:
            def report(t, metric, top, bottom, sign=1, alpha="", controls=False):
                values = t.assign(num=top, den=bottom).groupby(["source", "arm"])[["num", "den"]].sum()
                meta = dict(panel=panel, smooth=smooth, metric=metric, alpha=alpha)
                arms = {k: v.droplevel("arm") for k, v in values.groupby(level="arm")}
                for arm, v in arms.items():
                    summary.append(dict(meta, arm=arm, numerator=v.num.sum(), denominator=v.den.sum(),
                                        value=v.num.sum()/v.den.sum() if v.den.sum() else np.nan))
                    for src, num, den in v.itertuples():
                        sources.append(dict(meta, arm=arm, source=src, numerator=num, denominator=den))
                a = arms["FULL"]
                for ref in (["M2", "N0", "NUM", "SCORE", "PERM"] if controls else ["M2", "N0"]):
                    b = arms[ref]
                    result, drops = pair(a.num, a.den, b.num, b.den, sign)
                    key = dict(meta, candidate="FULL", reference=ref)
                    paired.append(dict(key, **result))
                    leave.extend(dict(key, omitted=s, delta=v) for s, v in drops.items())

            f = files_p[files_p.smooth == smooth]
            for metric in ("vus", "ap", "VUS-ROC", "AUC-ROC"):
                report(f, metric, f[metric], 1, controls=True)
            a = alarms_p[alarms_p.smooth == smooth]
            f1s = pd.concat([f1(t).assign(arm=k) for k, t in a.groupby("arm")]).reset_index()
            f1_rows.append(f1s.assign(smooth=smooth, panel=panel))
            for method in ("author", "match"):
                for col in ("max", "0.1"):
                    name = method+"_"+col
                    report(f1s, name, f1s[name], 1)
            for alpha, t in a.groupby("alpha"):
                for metric, num, den, sign in [
                    ("empty_per_10k", 10000*t.FP, t["T"], -1), ("normal_fpr", t.outside, t.normal, -1),
                    ("miss_rate", t.FN, t.events, -1), ("all_miss", t.all_miss, 1, -1),
                    ("long_split", t.long_split, t.long_N, -1), ("multi", t.multi_P, t.events, 1),
                    ("height", t.height_P, t.events, 1), ("pair", t.pair_P, t.pair_N, 1),
                    ("single", t.single_P, t.single_N, 1), ("short_C", t.short_C, t.short_N, 1),
                    ("short_P", t.short_P, t.short_N, 1), ("long_C", t.long_C, t.long_N, 1),
                    ("long_P", t.long_P, t.long_N, 1)]:
                    report(t, metric, num, den, sign, alpha)
    for name, rows in [("paired", paired), ("leave_one", leave), ("summary", summary), ("source", sources)]:
        pd.DataFrame(rows).to_csv(out / f"{name}.csv", index=False)
    pd.concat(f1_rows).to_csv(out / "f1_by_source.csv", index=False)


def board(files, out):
    names = U.versus.names()
    t = files[(files.arm == "FULL") & (files.smooth == "NONE")].copy()
    rows = []
    for method, scores in U.versus.board().items():
        v = t.key.map(names).map(scores)
        if v.notna().sum() != 350:
            continue
        for panel, mask in [("U350", t.key.notna()), ("U279", t.u279)]:
            diff = (t.vus-v)[mask]
            rows.append(dict(panel=panel, method=method, theirs=v[mask].mean(), FULL=t.vus[mask].mean(),
                             **U.versus.boot(diff, t.source[mask]), wins=int((diff > 0).sum())))
    pd.DataFrame(rows).sort_values(["panel", "theirs"], ascending=False).to_csv(out / "board.csv", index=False)


if __name__ == "__main__":
    receipt = json.loads((U.OUT / "score_seal.json").read_text())
    assert all(U.digest(U.OUT / name) == h for name, h in receipt["files"].items())
    files = pd.read_csv(U.OUT / "files.csv.gz", float_precision="round_trip")
    alarms = pd.read_csv(U.OUT / "alarms.csv.gz", dtype={"alpha": str})
    summarize(files, alarms, U.OUT)
    board(files, U.OUT)
    print("SUMMARY COMPLETE")
