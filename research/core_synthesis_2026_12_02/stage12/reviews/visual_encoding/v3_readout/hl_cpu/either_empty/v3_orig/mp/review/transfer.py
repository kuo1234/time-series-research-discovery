"""Follow up dual-view gains with symmetric controls and frozen peaks."""

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtri

from explore import GROUPS, load, scopes_for, signals, z
from verify import ALPHAS, trial


def sources(v):
    n = len(v["A"]) // 100
    f = {
        k: trial.ew(v[k], n)
        for k in ("A", "B", "D", "B00", "D000", "overview_P", "local_P")
    }
    sym = {k: (x + trial.ew(v[k][::-1], n)[::-1]) / 2 for k, x in f.items()}
    for s, suffix in [(f, ""), (sym, "_both")]:
        for k in ["A", "B", "D", "B00", "D000"]:
            yield k + suffix, s[k]
        for x, y in [
            ("A", "B"),
            ("A", "D"),
            ("B", "D"),
            ("A", "B00"),
            ("A", "D000"),
            ("A", "overview_P"),
        ]:
            yield x + "+" + y + suffix, z(s[x]) + z(s[y])


def compare(t):
    rows = []
    for name, subset in t.groupby("scope"):
        if name == "pilot":
            continue
        tab = subset.pivot(index="source", columns="arm", values="F1max")
        n = len(tab)
        ix = np.asarray(list(itertools.product(range(n), repeat=n)))
        for ref in ["A", "A_both"]:
            for k, d in tab.subtract(tab[ref], axis=0).items():
                v = d.to_numpy()
                loo = (v.sum() - v) / (n - 1)
                low, high = np.quantile(v[ix].mean(1), [0.025, 0.975])
                rows.append(
                    [
                        name,
                        k,
                        ref,
                        v.mean(),
                        low,
                        high,
                        (v > 0).sum(),
                        (v == 0).sum(),
                        (v < 0).sum(),
                        loo.min(),
                        loo.max(),
                    ]
                )
    return pd.DataFrame(
        rows,
        columns=[
            "scope",
            "arm",
            "ref",
            "delta",
            "low",
            "high",
            "win",
            "tie",
            "loss",
            "drop_min",
            "drop_max",
        ],
    )


def run(args):
    rows, marks = [], []
    args.out.mkdir(parents=True, exist_ok=False)
    for m, y, v in load(args):
        src = m["source"]
        names = scopes_for(args.mode, src)
        truth = trial.intervals(y)
        w = truth[:, 1] - truth[:, 0]
        flags = [w == 1, (w > 1) & (w <= 60), w > 60]
        p = signals(v)
        locators = [
            "A",
            "B",
            "D",
            "local_P",
            "overview_P",
            "C",
            "D000",
            "LG_rank",
            "LG",
            "LGM_0",
            "GM_0",
        ]
        for arm, s in sources(v):
            for alpha in ALPHAS:
                mask = s > s.mean() + ndtri(1 - alpha) * s.std()
                bounds = trial.intervals(mask)
                (tp, fp, fn), hit = trial.count(bounds, truth)
                for scope in names:
                    rows.append(
                        [
                            scope,
                            src,
                            arm,
                            alpha,
                            tp,
                            fp,
                            fn,
                            int(mask[~y.astype(bool)].sum()),
                            fp if not len(w) else 0,
                            int(not len(w) and fp > 0),
                        ]
                    )
                if alpha == 0.01:
                    continue
                hits = {
                    k: trial.marked(trial.peaks(p[k], bounds), truth) for k in locators
                }
                l, g, mm, m0 = [hits[k] for k in ["local_P", "overview_P", "D", "D000"]]

                def unique(a, b, c):
                    return a & ~b & ~c

                masks = [
                    hit,
                    *hits.values(),
                    unique(l, g, m0),
                    unique(g, l, m0),
                    unique(m0, l, g),
                    m0 | l | g,
                    m0 & ~mm,
                    mm & ~m0,
                ]
                for label, group in zip(GROUPS, flags, strict=True):
                    val = [int((h & group).sum()) for h in masks]
                    for scope in names:
                        marks.append([scope, arm, alpha, label, int(group.sum()), *val])
    d = pd.DataFrame(
        rows,
        columns=[
            "scope",
            "source",
            "arm",
            "alpha",
            "TP",
            "FP",
            "FN",
            "outside",
            "normal_fp",
            "normal_alerted",
        ],
    )
    keys = ["scope", "source", "arm"]
    t = trial.score(d.groupby(keys + ["alpha"], as_index=False).sum())
    best = t.groupby(keys).F1.max().rename("F1max")
    a = t.groupby(["scope", "arm", "alpha"])
    summary = (
        a[list(d.columns[4:])]
        .sum()
        .join(a.F1.mean())
        .join(best.groupby(["scope", "arm"]).mean(), on=["scope", "arm"])
    )
    trial.save(summary.reset_index(), args.out / "detectors.csv")
    trial.save(best.reset_index(), args.out / "sources.csv")
    trial.save(compare(best.reset_index()), args.out / "contrasts.csv")
    d = pd.DataFrame(
        marks,
        columns=["scope", "detector", "alpha", "length", "events", "covered"]
        + locators
        + ["L_only", "G_only", "M0_only", "union_M0", "M0_gain_M", "M0_lost_M"],
    )
    trial.save(
        d.groupby(list(d.columns[:4]), as_index=False).sum(), args.out / "markers.csv"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["synthetic", "real"])
    for k in ["vectors", "out"]:
        parser.add_argument(k, type=Path)
    for k in ["data", "archive"]:
        parser.add_argument("--" + k, type=Path)
    run(parser.parse_args())
