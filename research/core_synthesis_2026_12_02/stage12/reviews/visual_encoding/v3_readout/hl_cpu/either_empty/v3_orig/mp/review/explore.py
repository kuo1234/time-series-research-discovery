"""Post-hoc score and marker diagnostics. No event labels enter a candidate."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
from scipy.special import ndtri
from scipy.stats import rankdata

import verify as vr
from verify import cohort, ev, lab, sg, trial

from points import marked  # isort: skip

PRIMARY = ["A", "B", "C", "D"]
DIRECT = PRIMARY + [
    "B00",
    "B01",
    "B10",
    "D000",
    "D100",
    "v3_P",
    "align_MS",
    "overview_P",
    "local_P",
    "within000",
    "within111",
]
DETS = ["A", "B", "C", "D", "D000", "B00"]
PAIRS = [
    ("A", "B"),
    ("A", "C"),
    ("A", "D"),
    ("B", "D"),
    ("B", "C"),
    ("B", "overview_P"),
    ("B", "local_P"),
    ("B", "B00"),
    ("D", "C"),
    ("D", "D000"),
    ("A", "overview_P"),
]
GROUPS = ["one", "two60", "long"]


def z(x):
    s = x.std()
    return (x - x.mean()) / s if s > 0 else np.zeros_like(x)


def shift(x, k):
    return x[np.clip(np.arange(len(x)) + k, 0, len(x) - 1)]


def streams(v, grid):
    n = len(v["B"]) // 100
    f = {k: trial.ew(v[k], n) for k in DIRECT}
    for k, y in f.items():
        yield k, y
    for k in ["A", "B", "C", "D", "B00", "D000", "overview_P", "local_P"]:
        yield k + "_both", (f[k] + trial.ew(v[k][::-1], n)[::-1]) / 2
    for k in ["B00", "D000"]:
        for t in [-16, 16]:
            yield f"{k}_advance{t}", trial.ew(shift(v[k], t), n)
    for a, b in PAIRS:
        yield a + "+" + b, z(f[a]) + z(f[b])
    for a, b in [("B", "D"), ("B", "C")]:
        yield a + "&" + b, np.minimum(z(f[a]), z(f[b]))
        yield a + "|" + b, np.maximum(z(f[a]), z(f[b]))
    yield "median_BCD", np.median(np.stack([z(f[k]) for k in ["B", "C", "D"]]), axis=0)
    for k, x in grid.items():
        yield "grid_" + k, trial.ew(x, n)


def signals(v):
    l, g, m = map(z, [v["local_P"], v["overview_P"], v["D"]])
    zero = z(v["D000"])

    def r(x):
        return rankdata(x, method="average") / len(x)

    lr, gr = r(l), r(g)
    fine = z(l - uniform_filter1d(l, 33, mode="nearest"))
    return {
        **{
            k: v[k]
            for k in [
                "A",
                "B",
                "B00",
                "D",
                "D000",
                "local_P",
                "overview_P",
                "C",
                "rot1",
                "rot2",
                "rot3",
            ]
        },
        "LG": l + g,
        "3L_G": 3 * l + g,
        "L_3G": l + 3 * g,
        "LG_max": np.maximum(l, g),
        "LG_min": np.minimum(l, g),
        "LG_rank": lr + gr,
        "LGM": l + g + m,
        "LGM_0": l + g + zero,
        "GM_0": g + zero,
        "LM_0": l + zero,
        "LGM_0_rank": lr + gr + r(zero),
        "D_delayed16": shift(m, -16),
        "D_advanced16": shift(m, 16),
        "G_fine": g + fine,
        "L_B00": l + z(v["B00"]),
        "G_B00": g + z(v["B00"]),
        "L_localized": fine,
        "B_G_L": z(v["B"]) + l + g,
    }


def scopes_for(mode, src):
    if mode == "real":
        return ["six", "pilot" if src in sg.PILOT else "four"]
    return [mode]


def load(args):
    if args.mode == "real":
        yield from ev.real_items(args.data, args.archive, args.vectors, cohort.SOURCES)
    else:
        if args.mode == "spot":
            from spot import selected

            cases = selected()
        else:
            cases = lab.cases("full")
        for m, _, y in cases:
            yield m, y, sg.read(args.vectors, m)


def stats(ledger, out):
    d = pd.DataFrame(
        ledger,
        columns=[
            "scope",
            "source",
            "arm",
            "alpha",
            "TP",
            "FP",
            "FN",
            "normal_fp",
            "normal_alerted",
            "distinct",
            "repeated",
        ],
    )
    cols = list(d.columns[4:])
    keys = ["scope", "source", "arm"]
    t = trial.score(d.groupby(keys + ["alpha"], as_index=False)[cols].sum())
    top = t.groupby(keys).F1.max().rename("F1max")
    agg = t.groupby(["scope", "arm", "alpha"])
    a = agg[cols].sum().join(agg.F1.mean())
    a = a.join(top.groupby(["scope", "arm"]).mean(), on=["scope", "arm"])
    trial.save(a.reset_index(), out / "detectors.csv")
    best = top.reset_index()
    trial.save(best, out / "source_scores.csv")
    rows = []
    for name, x in best.groupby("scope"):
        w = x.pivot(index="source", columns="arm", values="F1max")
        if name == "pilot":
            continue
        # Same candidate pool for transfer to and from actual series.
        w = w[[k for k in w if not k.startswith("grid_")]]
        for leave in w.index:
            train = w.drop(leave)
            k = train.mean(0).idxmax()
            rows.append(
                [
                    name,
                    leave,
                    k,
                    train[k].mean(),
                    w.loc[leave, k],
                    w.loc[leave, "A"],
                    w.loc[leave, "B"],
                ]
            )
    trial.save(
        pd.DataFrame(
            rows, columns=["scope", "holdout", "selected", "train", "heldout", "A", "B"]
        ),
        out / "leave_out.csv",
    )


def run(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    ledger, markers, unions, scale_rows, spurious = [], [], [], [], []
    pending = None
    detected = defaultdict(list)
    for m, y, v in load(args):
        truth = trial.intervals(y)
        widths = truth[:, 1] - truth[:, 0]
        src = m["source"]
        names = scopes_for(args.mode, src)
        flags = [widths == 1, (widths >= 2) & (widths <= 60), widths > 60]
        peakv = signals(v)
        grid = {}
        if args.grids:
            with np.load(args.grids / (m["key"] + ".npz"), allow_pickle=False) as f:
                grid = {k: f[k] for k in f.files}
        proposed = {}
        for arm, sm in streams(v, grid):
            for alpha in vr.ALPHAS:
                bounds = trial.intervals(sm > sm.mean() + ndtri(1 - alpha) * sm.std())
                (tp, fp, fn), hit = trial.count(bounds, truth)
                for scope in names:
                    ledger.append(
                        [
                            scope,
                            src,
                            arm,
                            alpha,
                            tp,
                            fp,
                            fn,
                            fp if not len(truth) else 0,
                            int(not len(truth) and fp > 0),
                            int(hit.sum()),
                            int(tp - hit.sum()),
                        ]
                    )
                if arm not in DETS:
                    continue
                proposed[arm, alpha] = bounds
                if args.mode != "real":
                    detected[arm, alpha].append(
                        [src, m["pair"], int(y.any()), tp, fp, fn]
                    )
                if alpha == 0.01:
                    continue
                hits = {
                    k: marked(trial.peaks(x, bounds), truth) for k, x in peakv.items()
                }
                l, g, mm = [hits[k] for k in ["local_P", "overview_P", "D"]]
                for label, keep in zip(GROUPS, flags, strict=True):

                    def count(mask, keep=keep):
                        return int((mask & keep).sum())

                    for scope in names:
                        unions.append(
                            [
                                scope,
                                arm,
                                alpha,
                                label,
                                int(keep.sum()),
                                count(hit),
                                count(l & g),
                                count(l & ~g),
                                count(g & ~l),
                                count(l | g),
                                count(mm & ~l & ~g),
                                count(l | g | mm),
                            ]
                        )
                        for k, h in hits.items():
                            markers.append(
                                [
                                    scope,
                                    arm,
                                    alpha,
                                    label,
                                    k,
                                    int(keep.sum()),
                                    count(hit),
                                    count(h),
                                    count(h & ~mm),
                                    count(mm & ~h),
                                ]
                            )
                if args.mode != "real" and len(truth):
                    for k, h in hits.items():
                        scale_rows.append(
                            [src, arm, alpha, int(widths[0]), k, int(hit[0]), int(h[0])]
                        )
        if args.mode != "real":
            if not len(truth):
                assert pending is None
                pending = m["pair"], proposed
            else:
                assert pending[0] == m["pair"] and len(truth) == 1
                for (arm, alpha), old_ix in pending[1].items():
                    old = int(trial.count(old_ix, truth)[1][0])
                    new = int(trial.count(proposed[arm, alpha], truth)[1][0])
                    spurious.append(
                        [
                            arm,
                            alpha,
                            int(widths[0]),
                            1,
                            old,
                            new,
                            new * (1 - old),
                            old * (1 - new),
                            new * old,
                        ]
                    )
                pending = None
    stats(ledger, out)

    def grouped(rows, cols, n, file):
        d = pd.DataFrame(rows, columns=cols.split())
        t = d.groupby(list(d.columns[:n]), as_index=False).sum()
        trial.save(t, out / (file + ".csv"))
        return t

    grouped(
        markers,
        "scope detector alpha length marker events covered peak gain_M lost_M",
        5,
        "peaks",
    )
    grouped(
        unions,
        "scope detector alpha length events covered both L_only G_only union M_extra union_M",
        4,
        "unions",
    )
    if spurious:
        assert pending is None
        grouped(
            spurious,
            "detector alpha width n clean_window event_window event_only clean_only both",
            3,
            "background",
        )
        grouped(
            scale_rows,
            "source detector alpha width marker covered peak",
            5,
            "resolution",
        )
        uncertainty(detected, out)


def uncertainty(detected, out):
    # Resample pairs within background. Keep both the clean and injected side.
    rng = np.random.default_rng(1232026)

    def paired(rows):
        t = pd.DataFrame(rows, columns=["src", "pair", "injected", "TP", "FP", "FN"])
        a = t.groupby(["src", "pair"]).size()
        assert a.eq(2).all()
        return (
            t.groupby(["src", "pair"])[["TP", "FP", "FN"]]
            .sum()
            .to_numpy()
            .reshape(4, -1, 3)
        )

    n = len(detected["A", 0.1]) // 8
    ix = rng.integers(n, size=(10000, 4, n))
    base = np.arange(4)[None, :, None]
    rows = []
    for arm in DETS:
        parts = []
        for alpha in vr.ALPHAS:
            t = paired(detected[arm, alpha])
            c = t[base, ix].sum(2)
            f = 2 * c[:, :, 0] / np.maximum(1, 2 * c[:, :, 0] + c[:, :, 1] + c[:, :, 2])
            parts.append(f)
        best = np.maximum.reduce(parts).mean(1)
        if arm == "A":
            a = best
        lo, hi = np.quantile(best - a, [0.025, 0.975])
        rows.append([arm, n, lo, hi])
    trial.save(
        pd.DataFrame(rows, columns=["arm", "pairs_per_family", "lower", "upper"]),
        out / "pair_bootstrap.csv",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["real", "synthetic", "spot"])
    p.add_argument("vectors", type=Path)
    p.add_argument("out", type=Path)
    for k in ["archive", "data", "grids"]:
        p.add_argument("--" + k, type=Path)
    run(p.parse_args())
