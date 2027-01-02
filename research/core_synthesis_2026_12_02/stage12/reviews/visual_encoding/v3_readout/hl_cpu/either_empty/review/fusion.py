"""Exploratory crossed controls. Fixed boundaries before testing each raw marker."""

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.special import ndtri

from points import (
    args_for_run,
    ew,
    intervals,
    load_archive,
    metrics,
    peaks,
    score,
    standard,
)


def run(args):
    base = ["ORIG", "B0", "H"]
    designs = [*[(k,) for k in base], *combinations(base, 2)]
    records = []
    markers = []
    for m, p, y, _, _ in load_archive(args.archive, args.points, args.data):
        n = len(y) // 100
        truth = intervals(y)
        forward = {k: ew(p[k], n) for k in base}
        for mode in ["forward", "both"]:
            sm = {
                k: standard(v if mode == "forward" else v + ew(p[k][::-1], n)[::-1])
                for k, v in forward.items()
            }
            for design in designs:
                z = standard(sum(sm[k] for k in design))
                prefix = [m["cohort"], m["source"], mode, "+".join(design)]
                for alpha in [0.1, 0.01, 0.001]:
                    ix = intervals(z > ndtri(1 - alpha))
                    v = metrics(ix, peaks(p[design[0]], ix), truth)
                    records.append(
                        [
                            *prefix,
                            alpha,
                            *v[:7],
                            v[1] if not y.any() else 0,
                            int(not y.any() and v[1] > 0),
                        ]
                    )
                    if alpha == 0.1:
                        for k in ["ORIG", "H", "B0", "G", "L"]:
                            marks = metrics(ix, peaks(p[k], ix), truth)
                            markers.append([*prefix, k, *marks[-2:]])
    names = ["cohort", "source", "mode", "arm"]
    cols = [
        "TP",
        "FP",
        "FN",
        "alerts",
        "points",
        "one",
        "two60",
        "normal_fp",
        "normal_alerted",
    ]
    t = pd.DataFrame(records, columns=[*names, "alpha", *cols])
    per = score(t.groupby([*names, "alpha"], as_index=False)[cols].sum())
    per.to_csv(args.out / "fusion_sources.csv", index=False, float_format="%.10g")
    group = ["cohort", "mode", "arm"]
    v = per[per.alpha == 0.1]
    q = v.groupby(group)[cols].sum()
    q["F1"] = v.groupby(group).F1.mean()
    best = per.groupby(names).F1.max()
    q["F1max"] = best.groupby(group).mean()
    q.to_csv(args.out / "fusion.csv", float_format="%.10g")
    a = pd.DataFrame(markers, columns=[*names, "marker", "one_peak", "two60_peak"])
    a.groupby([*group, "marker"])[["one_peak", "two60_peak"]].sum().to_csv(
        args.out / "fusion_marks.csv"
    )
    primary = best.loc["external"].unstack(["mode", "arm"])
    contrasts = []
    for left, right in [
        (("both", "ORIG+B0"), ("forward", "ORIG")),
        (("both", "ORIG+B0"), ("both", "ORIG+H")),
        (("both", "ORIG+H"), ("forward", "ORIG")),
        (("both", "ORIG"), ("forward", "ORIG")),
        (("both", "ORIG+H"), ("both", "ORIG")),
        (("both", "B0"), ("forward", "ORIG")),
        (("both", "ORIG+B0"), ("both", "ORIG")),
    ]:
        delta = primary[left] - primary[right]
        rng = np.random.default_rng(61987124)
        samples = delta.to_numpy()[rng.integers(6, size=(10000, 6))].mean(1)
        lo, hi = np.quantile(samples, [0.025, 0.975])
        loo = (delta.sum() - delta) / 5
        contrasts.append(
            [
                *left,
                *right,
                delta.mean(),
                lo,
                hi,
                int((delta > 0).sum()),
                int((delta == 0).sum()),
                int((delta < 0).sum()),
                loo.min(),
                loo.max(),
                *delta,
            ]
        )
    pd.DataFrame(
        contrasts,
        columns=[
            "mode",
            "arm",
            "ref_mode",
            "ref",
            "diff",
            "lo",
            "hi",
            "win",
            "tie",
            "loss",
            "loo_min",
            "loo_max",
            *primary.index,
        ],
    ).to_csv(args.out / "fusion_tests.csv", index=False, float_format="%.10g")
    print(q.round(4).to_string())


if __name__ == "__main__":
    run(args_for_run())
