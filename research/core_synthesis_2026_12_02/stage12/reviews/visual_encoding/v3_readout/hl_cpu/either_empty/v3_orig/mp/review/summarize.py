"""Derive additional contrasts from the 11 returned tables without point scores."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from verify import ev, read


def bounds(table):
    # Each injection has only one event. Within a fixed source and class, the
    # published gains/losses determine both margins conditional on M's success.
    results = []
    for (src, arm, width), sub in table.groupby(["source", "arm", "length"]):
        s = sub.set_index("marker")
        anchor = s.loc[arm]
        local = s.loc["local_P"]
        glob = s.loc["overview_P"]
        common_min = common_max = three_min = three_max = 0
        for same, n, a, b in [
            (True, anchor.peak, anchor.peak - local.lost, anchor.peak - glob.lost),
            (False, anchor.hit - anchor.peak, local.gain, glob.gain),
        ]:
            assert 0 <= a <= n and 0 <= b <= n
            common_min += max(0, a + b - n)
            common_max += min(a, b)
            three_min += n if same else max(a, b)
            three_max += n if same else min(n, a + b)
        total = local.peak + glob.peak
        results.append(
            [
                src,
                arm,
                width,
                anchor.events,
                anchor.hit,
                anchor.peak,
                local.peak,
                glob.peak,
                common_min,
                common_max,
                local.peak - common_max,
                glob.peak - common_max,
                total - common_max,
                total - common_min,
                three_min,
                three_max,
                max(0, local.lost + glob.lost - anchor.peak),
                min(local.lost, glob.lost),
            ]
        )
    d = pd.DataFrame(
        results,
        columns=[
            "source",
            "detector",
            "length",
            "events",
            "covered",
            "own",
            "L",
            "G",
            "common_low",
            "common_high",
            "L_only_at_least",
            "G_only_at_least",
            "union_low",
            "union_high",
            "three_low",
            "three_high",
            "own_only_low",
            "own_only_high",
        ],
    )
    return d.groupby(["detector", "length"], as_index=False).sum(numeric_only=True)


def extra(t):
    by = t["thresholds"].copy()
    by["injected_fp"] = by.FP - by.normal_fp
    by["unique_f1"] = 2 * by.distinct / (2 * by.distinct + by.FP + by.FN)
    by["one_to_one"] = 2 * by.distinct / (2 * by.distinct + by.FP + by.FN + by.repeated)
    by["no_clean"] = 2 * by.TP / (2 * by.TP + by.injected_fp + by.FN)
    groups = by.groupby(["arm", "alpha"])
    tab = (
        groups[[*ev.MEASURES, "injected_fp"]]
        .sum()
        .join(groups[["F1", "unique_f1", "one_to_one", "no_clean"]].mean())
    )
    x = t["duration"]
    w = (
        x[x.injected == 1]
        .groupby(["arm", "width"])[
            ["n", "distinct", "TP", "FP", "FN", "one_peak", "two60_peak", "repeated"]
        ]
        .sum()
    )
    # Width 120 is the sole long class. Its peaks are present only in the
    # long-event comparisons, not in duration's two short-event counters.
    w["peak"] = w.one_peak + w.two60_peak
    rows = t["events_scope"]
    long = rows[(rows.ref == "A") & (rows.length == "long")]
    base = long.peak - long.peak_gain + long.peak_lost
    assert base.nunique() == 1
    w.loc[("A", 120), "peak"] = base.iloc[0]
    for r in long.itertuples():
        w.loc[(r.arm, 120), "peak"] = r.peak
    assert w.xs(120, level="width").peak.gt(0).all()
    size = x.groupby(["arm", "T"])[ev.MEASURES].sum()
    out = {
        "common_alpha": tab.reset_index(),
        "by_width": w.reset_index(),
        "by_length": size.reset_index(),
        "overlap_bounds": bounds(t["markers"]),
    }
    # Shapley split of the strict F1 delta among covered events, repeated
    # positives, false intervals on clean vs injected backgrounds.
    rows = []
    import itertools

    def f(hit, dup, clean, bad):
        tp = hit + dup
        return 2 * tp / (2 * tp + clean + bad + 72 - hit)

    for (src, alpha), data in by.groupby(["source", "alpha"]):
        group = data.set_index("arm")
        assert group.events.eq(72).all()
        fields = ["distinct", "repeated", "normal_fp", "injected_fp"]
        for arm, ref in [
            ("B", "A"),
            ("D", "A"),
            ("C", "A"),
            ("B", "B00"),
            ("D", "D000"),
        ]:
            allocation = np.zeros(4)
            for order in itertools.permutations(range(4)):
                state = group.loc[ref, fields].to_numpy(dtype=float)
                for j in order:
                    before = f(*state)
                    state[j] = group.loc[arm, fields[j]]
                    allocation[j] += (f(*state) - before) / 24
            diff = group.loc[arm, "F1"] - group.loc[ref, "F1"]
            assert abs(diff - allocation.sum()) < 1e-8
            rows.append([src, alpha, arm, ref, diff, *allocation])
    decomp = pd.DataFrame(
        rows, columns=["source", "alpha", "arm", "ref", "delta", *fields]
    )
    avg = decomp.groupby(["alpha", "arm", "ref"], as_index=False).mean(
        numeric_only=True
    )
    avg["source"] = "macro"
    out["f1_components"] = pd.concat([decomp, avg], ignore_index=True)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("bundle", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    _, t = read(args.bundle)
    ev.save({**t, **extra(t)}, args.out)
