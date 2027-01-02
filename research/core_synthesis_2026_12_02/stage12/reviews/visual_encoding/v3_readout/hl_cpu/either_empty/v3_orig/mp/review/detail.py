"""Checks that require the sealed array supplement. All strata are post-hoc."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtri

from spot import selected
from verify import ALPHAS, cohort, ev, lab, sg, trial


def alarms(x, alpha):
    f = trial.ew(x, len(x) // 100)
    return f > f.mean() + ndtri(1 - alpha) * f.std()


def compare(a):
    rows = []
    for m, _, y in selected():
        cpu = sg.read(a.spot, m)
        gpu = sg.read(a.local, m)
        truth = trial.intervals(y)
        for arm in ev.DETECTORS:
            x, z = cpu[arm], gpu[arm]
            for alpha in ALPHAS:
                p, q = alarms(x, alpha), alarms(z, alpha)
                u, v = trial.intervals(p), trial.intervals(q)
                c, d = trial.count(u, truth)[0], trial.count(v, truth)[0]
                marker = (
                    "local_P"
                    if arm in [*ev.INDEX, "D", "within000", "within111"]
                    else arm
                )
                l = trial.peaks(cpu[marker], u)
                r = trial.peaks(gpu[marker], v)
                rows.append(
                    [
                        arm,
                        alpha,
                        len(x),
                        np.abs(x - z).max(),
                        int((p != q).sum()),
                        int(c != d),
                        int(not np.array_equal(l, r)),
                        int(
                            not np.array_equal(
                                trial.marked(l, truth), trial.marked(r, truth)
                            )
                        ),
                    ]
                )
    t = pd.DataFrame(
        rows,
        columns=[
            "arm",
            "alpha",
            "points",
            "max_abs",
            "mask_diff",
            "count_change",
            "peaks_change",
            "marker_hit_change",
        ],
    )
    assert len(t) == 2880
    fields = {k: ("max" if k == "max_abs" else "sum") for k in t.columns[2:]}
    trial.save(
        t.groupby(["arm", "alpha"], as_index=False).agg(fields), a.out / "parity.csv"
    )


def square(i, n, clean, y, sign):
    # Regenerate the known noiseless square wave. No label enters detection.
    rng = np.random.default_rng([2026122002, cohort.FAMILIES.index("square"), n, i])
    phase = 2 * np.pi * np.arange(n, dtype=float) / rng.integers(43, 156) + rng.uniform(
        0, 2 * np.pi
    )
    levels = np.sign(np.cos(phase))
    np.testing.assert_array_equal(rng.normal(0, 0.16, n) + levels, clean)
    part = levels[y]
    if (part != part[0]).any():
        return "crossing"
    return "outward" if part[0] * sign > 0 else "inward"


def detail(a):
    data = []
    exposure = []
    for j, (m, x, y) in enumerate(lab.cases("full")):
        v = sg.read(a.local, m)
        i = (j // 2) % 24
        src = m["source"]
        if not y.any():
            clean = x
            continue
        sign = 1 if i < 12 else -1
        strength = 2 if (i // 6) % 2 == 0 else 4
        np.testing.assert_allclose((x - clean)[y], sign * strength * clean.std())
        phase = square(i, len(y), clean, y, sign) if src == "square" else "other"
        for alpha in ALPHAS:
            found = {}
            for arm in [
                "A",
                "B",
                "C",
                "D",
                "B00",
                "D000",
                "overview_P",
                "local_P",
                "align_MS",
            ]:
                found[arm] = int(alarms(v[arm], alpha)[y].any())
            data.append(
                [
                    m["pair"],
                    src,
                    alpha,
                    len(y),
                    int(y.sum()),
                    strength,
                    sign,
                    phase,
                    *found.values(),
                ]
            )
    d = pd.DataFrame(
        data,
        columns=["pair", "source", "alpha", "T", "width", "magnitude", "sign", "phase"]
        + list(found),
    )
    assert len(d) == 288 * 3
    trial.save(d, a.out / "injections.csv")
    for m, _, y in lab.cases("full"):
        v = sg.read(a.local, m)
        for arm in ["A", "B", "C", "D", "B00", "D000"]:
            for alpha in ALPHAS:
                p = alarms(v[arm], alpha)
                exposure.append(
                    [
                        arm,
                        alpha,
                        int(y.any()),
                        len(y),
                        int(y.sum()),
                        int(p.sum()),
                        int(p[y].sum()),
                        int(p[~y].sum()),
                    ]
                )
    t = pd.DataFrame(
        exposure,
        columns=[
            "arm",
            "alpha",
            "injected",
            "n",
            "truth",
            "predicted",
            "in_event",
            "outside_event",
        ],
    )
    trial.save(
        t.groupby(["arm", "alpha", "injected"], as_index=False).sum(),
        a.out / "exposure.csv",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ["local", "spot", "out"]:
        p.add_argument(k, type=Path)
    args = p.parse_args()
    compare(args)
    detail(args)
