"""Cross-check diagnostic exports against the sealed results and each other."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def read(d, k):
    return pd.read_csv(ROOT / d / (k + ".csv"))


def check(main, ref):
    detail = read(main, "detectors")
    fields = ["TP", "FP", "FN", "normal_fp", "normal_alerted", "distinct", "repeated"]
    common = read(ref, "thresholds")
    source = read(main, "source_scores")
    for scope, df in detail.groupby("scope"):
        base = read(ref, "by_source")
        if scope in ["pilot", "four"]:
            src = source[source.scope == scope].source.unique()
            base = base[base.source.isin(src)]
        raw = common[common.source.isin(base.source)]
        a = raw.groupby(["arm", "alpha"])[fields].sum()
        b = df.set_index(["arm", "alpha"])
        ix = a.index.intersection(b.index)
        assert len(ix) >= 36
        np.testing.assert_array_equal(a.loc[ix, fields], b.loc[ix, fields])
        top = base.groupby("arm").F1max.mean()
        np.testing.assert_allclose(
            b.loc[ix].F1max, top.loc[ix.get_level_values(0)], atol=1e-9
        )
    mix = read(main, "fusion/detectors")
    keys = ["scope", "arm", "alpha"]
    cols = ["TP", "FP", "FN", "normal_fp", "normal_alerted", "F1", "F1max"]
    a = detail.set_index(keys)
    b = mix.set_index(keys)
    together = a.index.intersection(b.index)
    assert len(together) >= 30
    np.testing.assert_allclose(a.loc[together, cols], b.loc[together, cols], atol=1e-9)
    keys = ["scope", "detector", "alpha", "length"]
    f = read(main, "fusion/markers").set_index(keys)
    p = read(main, "peaks").pivot(index=keys, columns="marker", values="peak")
    together = f.index.intersection(p.index)
    assert len(together) >= 30
    cols = p.columns.intersection(f.columns)
    np.testing.assert_array_equal(f.loc[together, cols], p.loc[together, cols])
    u = read(main, "unions")
    assert (u.both + u.L_only + u.G_only == u.union).all()
    assert (u.union + u.M_extra == u.union_M).all()
    assert (u.union_M <= u.covered).all()
    assert (f.union_M0 <= f.covered).all()
    assert (f.D000 - f.D == f.M0_gain_M - f.M0_lost_M).all()


def main():
    check("real", "../tables")
    check("synthetic", "tables")
    b = read("tables", "overlap_bounds")
    d = read("synthetic", "unions")
    q = d[d.alpha == 0.1].merge(
        b, on=["detector", "length", "events", "covered"], validate="one_to_one"
    )
    assert len(q) == 12
    assert q.both.between(q.common_low, q.common_high).all()
    assert q.union.between(q.union_low, q.union_high).all()
    assert q.L_only.ge(q.L_only_at_least).all() and q.G_only.ge(q.G_only_at_least).all()
    assert (
        q[q.detector == "D"]
        .M_extra.between(
            q[q.detector == "D"].own_only_low, q[q.detector == "D"].own_only_high
        )
        .all()
    )
    u = read("synthetic", "exposure")
    a = u.groupby(["arm", "alpha"]).sum()
    t = read("tables", "common_alpha").set_index(["arm", "alpha"]).loc[a.index]
    assert a.predicted.eq(t.points).all()
    assert (a.predicted == a.in_event + a.outside_event).all()
    h = read("synthetic", "injections")
    for k in ["A", "B", "C", "D", "B00", "D000"]:
        assert h.groupby("alpha")[k].sum().eq(t.loc[k].distinct).all()
    print(
        "Counts, F1, marker overlaps, bounds, exposures and injected-event hits agree."
    )


if __name__ == "__main__":
    main()
