"""Regression tests for R6-B Review Erratum 1 (no data files needed)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import e1_folds as F  # noqa: E402
import e1_oracle as OR  # noqa: E402


def toy(seed=0):
    rng = np.random.default_rng(seed)
    gens = {"b0": "G1", "b1": "G1", "b2": "G2", "b3": "G2", "b4": "G3", "b5": "G3"}
    rows, normals = [], {}
    for b, g in gens.items():
        normals[b] = [rng.gamma(2, size=300) for _ in range(2)]
        for c, kind, strong in [("N0", "N", None), ("N1", "N", None), ("W", "W", None), ("S|A", "S", "A"), ("S|B", "S", "B"),
                                ("WS|A", "WS", "A"), ("WS|B", "WS", "B")]:
            v = rng.gamma(2, size=300) * (1 + (kind in ("S", "WS")))
            rows.append(dict(arm="X", base=b, cond=c, gen=g, kind=kind, strong=strong, pos=None, c1=rng.uniform(1, 5),
                             **{f"qdisc@{a:g}": F.strict_tau(v, a) for a in (0.01, 0.02)}, **{f"qlin@{a:g}": float(np.quantile(v, 1 - a)) for a in (0.01, 0.02)}))
    return pd.DataFrame(rows), normals


@pytest.mark.parametrize("scheme", ["LOBO", "LTYPE", "LGEN"])
def test_heldout_normals_do_not_leak_into_training(scheme):
    T, N = toy()
    d = T.reset_index(drop=True)
    for name, tr, te, train_bases in F.splits(d, scheme):
        held = set(d.loc[te, "base"])
        if scheme == "LGEN":
            held = set(d.loc[d.gen.isin(set(d.loc[te, "gen"])), "base"])
        assert not (held & set(train_bases)), name
        tau_a, s_a = F.fold_coords(N, train_bases, 0.01)
        N2 = {b: ([v * 50 + 7 for v in vs] if b in held else vs) for b, vs in N.items()}
        tau_b, s_b = F.fold_coords(N2, train_bases, 0.01)
        assert (tau_a, s_a) == (tau_b, s_b), name
    h1 = F.heldout(T, N, "c1", scheme)
    N3 = {b: [v * 50 + 7 for v in vs] for b, vs in N.items()}
    for name, tr, te, train_bases in F.splits(d, scheme):
        held = set(d.loc[te, "base"]) if scheme != "LGEN" else set(d.loc[d.gen.isin(set(d.loc[te, "gen"])), "base"])
        N4 = {b: (N3[b] if b in held else N[b]) for b in N}
        h2 = F.heldout(T, N4, "c1", scheme)
        a = h1[h1.fold == name]
        b = h2[h2.fold == name]
        np.testing.assert_allclose(a.pred_bin.to_numpy(), b.pred_bin.to_numpy())
        np.testing.assert_allclose(a.y.to_numpy(), b.y.to_numpy())


def test_ltype_test_type_absent_from_training():
    T, _ = toy()
    d = T.reset_index(drop=True)
    for name, tr, te, _ in F.splits(d, "LTYPE"):
        t = name.split("|")[0]
        assert not (d.loc[tr, "strong"] == t).any()
        assert set(d.loc[te, "base"]).isdisjoint(set(d.loc[tr, "base"]))


def test_alpha_two_percent_target_is_98th_order_statistic():
    v = np.arange(1000, dtype=float)
    t = F.strict_tau(v, 0.02)
    assert t == 979.0 and (v > t).sum() == 20
    assert F.strict_tau(v, 0.01) == 989.0


def test_fit_bin_fallbacks():
    m = F.fit_bin([], [])
    p, o = F.pred_bin(m, np.array([1.0]))
    assert m["kind"] == "empty" and o.all()
    m = F.fit_bin(np.ones(20), np.arange(20.0))
    p, o = F.pred_bin(m, np.array([1.0, np.nan, 2.0]))
    assert m["kind"] == "const" and np.allclose(p, 9.5) and list(o) == [False, True, True]
    m = F.fit_bin(np.r_[np.nan, np.linspace(0, 1, 30)], np.r_[5.0, np.zeros(30)])
    assert np.isfinite(m["est"]).all()


def test_fold_coords_zero_iqr_fallback():
    N = {"a": [np.zeros(100), np.r_[np.zeros(99), 1.0]]}
    tau, s = F.fold_coords(N, ["a"], 0.01)
    assert s > 0


def test_budget_tau_ties_zero_and_overflow():
    s = np.array([5, 4, 4, 4, 1, 0], float)
    bg = np.ones(6, bool)
    t = OR.budget_tau(s, bg, 2)                 # third largest is 4 (tied) -> only the 5 alarms
    assert t == 4.0 and OR.fp_count(s > t, bg) == 1 <= 2
    t0 = OR.budget_tau(s, bg, 0)
    assert t0 == 5.0 and OR.fp_count(s > t0, bg) == 0
    assert OR.budget_tau(s, bg, 10) == float("-inf")


def test_equal_per_series_far_is_not_the_scalar_envelope():
    """Two series, 100 bg points each, one event each. Equal FAR 1% per series detects one event; moving the same total FP
    budget (2 points) entirely to the second series detects both."""
    bgA = np.linspace(0, 1, 100)
    bgB = np.linspace(0, 1, 100)
    evA, evB = 2.0, 0.985                       # A's event beats every bg point; B's event needs 2 bg points above the threshold
    def detected(s_bg, ev, budget):
        t = OR.budget_tau(s_bg, np.ones(len(s_bg), bool), budget)
        return ev > t
    equal = detected(bgA, evA, 1) + detected(bgB, evB, 1)
    realloc = detected(bgA, evA, 0) + detected(bgB, evB, 2)
    assert equal == 1 and realloc == 2
