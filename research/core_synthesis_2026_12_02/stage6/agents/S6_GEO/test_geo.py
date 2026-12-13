"""CPU unit tests for S6_GEO (PREREG §6 item 3: rank-fusion tests, plus arm semantics and decision logic).

Run:  python -m pytest -q test_geo.py   (inside the lab2 env; needs numpy/scipy/pandas, no GPU, no open_clip)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[2]
for path in (HERE, RESEARCH / "stage5/agents/S5_P5"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import geo_analysis as ga  # noqa: E402
import geo_core as gc  # noqa: E402
import geo_eval as ge  # noqa: E402
import rr_features as rr  # noqa: E402


# ------------------------------------------------------------------ rank fusion
def test_percentile_rank_known_values():
    np.testing.assert_allclose(gc.percentile_rank([10.0, 30.0, 20.0, 40.0]), [0.25, 0.75, 0.5, 1.0])


def test_percentile_rank_ties_use_average_rank():
    np.testing.assert_allclose(gc.percentile_rank([1.0, 1.0, 3.0, 3.0]), [0.375, 0.375, 0.875, 0.875])


def test_percentile_rank_constant_is_flat_and_finite():
    r = gc.percentile_rank(np.zeros(8))
    assert np.allclose(r, r[0]) and np.isfinite(r).all()


def test_rank_fuse_equal_weight_formula_and_symmetry():
    a = np.array([0.1, 0.9, 0.4, 0.7, 0.2])
    b = np.array([5.0, 1.0, 3.0, 4.0, 2.0])
    fused = gc.rank_fuse(a, b)
    np.testing.assert_allclose(fused, 0.5 * gc.percentile_rank(a) + 0.5 * gc.percentile_rank(b))
    np.testing.assert_allclose(fused, gc.rank_fuse(b, a))  # weight .5 is symmetric
    assert gc.FUSION_WEIGHT == 0.5


def test_rank_fuse_invariant_to_monotone_rescaling_of_each_input():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=200), rng.normal(size=200)
    base = gc.rank_fuse(a, b)
    np.testing.assert_allclose(gc.rank_fuse(np.exp(3 * a) + 7, 1e-3 * b - 4), base)


def test_rank_fuse_of_identical_inputs_keeps_ordering():
    rng = np.random.default_rng(1)
    a = rng.normal(size=100)
    np.testing.assert_allclose(gc.rank_fuse(a, a), gc.percentile_rank(a))
    assert np.array_equal(np.argsort(gc.rank_fuse(a, a)), np.argsort(a))


def test_rank_fuse_range_and_errors():
    fused = gc.rank_fuse(np.arange(10.0), np.arange(10.0)[::-1].copy())
    assert fused.min() > 0 and fused.max() <= 1
    np.testing.assert_allclose(fused, 0.55)  # perfectly opposed ranks average to (n+1)/(2n)
    with pytest.raises(ValueError):
        gc.rank_fuse(np.arange(3.0), np.arange(4.0))
    with pytest.raises(ValueError):
        gc.percentile_rank([1.0, np.nan])


def test_fp16_rounding_contract():
    x = np.array([0.1234567, 1.0, -3.3], dtype=np.float32)
    np.testing.assert_array_equal(gc.round_tokens_fp16(x), x.astype(np.float16).astype(np.float32))
    with pytest.raises(FloatingPointError):
        gc.round_tokens_fp16(np.array([7.0e4], dtype=np.float32))


# ------------------------------------------------------------------ arm semantics (CPU, tiny synthetic tokens)
def _tokens(seed: int, n: int = 8):
    rng = np.random.default_rng(seed)
    base = rng.normal(size=(1, 225, 896)).astype(np.float32)
    return (base + 0.5 * rng.normal(size=(n, 225, 896))).astype(np.float32)


@pytest.fixture(scope="module")
def synthetic():
    a = _tokens(0)
    starts = np.arange(len(a), dtype=np.int64) * 60
    return a, starts


def test_g0_matches_geometry_tokens_route(synthetic):
    a, starts = synthetic
    grids, _ = gc.compute_arm_grids(a, a, starts, device="cpu", rr=rr)
    direct = rr.e21_k3_x30_grids(rr.geometry_tokens(a)["PCW"], starts, device="cpu")
    for stat in gc.STATS:
        np.testing.assert_array_equal(grids["G0"][stat], direct[stat])


def test_identical_a_and_b_make_all_three_single_path_arms_equal(synthetic):
    a, starts = synthetic
    grids, meta = gc.compute_arm_grids(a, a.copy(), starts, device="cpu", rr=rr)
    assert meta["state_a_sha256"] == meta["state_b_sha256"]
    for stat in gc.STATS:
        np.testing.assert_array_equal(grids["G0"][stat], grids["G1"][stat])
        np.testing.assert_array_equal(grids["G0"][stat], grids["G2"][stat])


def test_g1_uses_a_state_and_g2_uses_own_state(synthetic):
    a, starts = synthetic
    rng = np.random.default_rng(5)
    shift = rng.normal(size=(1, 1, 896)).astype(np.float32) * 3.0
    b = a + shift  # a pure translation of every token
    grids, meta = gc.compute_arm_grids(a, b, starts, device="cpu", rr=rr)
    assert meta["state_a_sha256"] != meta["state_b_sha256"]
    # G2 re-centres with b's own statistics, so a translation is removed: G2 == G0 (float32 round-off only)
    np.testing.assert_allclose(grids["G2"]["x30"], grids["G0"]["x30"], atol=2e-4)
    # G1 applies a's state to b, so the translation survives: clearly different from G0
    assert np.abs(grids["G1"]["x30"] - grids["G0"]["x30"]).max() > 1e-2


def test_arm_point_scores_structure_and_fusion(synthetic):
    a, starts = synthetic
    b = a * 0.9 + 0.1 * _tokens(9)
    grids, _ = gc.compute_arm_grids(a, b, starts, device="cpu", rr=rr)
    length = int(starts[-1]) + 240

    def readout(grid, st, T, W):  # simple stand-in readout (lab.readout needs the upstream repo)
        out, cnt = np.zeros(T), np.zeros(T)
        for row, s in zip(np.nan_to_num(np.asarray(grid, float), posinf=0.0), st):
            out[s:s + W] += row.max()
            cnt[s:s + W] += 1
        return out / np.maximum(cnt, 1)

    scores = gc.arm_point_scores(grids, starts, length, readout)
    assert set(scores) == {f"{g}_{s}" for g in gc.ARMS for s in gc.STATS}
    for stat in gc.STATS:
        np.testing.assert_allclose(scores[f"G3_{stat}"], gc.rank_fuse(scores[f"G0_{stat}"], scores[f"G1_{stat}"]))
        np.testing.assert_allclose(scores[f"G4_{stat}"], gc.rank_fuse(scores[f"G0_{stat}"], scores[f"G2_{stat}"]))


# ------------------------------------------------------------------ secondary metrics
def test_budget_metrics():
    label = np.zeros(1000, dtype=int)
    label[100:300] = 1   # long event, 200 points
    label[600:604] = 1   # short event
    score = np.zeros(1000)
    score[100:110] = 1.0  # budget = ceil(.01*1000) = 10 points -> exactly those 10
    m = ge.budget_metrics(score, label)
    assert m["event_recall"] == 0.5
    assert m["coverage_long"] == pytest.approx(10 / 200)
    assert m["coverage_all"] == pytest.approx(10 / 204)
    assert np.isnan(ge.budget_metrics(score, np.zeros(1000, dtype=int))["event_recall"])


# ------------------------------------------------------------------ analysis logic
def _table(diff_all, lo, hi, strata):
    t = {"ALL": {"difference": diff_all, "ci_low": lo, "ci_high": hi}}
    for name, value in zip(ga.THREE, strata):
        t[name] = {"difference": value, "ci_low": value - 0.01, "ci_high": value + 0.01}
    return t


def test_criterion_pass_and_each_failure_mode():
    assert ga.criterion(_table(0.02, 0.005, 0.03, (0.0, 0.03, 0.01)))["pass"]
    assert not ga.criterion(_table(0.009, 0.005, 0.03, (0.0, 0.03, 0.01)))["pass"]   # gain < .01
    assert not ga.criterion(_table(0.02, -0.001, 0.04, (0.0, 0.03, 0.01)))["pass"]   # CI crosses 0
    assert not ga.criterion(_table(0.02, 0.005, 0.03, (-0.05, 0.06, 0.03)))["pass"]  # a stratum below -.02
    assert ga.criterion(_table(0.02, 0.005, 0.03, (-0.02, 0.03, 0.01)))["pass"]      # boundary -.02 is allowed


def test_verdict_table():
    ok = lambda lo, hi, p: {"pass": p, "ci": [lo, hi], "difference": 0.0,
                            "strata_points": {s: 0.0 for s in ga.THREE}}
    assert ga.verdict(ok(.005, .03, True), ok(-.01, .02, False))["verdict"] == "GEO_FUSION_PROMISING"
    assert ga.verdict(ok(-.01, .02, False), ok(.005, .03, True))["verdict"] == "GEO_SINGLE_PROMISING"
    assert ga.verdict(ok(-.01, .02, False), ok(-.02, .03, False))["verdict"] == "GEO_NO_GAIN"
    assert ga.verdict(ok(-.05, -.01, False), ok(-.04, -.00, False))["verdict"] == "GEO_HARMFUL"
    assert ga.verdict(ok(-.01, 0.0, False), ok(-.03, -.01, False))["verdict"] == "NO_LISTED_ROW"


def test_verdict_geo_a1_positive_small_and_priority():
    p1 = ga.criterion(_table(.008, .001, .02, (0.0, 0.01, 0.0)))
    p2 = ga.criterion(_table(-.005, -.02, .01, (0.0, 0.01, 0.0)))
    got = ga.verdict(p1, p2)
    assert got["verdict"] == "GEO_POSITIVE_SMALL"
    assert got["flags"]["positive_small_arms"] == ["G3"]

    # GEO_FUSION_PROMISING and GEO_SINGLE_PROMISING outrank GEO_POSITIVE_SMALL.
    assert ga.verdict(ga.criterion(_table(.02, .001, .03, (0.0, 0.01, 0.0))), p2)["verdict"] == "GEO_FUSION_PROMISING"
    passing_p2 = ga.criterion(_table(.02, .001, .03, (0.0, 0.01, 0.0)))
    p1_small = ga.criterion(_table(.008, .001, .02, (0.0, 0.01, 0.0)))
    p2_precedence = ga.verdict(p1_small, passing_p2)
    assert p2_precedence["verdict"] == "GEO_SINGLE_PROMISING"
    assert p2_precedence["flags"]["positive_small_arms"] == []

    p1_stratum_failure = ga.criterion(_table(.015, .001, .02, (-.03, 0.01, 0.0)))
    assert ga.verdict(p1_stratum_failure, p2)["flags"]["positive_small_arms"] == ["G3"]

    p1_inconclusive = ga.criterion(_table(-.005, -.01, .01, (0.0, 0.01, 0.0)))
    p2_small = ga.criterion(_table(.008, .001, .02, (0.0, 0.01, 0.0)))
    assert ga.verdict(p1_inconclusive, p2_small)["flags"]["positive_small_arms"] == ["G1"]


def test_bootstrap_is_deterministic_and_centered():
    values = np.random.default_rng(3).normal(0.05, 0.1, size=120)
    first, second = ga.bootstrap_mean_ci(values), ga.bootstrap_mean_ci(values)
    assert first == second and first[0] < values.mean() < first[1]
