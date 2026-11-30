"""Unit tests for the R6-B helpers (no data files needed except the pinned vendor dir).

run: R6B_VENDOR=<main>/research/i96_r1_temporal_refinement_2026_11_27/code/vendor_i94 python -m pytest -q tests/test_r6b.py
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import r6b_data as rd  # noqa: E402
import r6b_phaseB as pB  # noqa: E402
import r6b_phaseC as pC  # noqa: E402

VENDOR = os.environ.get("R6B_VENDOR", str(Path(__file__).resolve().parents[2] / "i96_r1_temporal_refinement_2026_11_27/code/vendor_i94"))


@pytest.fixture(scope="module")
def vend():
    return rd.import_vendor(VENDOR)


def test_pooled_tau_matches_evaluator(vend):
    _, ev = vend
    rng = np.random.default_rng(0)
    cal = [rng.normal(size=1440) for _ in range(7)]
    for a in (0.005, 0.01, 0.02):
        assert rd.pooled_tau(cal, a) == ev.calibrate_threshold(cal, a)["tau"]


def test_series_tau_strict_rule():
    v = np.arange(1000, dtype=float)
    t = rd.series_tau(v, 0.01)
    assert (v > t).mean() <= 0.01 and (v >= t).mean() > 0.01


def test_proxies_label_free_invariance():
    rng = np.random.default_rng(1)
    x = np.cumsum(rng.normal(size=1440)) + 0.01 * np.arange(1440)
    p = rd.proxies(x)
    q = rd.proxies(3.7 * x - 12.0)                       # affine invariance
    for k in p:
        assert np.isclose(p[k], q[k], rtol=1e-10)
    assert np.isnan(rd.proxies(np.ones(1440))["c1"])    # near-constant guard


def test_c3_tracks_long_event_while_c1_does_not():
    rng = np.random.default_rng(2)
    x = rng.normal(size=1440)
    y = x.copy()
    y[600:728] += 30.0                                   # long strong shift (128 pts, 8.9% of series)
    assert rd.proxies(y)["c3"] > 3 * rd.proxies(x)["c3"]
    assert rd.proxies(y)["c1"] < 1.5                     # quantile range absorbs a long event (documented limitation)


def test_bg_mask():
    lab = {"events": [{"start": 100, "end": 104, "cls": "weak"}]}
    m = rd.bg_mask(lab, 8, n=300)
    assert not m[92:112].any() and m[91] and m[112]


def _upstream_sliding_flags(scores, alpha):          # verbatim logic of VLM4TS@0be0fc5 evaluation_utils (sliding, mean)
    from scipy.stats import norm
    T = len(scores)
    z = norm.ppf(1 - alpha)
    flags = np.zeros(T, bool)
    win, step = max(1, T // 3), max(1, T // 10)
    for start in range(0, T, step):
        end = min(start + win, T)
        seg = scores[start:end]
        flags[start:end] |= seg > seg.mean() + z * seg.std()
    return flags


def test_slide_tau_equals_upstream():
    rng = np.random.default_rng(3)
    for _ in range(5):
        s = rng.gamma(2.0, size=1440)
        s[700:760] += 4
        assert np.array_equal(s - pC.slide_tau(s, 0.01) > 0, _upstream_sliding_flags(s, 0.01))


def test_tcrc_equals_pooled_for_equal_lengths():
    rng = np.random.default_rng(4)
    cal = [rng.gamma(2.0, size=1440) * (1 + i / 5) for i in range(10)]
    t = pC.tcrc(cal, 0.01)
    assert np.mean([(c > t).mean() for c in cal]) <= 0.01
    assert t == rd.pooled_tau(cal, 0.01)


def test_fit_bin_shrinkage_and_support():
    c = np.linspace(0, 1, 60)
    y = np.where(c > 0.5, 2.0, 0.0)
    m = pB.fit_bin(c, y)
    p, out = pB.pred_bin(m, np.array([0.1, 0.9, 2.0, np.nan]))
    assert p[0] < 0.5 < 1.5 < p[1]                       # shrunk toward the mean but separated
    assert list(out) == [False, False, True, True]


def test_heldout_never_trains_on_test_base():
    d = pd.DataFrame({"base": np.repeat(list("abc"), 20), "gen": "G", "cond": "x", "kind": "S", "strong": "T", "pos": None,
                      "c1": np.tile(np.linspace(0, 1, 20), 3), "y": np.r_[np.zeros(20), np.zeros(20), np.full(20, 9.0)]})
    h = pB.heldout(d, "c1", "LOBO")
    assert np.allclose(h[h.base == "c"].pred_const, 0.0)
