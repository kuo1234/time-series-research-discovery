import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import guides as g


def test_matched_support_value_is_the_recorded_one():
    assert g.matched_lw() == g.LW
    s = g.kernel_supports(g.LW)
    assert abs(s["MORLET"]["mean_eff99"] - s["STFT"]["mean_eff99"]) <= 1.0


def test_supports_are_actual_not_nominal():
    s = g.kernel_supports(g.LW)
    # morlet spans grow with the period, stft is fixed
    assert s["MORLET"]["span"] == sorted(s["MORLET"]["span"]) and len(set(s["MORLET"]["span"])) == 4
    assert set(s["STFT"]["span"]) == {g.LW}


def test_scale_free():
    rng = np.random.default_rng(0)
    z = np.cumsum(rng.normal(size=g.T)) * 0.01 + 0.5
    for name in g.GUIDES[1:]:
        a = g.series_guide(z, name)
        b = g.series_guide(3.0 * z + 7.0, name)
        assert np.allclose(a, b, atol=1e-5), name     # energy features of a zero-DC-gain kernel scale linearly -> ratio invariant
    assert g.series_guide(z, "RAWD").shape == (21, 15, 32)


def test_alignment_and_frequency_selectivity():
    t = np.arange(g.T)
    z = 0.5 + 0.2 * np.sin(2 * np.pi * t / 16.0)
    z[600:700] = 0.5 + 0.2 * np.sin(2 * np.pi * t[600:700] / 8.0)
    for name in ("STFT", "MORLET"):
        f = g.window_features(z[480:720], name, g.series_reference(z, name))        # window starting at 480
        # period-8 channel (index 1) is raised inside points 600-700 (window idx 120-220), period-16 (idx 2) is lower there
        assert f[140:180, 1].mean() > f[10:60, 1].mean() + 0.3
        assert f[140:180, 2].mean() < f[10:60, 2].mean()


def test_view_layout_matches_columns():
    z = np.random.default_rng(1).normal(size=g.T) * 0.1 + 0.5
    G = g.series_guide(z, "RAWD")
    f = g.window_features(z[60:300], "RAWD", g.series_reference(z, "RAWD"))
    assert np.allclose(G[1, 3], f[48:64].reshape(-1), atol=1e-6)                   # view 1 starts at 60, column 3 = points 48..63 of the window
