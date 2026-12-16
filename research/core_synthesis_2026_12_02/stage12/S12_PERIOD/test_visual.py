import tempfile
from pathlib import Path

import numpy as np
from scipy.signal import detrend
from visual import b0, s4, HARNESS, plan, prefix_normalize, prefix_pcw, render, stitch


def synthetic():
    rng = np.random.default_rng(799)
    with tempfile.TemporaryDirectory() as tmp:
        x = rng.uniform(size=900)
        _, original = s4.render_views(x, lambda z: z, None, .1, Path(tmp))
        starts = np.arange(0, 661, 60)
        assert np.array_equal(original, next(render(x, 240, starts))[1])
        spike = np.zeros(868)
        spike[433] = 1
        im = next(render(spike, 868, [0]))[1]
        assert im[0, 0, 80:160, 118:122].min() < .9
        for w in [60, 173, 240, 868]:
            grid = np.tile(np.arange(15, dtype=np.float32), (1, 15))
            v = stitch(grid, np.array([0]), w, w, "cpu")
            np.testing.assert_allclose(v, np.clip((np.arange(w)+.5)*15/w-.5, 0, 14), atol=4e-6)
            s = np.arange(0, 1200, 60)
            assert np.array_equal(b0.legal_reference_mask(s, 0, np.arange(len(s)), w), s >= w)
        g = rng.normal(size=(len(starts), 225)).astype(np.float32)
        assert np.array_equal(stitch(g, starts, 915, 240, "cpu"),
                              b0.patch_grids_to_official_points(g, starts, 915, HARNESS))
        s, q, fit, refs = plan(900, 600, 173, True)
        assert max(s[refs])+173 <= 600 < s[fit]+173 and q == fit
        assert plan(900, 300, 240, True) is None
        t = rng.normal(size=(len(s), 9, 8)).astype(np.float32)
        a = prefix_pcw(t, fit, Path(tmp)/"a.npy", "cpu")
        t[fit:] += 1000
        b = prefix_pcw(t, fit, Path(tmp)/"b.npy", "cpu")
        assert np.array_equal(a[:fit], b[:fit])
        np.testing.assert_allclose(a[:fit], b0.fit_pcw(t[:fit]), atol=1e-6)
        z = prefix_normalize(x, 600)
        x[600:] = 1e6
        assert np.array_equal(z[:600], prefix_normalize(x, 600)[:600])
        r = detrend(x[:600])
        np.testing.assert_allclose(z[:600], (r-r.min())/np.ptp(r), atol=1e-12)
    print("CPU_SMOKE_PASS")


if __name__ == "__main__":
    synthetic()
