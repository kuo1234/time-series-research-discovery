import importlib.util
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).parents[1] / "experiments" / "igad_g0" / "run_g0.py"
spec = importlib.util.spec_from_file_location("run_g0", SCRIPT)
g0 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g0)


def test_full_fft_sampling_uses_real_projection_and_finite_values():
    for length in (31, 32):
        x = np.random.default_rng(4).normal(size=(8, length, 2))
        z, _ = g0.sample_frequency(g0.fft_batch(x), 3, "M0", np.random.default_rng(2))
        y = np.fft.ifft(z, axis=1).real
        assert y.shape == (3, length, 2)
        assert np.isfinite(y).all()
        assert not np.allclose(z[:, 1], np.conj(z[:, -1]))
        indices = (-np.arange(length)) % length
        projected = (z + np.conj(z[:,indices,:]))/2
        assert np.allclose(np.fft.fft(y,axis=1), projected)
        assert np.allclose(projected[:,0,:], z[:,0,:].real)
        if length%2==0:
            assert np.allclose(projected[:,length//2,:], z[:,length//2,:].real)


def test_sampler_shapes_reproducibility_and_psd_covariance():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(32, 32, 3))
    f = g0.fft_batch(x)
    for method in ("M0", "M1", "M2", "M3"):
        a, d = g0.sample_frequency(f, 2, method, np.random.default_rng(9))
        b, _ = g0.sample_frequency(f, 2, method, np.random.default_rng(9))
        assert a.shape == (2, 32, 3)
        assert np.allclose(a, b)
        assert np.isfinite(np.fft.ifft(a, axis=1).real).all()
        assert d["min_cov_eigenvalue"] is None or d["min_cov_eigenvalue"] > 0
        assert not np.allclose(a[0],a[1])


def test_synthetic_generator_reproducible_without_labels():
    a = g0.generate(np.random.default_rng(1), 12, 64, 3, "lagged", .5, 3, .6)
    b = g0.generate(np.random.default_rng(1), 12, 64, 3, "lagged", .5, 3, .6)
    assert a.shape == (12, 64, 3)
    assert np.array_equal(a, b)


def test_coupling_strength_does_not_change_marginal_variance_by_design():
    weak = g0.generate(np.random.default_rng(3), 256, 128, 3, "lagged", .3, 4, .6)
    strong = g0.generate(np.random.default_rng(3), 256, 128, 3, "lagged", .8, 4, .6)
    assert np.all(np.abs(weak.var((0,1))-strong.var((0,1))) < .08)
    assert np.all(np.abs(strong.var((0,1))-1) < .12)


def test_shared_phase_preserves_each_selected_sample_cross_spectrum():
    x = np.random.default_rng(12).normal(size=(8, 32, 3))
    f = g0.fft_batch(x)
    z, _ = g0.sample_frequency(f, 2, "M3", np.random.default_rng(5))
    for j in range(2):
        yf = np.fft.rfft(np.fft.ifft(z[j], axis=0).real, axis=0)
        # Each M3 draw uses one original training example and multiplies all
        # channels by the same per-frequency phase, so cross spectra persist.
        found = False
        sampled = z[j, :17]
        cross1 = sampled[1:16, 0] * np.conj(sampled[1:16, 1])
        found = any(np.allclose(f[i, 1:16, 0] * np.conj(f[i, 1:16, 1]), cross1) for i in range(len(x)))
        assert found
        assert np.allclose(z[j, 0], f[np.argmin([np.linalg.norm(z[j, 0]-f[i, 0]) for i in range(len(x))]),0])
