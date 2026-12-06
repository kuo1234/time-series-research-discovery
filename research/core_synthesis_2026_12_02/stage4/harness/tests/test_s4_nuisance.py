"""CPU regression tests for the E6 view-nuisance covariance contract."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import s4_vit4ts as s4  # noqa: E402
from s4_nuisance import fit_nuisance_covariance, transform_tokens  # noqa: E402


def reference_nuisance_cov(
    tokens: np.ndarray, starts: np.ndarray, max_pairs: int = 200_000
) -> tuple[np.ndarray, int]:
    n, _, dim = tokens.shape
    z = tokens.reshape(n, 15, 15, dim).astype(np.float64)
    diffs = []
    for j in (1, 2, 3):
        offset = j * 60 / 16
        i0 = int(np.floor(offset))
        f = offset - i0
        cmax = 14 - i0 - (1 if f > 0 else 0)
        if cmax < 0 or n <= j:
            continue
        columns = np.arange(cmax + 1)
        pairs = np.where(starts[j:] - starts[:-j] == j * 60)[0]
        a = z[j:][pairs][:, :, columns, :]
        before = z[:-j][pairs]
        b = ((1 - f) * before[:, :, columns + i0, :]
             + f * before[:, :, np.minimum(columns + i0 + 1, 14), :])
        diffs.append((a - b).reshape(-1, dim))
    delta = np.concatenate(diffs)
    total = len(delta)
    if len(delta) > max_pairs:
        delta = delta[np.random.default_rng(0).choice(len(delta), max_pairs, replace=False)]
    return delta.T @ delta / len(delta) / 2, total


def test_covariance_sampling_trace_and_inverse_sqrt_match_e6() -> None:
    rng = np.random.default_rng(712)
    tokens = rng.normal(size=(8, 225, 6)).astype(np.float32)
    # Include a final off-grid view: only exact j*60 separations may pair.
    starts = np.asarray([0, 60, 120, 180, 241, 300, 360, 420])
    expected, available = reference_nuisance_cov(tokens, starts, max_pairs=300)

    covariance, inverse_sqrt, mean, stats = fit_nuisance_covariance(
        tokens, starts, max_pairs=300, batch_pairs=73, device="cpu"
    )
    np.testing.assert_allclose(covariance, expected, rtol=1e-12, atol=1e-12)

    assert stats["nuisance_pair_count"] == stats["nuisance_pair_sample_count"] == 300
    assert stats["nuisance_pair_available_count"] == available == 1380
    x = tokens.reshape(-1, tokens.shape[-1]).astype(np.float64)
    sample = x[np.random.default_rng(1).choice(len(x), min(len(x), 50_000), replace=False)]
    expected_ratio = np.trace(expected) / np.trace(np.cov(sample.T))
    np.testing.assert_allclose(stats["nuis_trace_ratio"], expected_ratio, rtol=1e-12)
    np.testing.assert_allclose(mean, x.mean(axis=0), rtol=1e-12, atol=1e-12)

    shrunk = 0.9 * expected + 0.1 * np.trace(expected) / expected.shape[0] * np.eye(6)
    values, vectors = np.linalg.eigh(shrunk)
    expected_inverse = (vectors * values**-0.5) @ vectors.T
    np.testing.assert_allclose(inverse_sqrt, expected_inverse, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(inverse_sqrt, inverse_sqrt.T, rtol=0, atol=1e-12)


def test_whitener_applies_global_and_position_centering() -> None:
    rng = np.random.default_rng(44)
    tokens = rng.normal(size=(5, 225, 4)).astype(np.float32)
    matrix = np.eye(4) * 2
    global_mean = tokens.astype(np.float64).reshape(-1, 4).mean(axis=0)
    position_mean = tokens.astype(np.float64).mean(axis=0)

    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        global_out = transform_tokens(
            tokens, matrix, root / "global.npy", center="global",
            global_mean=global_mean, device="cpu",
        )
        pos_out = transform_tokens(
            tokens, matrix, root / "position.npy", center="position",
            global_mean=global_mean, device="cpu",
        )
        expected_global = (tokens.astype(np.float64) - global_mean) @ matrix
        expected_pos = (tokens.astype(np.float64) - position_mean) @ matrix
        np.testing.assert_allclose(global_out, expected_global, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(pos_out, expected_pos, rtol=1e-6, atol=1e-6)


def test_both_nuisance_geometries_score_lmp_and_p_only() -> None:
    rng = np.random.default_rng(119)
    n, dim = 7, 8
    raw = rng.normal(size=(n, 225, dim)).astype(np.float32)
    starts = np.arange(n, dtype=np.int64) * 60
    _, inv_sqrt, global_mean, _ = fit_nuisance_covariance(
        raw, starts, device="cpu"
    )
    lmask = torch.arange(225).repeat(169, 1).T
    mmask = torch.arange(225).repeat(196, 1).T

    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        for arm, center in (("NWP", "position"), ("NW", "global")):
            p = transform_tokens(
                raw, inv_sqrt, root / f"{arm}_P.npy", center=center,
                global_mean=global_mean, device="cpu",
            )
            tokens = {
                "P": p,
                "L": s4.pool_tokens_from_positions(
                    p, lmask, root / f"{arm}_L.npy"
                ),
                "M": s4.pool_tokens_from_positions(
                    p, mmask, root / f"{arm}_M.npy"
                ),
            }
            _, views = s4.score_memory_arm(
                tokens, (lmask, mmask), starts, 600, 3,
                np.arange(n), batch_size=2, ref_batch=3, device="cpu",
            )
            assert set(views) == {"LMP", "PONLY"}
            for score in views.values():
                assert score.shape == (n, 240)
                assert np.isfinite(score).all()


if __name__ == "__main__":
    test_covariance_sampling_trace_and_inverse_sqrt_match_e6()
    test_whitener_applies_global_and_position_centering()
    test_both_nuisance_geometries_score_lmp_and_p_only()
    print("view-nuisance covariance CPU regressions: PASS")
