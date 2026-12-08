#!/usr/bin/env python3
"""Small label-free CPU tests for the MuSc time-series port."""
from __future__ import annotations

import numpy as np
import torch
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

import lab
import e20_equal_count as e20
from musc_ts import _metric_worker, lnamd_embed, oe_stats, rescore_rscin, sha256_scores


def main():
    torch.set_num_threads(2)
    rng = np.random.default_rng(202712071605)
    z = rng.normal(size=(7, 225, 16)).astype(np.float32)
    allowed = np.ones((7, 7), dtype=bool)
    starts = np.arange(7) * 240
    allowed[np.abs(starts[:, None] - starts[None, :]) < 240] = False
    refs = np.arange(7)

    actual = oe_stats(z, z[refs], allowed, torch, "cpu", batch_size=4)
    expected = e20.dist_stats(z, z[refs], allowed)
    for stat in ("k3", "x30"):
        np.testing.assert_allclose(actual[stat], expected[stat], atol=1e-6, rtol=1e-6)

    for radius in (1, 3, 5):
        emb = lnamd_embed(z, radius, torch, "cpu")
        chunked = lnamd_embed(z, radius, torch, "cpu", chunk_size=2)
        assert emb.shape == z.shape
        assert np.isfinite(emb).all()
        norms = np.linalg.norm(emb, axis=-1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-5)
        np.testing.assert_allclose(chunked, emb, atol=1e-6, rtol=1e-6)

    if torch.cuda.is_available():
        # Match the production ViT token dimension and verify CUDA chunking
        # preserves the CPU reference math on every LNAMD neighborhood size.
        wide = rng.normal(size=(2, 225, 896)).astype(np.float32)
        for radius in (1, 3, 5):
            cpu = lnamd_embed(wide, radius, torch, "cpu")
            cuda = lnamd_embed(wide, radius, torch, "cuda", chunk_size=1)
            np.testing.assert_allclose(cuda, cpu, atol=2e-6, rtol=2e-6)

    grid = rng.random((7, 225), dtype=np.float32)
    image_features = rng.normal(size=(7, 16)).astype(np.float32)
    score, diag = rescore_rscin(grid, image_features, starts)
    assert score.shape == (7,)
    assert np.isfinite(score).all()
    assert set(diag) == {"rscin_fallbacks", "rscin_negative_weight_sums"}
    digest = sha256_scores({"b": score.copy(), "a": grid.copy()})
    assert digest == sha256_scores({"a": grid.copy(), "b": score.copy()})
    assert digest != sha256_scores({"a": grid.copy(), "b": score + 1})

    labels = np.zeros(240, dtype=np.int8)
    labels[100:120] = 1
    score_1d = np.linspace(0, 1, len(labels), dtype=np.float32)
    with ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn")) as pool:
        metric = next(pool.map(_metric_worker, [(score_1d, labels)]))
    assert np.isfinite(metric["VUS_PR"]) and np.isfinite(metric["AUC_PR"])
    print("PASS: OEWK k3/x30 parity; LNAMD shapes/norms and CPU/CUDA chunk parity; RsCIN finite; spawn metric worker tuple dispatch")


if __name__ == "__main__":
    main()
