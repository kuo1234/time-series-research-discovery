"""Contract tests for i96_core.  Torch-only tests run anywhere torch exists; model tests need I96_SRC / I96_WEIGHTS (kuo)."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import i96_core as core  # noqa: E402

SRC, WEIGHTS = os.environ.get("I96_SRC"), os.environ.get("I96_WEIGHTS")
needs_model = pytest.mark.skipif(not (SRC and WEIGHTS), reason="needs I96_SRC/I96_WEIGHTS")


def _upstream_mu():
    sys.path.insert(0, SRC)
    import models.model_utils as mu
    return mu


@needs_model
def test_coarse_projection_equals_upstream_stitch():
    mu = _upstream_mu()
    g = torch.Generator().manual_seed(0)
    S = torch.rand(21, 15, 15, generator=g, dtype=torch.float32)
    up = torch.nn.functional.interpolate(S.unsqueeze(1), size=(240, 240), mode="bilinear").squeeze(1).numpy()
    ref = mu.stitch_anomaly_maps(up, 4, 0.25)
    mine = core.stitch(core.grid_to_window_vectors(S, core.coarse_centres()).numpy(), core.STARTS60)
    assert np.max(np.abs(ref - mine)) < 1e-6


def test_oewk_matches_independent_numpy():
    rng = np.random.default_rng(1)
    starts = core.STARTS60
    Z = rng.standard_normal((21, 30, 8)).astype(np.float32)
    Z[1] = Z[0]
    got = core.oewk(torch.from_numpy(Z), core.disjoint_sets(starts)).numpy()
    z = Z / np.linalg.norm(Z, axis=-1, keepdims=True)
    for i in range(21):
        d = [0.5 * (1 - (z[i] @ z[j].T).max(1)) for j in range(21) if abs(starts[i] - starts[j]) >= 240]
        ref = np.sort(np.stack(d, 1), 1)[:, 2]
        assert np.max(np.abs(ref - got[i])) < 1e-5
    assert got[0].min() > 0.05          # overlapping exact copy (view 1) is not visible to view 0


def test_disjoint_sets_equal_pipeline_overlap_rule():
    V = core.disjoint_sets(core.STARTS60)
    for i in range(21):
        assert V[i] == [j for j in range(21) if abs(i - j) > 3]


@pytest.mark.parametrize("j", [0, 7, 31, 59])
def test_tile_column_time_alignment(j):
    S = torch.zeros(1, 15, 60)
    S[:, :, j] = 1.0
    v = core.grid_to_window_vectors(S, core.tile_centres())[0].numpy()
    peak = set(np.nonzero(v >= v.max() - 1e-12)[0].tolist())
    assert peak and peak <= {4 * j, 4 * j + 1, 4 * j + 2, 4 * j + 3}  # peak sits on the 4 px the token spans (edges clamp)
    assert np.nonzero(v >= 0.5)[0].min() >= 4 * j - 2 and np.nonzero(v >= 0.5)[0].max() <= 4 * j + 5


def test_tiles_of_and_assemble_are_time_aligned():
    img = np.tile(np.arange(240, dtype=np.int64), (240, 1))           # pixel value = column index
    tl = core.tiles_of(img)
    for q, t in enumerate(tl):
        assert t.shape == (240, 240)
        assert (t[0, ::4] == np.arange(60 * q, 60 * q + 60)).all()
    # token (q, c) of a tile spans tile pixels [16c, 16c+16) = window pixels [60q+4c, 60q+4c+4)
    tok = torch.zeros(4, 15, 15, 1)
    for q in range(4):
        for c in range(15):
            tok[q, :, c, 0] = tl[q][0, 16 * c:16 * c + 16].mean()
    G = core.assemble_tiles(tok, 1)[0, 0, :, 0].numpy()
    assert np.allclose(G, core.tile_centres())


def test_stitch_onehot_stride15():
    starts = list(range(0, 1201, 15))
    for t0 in (0, 333, 1439):
        V = np.zeros((len(starts), 240))
        for i, s in enumerate(starts):
            if s <= t0 < s + 240:
                V[i, t0 - s] = 1.0
        v = core.stitch(V, starts)
        assert np.argmax(v) == t0 and (v != 0).sum() == 1 and abs(v.max() - 1) < 1e-12


def test_interp_cols_identity_and_linearity():
    G = torch.arange(15, dtype=torch.float64).view(1, 1, 15).expand(2, 3, 15).clone()
    same = core.interp_cols(G, core.coarse_centres(), core.coarse_centres())
    assert torch.equal(same, G)
    fine = core.interp_cols(G, core.coarse_centres(), core.tile_centres())
    exp = np.clip((core.tile_centres() - 7.5) / 16, 0, 14)
    assert np.allclose(fine[0, 0].numpy(), exp)


@needs_model
def test_encoder_stride16_equals_encode_image_and_r5_shapes():
    import i94_pipeline as pl
    enc = core.Encoder(WEIGHTS, device="cuda" if torch.cuda.is_available() else "cpu", bs=8)
    x = np.sin(np.linspace(0, 12, 1440))
    z = pl.Own()(x)
    imgs = np.stack([pl.draw(z[s:s + 240], s) for s in core.STARTS60[:4]])
    ref = enc.reference_tokens(imgs).cpu()
    got = enc.tokens(imgs)[12].reshape(4, 225, -1).cpu()
    assert float((ref - got).abs().max()) < 1e-4
    for s, C in ((8, 29), (4, 57)):
        assert enc.tokens(imgs[:1], stride_w=s)[12].shape == (1, 15, C, 896)
