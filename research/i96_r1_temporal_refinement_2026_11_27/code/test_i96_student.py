"""Time-alignment contracts of the R1 decoder inputs (torch only, no model weights)."""
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import i96_core as core  # noqa: E402
import i96_student as st  # noqa: E402


def test_guide_local_patch_is_centred_on_fine_column():
    zw = np.arange(240, dtype=np.float32)[None] / 15.0          # value = point index (in row units after *15)
    g = st.guide_features(zw)                                  # [1,15,60,92]
    assert g.shape == (1, 15, 60, 92)
    rc = st.ROW_CENTRE * 15.0
    for c in (3, 20, 41):
        loc = g[0, 0, c, :st.LOCAL].numpy() + rc[0]
        assert np.allclose(loc[14:18], np.arange(4 * c, 4 * c + 4))        # the 4 points the fine cell spans
        til = g[0, 0, c, st.LOCAL:].numpy() + rc[0]
        q = c // 15
        assert np.allclose(til, np.arange(60 * q, 60 * q + 60))           # its zoom tile


def test_guide_shift_and_edge_padding():
    zw = np.arange(240, dtype=np.float32)[None] / 15.0
    rc = st.ROW_CENTRE[0] * 15.0
    g0, g8 = st.guide_features(zw), st.guide_features(zw, shift=8)
    assert np.allclose(g8[0, 0, 10, 14:18].numpy() + rc, np.arange(48, 52))
    assert np.allclose(g0[0, 0, 0, :14].numpy() + rc, 0.0)                 # left edge padded with the first value
    assert np.allclose(g0[0, 0, 59, 18:st.LOCAL].numpy() + rc, 239.0)      # right edge padded with the last value


def test_guide_rows_are_relative_to_row_centre():
    zw = np.full((1, 240), 0.5, np.float32)
    g = st.guide_features(zw)[0, :, 0, 0].numpy()
    assert np.allclose(g, (0.5 - st.ROW_CENTRE) * 15.0)
    assert np.argmin(np.abs(g)) == 7                                      # y=0.5 sits on the middle token row


def test_coarse_fine_equals_tint_interpolation():
    P = torch.randn(2, 15, 15, 4)
    a = st.coarse_fine(P)
    b = core.interp_cols(P, core.coarse_centres(), core.tile_centres())
    assert torch.equal(a, b) and a.shape == (2, 15, 60, 4)


@pytest.mark.parametrize("variant", st.VARIANTS)
def test_variants_equal_capacity_and_input_ablation(variant):
    m = st.Refiner(variant, D=16, H=32)
    n = sum(p.numel() for p in m.parameters())
    assert n == sum(p.numel() for p in st.Refiner("FULL", D=16, H=32).parameters())
    cf = torch.randn(1, 15, 60, 16)
    g1, g2 = torch.randn(1, 15, 60, 92), torch.randn(1, 15, 60, 92)
    with torch.no_grad():
        same_guide = torch.allclose(m(cf, g1), m(cf, g2))
        same_coarse = torch.allclose(m(cf, g1) - (cf if variant != "GUIDE" else 0), m(cf * 3, g1) - (cf * 3 if variant != "GUIDE" else 0))
    assert same_guide == (variant == "COARSE")
    assert same_coarse == (variant == "GUIDE")


def test_stitch_default_length_follows_starts():
    starts = [0, 60, 120]
    v = core.stitch(np.ones((3, 240)), starts)
    assert v.shape == (360,) and np.allclose(v, 1.0)


def test_jbu_is_convex_and_reduces_to_spatial_weights_on_constant_guide():
    import stageD_jbu as D
    P = torch.randn(2, 15, 15, 8)
    zw = np.random.default_rng(0).random((2, 240)).astype(np.float32)
    g1, h1, g2, h2 = D.guides(zw)
    assert g2.shape == (2, 15, 60) and h2.shape == (2, 15, 15)
    ones = torch.ones(2, 15, 15, 8)
    assert torch.allclose(D.jbu(ones, g2, h2, 0.25), torch.ones(2, 15, 60, 8), atol=1e-5)    # convex combination
    flat = D.jbu(P, np.zeros((2, 60)), np.zeros((2, 15)), 0.05)                               # constant guide -> spatial only
    pc, qj = core.tile_centres(), core.coarse_centres()
    w = np.exp(-(pc[:, None] - qj[None, :]) ** 2 / (2 * 16.0 ** 2)) * (np.abs(pc[:, None] - qj[None, :]) <= 40)
    w = w / w.sum(1, keepdims=True)
    ref = torch.einsum("cj,nrjd->nrcd", torch.as_tensor(w, dtype=torch.float32), P)
    assert torch.allclose(flat, ref, atol=1e-5)
