"""Tests for I102.  Unit tests run anywhere (numpy/pandas); parity tests need the P1 token cache (TEA_P1_RUN) and the
upstream VLM4TS source (TEA_VLM4TS_SRC) and are skipped otherwise."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1] / "code"
sys.path.insert(0, str(HERE))

import tea_attr as ta  # noqa: E402


def test_partner():
    assert ta.partner("S|SPIKE4_a5|FAR") == "N0"
    assert ta.partner("WS|SHIFT32_a0.4|SHIFT128_a3|SAME") == "W|SHIFT32_a0.4"
    assert ta.partner("W|SPIKE4_a0.4") is None and ta.partner("N0") is None


def test_stitch_equals_mean_of_time_projection():
    rng = np.random.default_rng(0)
    v = rng.normal(size=(21, 240))
    assert np.allclose(ta.stitch(v), np.nanmean(ta.to_time(v), 0))
    assert (np.isfinite(ta.to_time(v)).sum(0) == ta.COVER.sum(0)).all()


def test_regions_and_exposure():
    lab = {"events": [{"cls": "strong", "start": 400, "end": 528}, {"cls": "weak", "start": 700, "end": 704}]}
    m, E = ta.region_masks(lab)
    assert not m["HALO"][400:528].any() and not m["HALO"][692:712].any()
    assert m["H1"][540] and not m["HALO"][530] and m["H2"][600] and m["H3"][760] and m["FAR"][1000]
    assert E.tolist() == [ta.STARTS[i] < 528 and ta.STARTS[i] + 240 > 400 for i in range(21)]
    # binned regions are disjoint
    assert not (m["H1"] & m["H2"]).any() and not (m["H3"] & m["FAR"]).any()


def test_additive_decomposition_identity():
    rng = np.random.default_rng(1)
    s_cc, s_pp, s_cp, s_pc = rng.normal(size=(4, 1440))
    tot, Q, R = s_cc - s_pp, s_cp - s_pp, s_pc - s_pp
    assert np.allclose(Q + R + (tot - Q - R), tot)


P1 = os.environ.get("TEA_P1_RUN")


@pytest.mark.skipif(not P1, reason="needs the P1 token cache (TEA_P1_RUN)")
def test_self_parity_with_sealed_scores():
    import torch
    import tea_core as tc
    z = dict(np.load(Path(P1) / "tokens" / "009.npz"))
    rep = np.load(Path(P1) / "replay" / "009.npz")
    v = tc.window_vectors(z, z)
    for a in ("BASE_P", "TILE_P", "JOINT_P"):
        assert np.abs(tc.stitch(v[a]) - rep[a]).max() < 1e-6
    ref = tc.lmp_reference_stitched(torch.as_tensor(z["global"]).reshape(21, 225, -1))
    assert np.abs(tc.stitch(v["LMP_OEWK"]) - ref["OEWK"]).max() < 1e-12
    assert np.abs(tc.stitch(v["LMP_M0"]) - ref["M0"]).max() < 1e-12


@pytest.mark.skipif(not P1, reason="needs the P1 token cache (TEA_P1_RUN)")
def test_rule_sets():
    import tea_core as tc
    o, a = tc.rule_sets("OEWK"), tc.rule_sets("ALLJ")
    for i in range(21):
        assert all(abs(i - j) > 3 for j in o[i]) and set(o[i]) <= set(a[i]) and i not in a[i]
        assert all(tc.STARTS[i] + 240 <= tc.STARTS[j] or tc.STARTS[j] + 240 <= tc.STARTS[i] for j in o[i])
