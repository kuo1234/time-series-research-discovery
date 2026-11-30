import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from p1_match import match

sys.path.insert(0, os.environ.get("I96_CODE", str(Path(__file__).resolve().parents[3] / "code")))
import i96_core as core  # noqa: E402


def numpy_match(global_fine, tile, eligible, k):
    g = np.asarray(global_fine, dtype=np.float64)
    t = np.asarray(tile, dtype=np.float64)
    views, rows, cols, features = g.shape
    inputs = [branch.reshape(views, rows * cols, features) for branch in (g, t)]
    normalized = [branch / np.linalg.norm(branch, axis=-1, keepdims=True) for branch in inputs]
    gaps = np.full((views, rows * cols, views), np.nan)
    scores = np.empty((3, views, rows * cols))
    for i, refs in enumerate(eligible):
        for q in range(rows * cols):
            gmins, tmins, shared, joint = [], [], [], []
            for j in refs:
                gdist, tdist = [0.5 * (1 - branch[j] @ branch[i, q]) for branch in normalized]
                gmins.append(gdist.min())
                tmins.append(tdist.min())
                shared.append((gmins[-1] + tmins[-1]) / 2)
                joint.append(((gdist + tdist) / 2).min())
                gaps[i, q, j] = joint[-1] - shared[-1]
            kg, kt, ki, kj = [sorted(values)[k - 1] for values in (gmins, tmins, shared, joint)]
            scores[:, i, q] = [(kg + kt) / 2, ki, kj]
    return scores.reshape(3, views, rows, cols), gaps.reshape(views, rows, cols, views)


@pytest.mark.parametrize("chunk", [1, 2, 4])
def test_numpy_reference_and_excluded_views(chunk):
    generator = torch.Generator().manual_seed(96)
    # A non-contiguous input tests that both grids still use row-major candidate indices.
    g = torch.randn(6, 3, 2, 7, generator=generator, dtype=torch.float64).transpose(1, 2)
    t = torch.randn(6, 2, 3, 7, generator=generator)
    eligible = [[5, 2, 4, 1], [2, 0, 3], [4, 5, 0], [5, 4, 1, 0], [3, 2, 5], [2, 0, 1, 4]]
    expected, expected_gap = numpy_match(g, t, eligible, 3)

    scores, gap = match(g, t, eligible, chunk=chunk)
    assert set(scores) == {"INDEP_VIEW", "SHARED_VIEW", "SHARED_TOKEN"}
    actual = torch.stack([scores[arm] for arm in ("INDEP_VIEW", "SHARED_VIEW", "SHARED_TOKEN")])
    assert actual.dtype == gap.dtype == torch.float32
    np.testing.assert_allclose(actual, expected, atol=2e-7, rtol=0)
    np.testing.assert_allclose(gap, expected_gap, atol=2e-7, rtol=0, equal_nan=True)
    assert (gap[~gap.isnan()] >= -1e-7).all()
    assert (gap > 1e-2).any()  # Minima at different candidate tokens.
    assert (scores["SHARED_TOKEN"] >= scores["SHARED_VIEW"] - 1e-7).all()

    with_excluded, _ = match(g, t, [list(range(6)) for _ in eligible])
    assert not torch.allclose(scores["SHARED_TOKEN"], with_excluded["SHARED_TOKEN"], atol=1e-3)


@pytest.mark.parametrize(
    "g_mins,t_mins,want_v,want_i",
    [
        ([0.0, 0.1, 0.2, 0.9], [0.9, 0.2, 0.1, 0.0], 0.2, 0.45),
        ([0.0, 0.0, 0.9, 0.9], [0.9, 0.9, 0.0, 0.0], 0.9, 0.45),
    ],
)
def test_k3_ties_and_both_orders_of_shared_vs_independent(g_mins, t_mins, want_v, want_i):
    def tokens(distances):
        cos = 1 - 2 * torch.tensor(distances, dtype=torch.float32)
        return torch.stack([cos, (1 - cos.square()).sqrt()], dim=-1).unsqueeze(1)

    g = tokens([[0.0, 0.0]] + [[d, 1.0] for d in g_mins])
    t = tokens([[0.0, 0.0]] + [[1.0, d] for d in t_mins])
    eligible = [[j for j in range(5) if j != i] for i in range(5)]
    scores, gap = match(g, t, eligible)
    torch.testing.assert_close(scores["INDEP_VIEW"][0], torch.full((1, 2), want_v))
    torch.testing.assert_close(scores["SHARED_VIEW"][0], torch.full((1, 2), want_i))
    expected_joint = (1 + torch.minimum(torch.tensor(g_mins), torch.tensor(t_mins))) / 2
    torch.testing.assert_close(scores["SHARED_TOKEN"][0], expected_joint.kthvalue(3).values.expand(1, 2))
    expected_gap = expected_joint - (torch.tensor(g_mins) + torch.tensor(t_mins)) / 2
    torch.testing.assert_close(gap[0, 0, :, 1:], expected_gap.expand(2, 4))


@pytest.mark.parametrize("branch", ["global_fine", "tile"])
@pytest.mark.parametrize("bad", [0.0, float("nan"), float("inf")])
def test_invalid_token_fails_closed(branch, bad):
    patches = {name: torch.ones(4, 2, 3, 7) for name in ("global_fine", "tile")}
    patches[branch][2, 1, 0] = bad
    eligible = [[j for j in range(4) if j != i] for i in range(4)]
    with pytest.raises(ValueError, match=rf"{branch}: zero or nonfinite.*view=2, row=1, col=0"):
        match(**patches, eligible=eligible)


@pytest.mark.parametrize("refs", [[1, 2], [1, 2, 2], [1, 2, 4], [1, 2, -1]])
def test_invalid_eligibility_fails_closed(refs):
    patches = torch.ones(4, 2, 3, 7)
    with pytest.raises(ValueError, match="query view 0"):
        match(patches, patches, [refs, [0, 2, 3], [0, 1, 3], [0, 1, 2]])


def test_joint_original_oewk_grid_and_stitch_parity():
    starts = core.STARTS60[:11]
    views = len(starts)
    eligible = core.disjoint_sets(starts)
    assert eligible == [[j for j in range(views) if abs(i - j) > 3] for i in range(views)]
    generator = torch.Generator().manual_seed(97)
    coarse = torch.randn(views, 15, 15, 8, generator=generator)
    tile = torch.randn(views, 15, 60, 8, generator=generator)
    centres = core.tile_centres()
    fine = core.interp_cols(coarse, core.coarse_centres(), centres)
    original_joint = torch.cat([F.normalize(fine, dim=-1), F.normalize(tile, dim=-1)], dim=-1)
    expected_grid = core.oewk(original_joint.flatten(1, 2), eligible, k=3, chunk=1).reshape(views, 15, 60)
    actual, _ = match(fine, tile, eligible, k=3, chunk=2)
    actual_grid = actual["SHARED_TOKEN"]
    torch.testing.assert_close(actual_grid, expected_grid, atol=2e-7, rtol=0)

    expected_stitched = core.stitch(core.grid_to_window_vectors(expected_grid, centres).numpy(), starts)
    actual_stitched = core.stitch(core.grid_to_window_vectors(actual_grid, centres).numpy(), starts)
    np.testing.assert_allclose(actual_stitched, expected_stitched, atol=2e-7, rtol=0)
