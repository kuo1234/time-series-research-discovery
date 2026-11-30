"""Matched-grid P1 reference constraints, before time projection and stitching."""
from numbers import Integral

import torch


def _unit_tokens(grid, branch):
    grid = grid.float()
    norm = torch.linalg.vector_norm(grid, dim=-1, keepdim=True)
    valid = torch.isfinite(norm) & (norm > 0)
    if not valid.all():
        view, row, col = (~valid.squeeze(-1)).nonzero()[0].tolist()
        raise ValueError(
            f"{branch}: zero or nonfinite float32 norm at view={view}, row={row}, col={col}"
        )
    return (grid / norm).flatten(1, 2)


@torch.no_grad()
def match(global_fine, tile, eligible, k=3, chunk=1):
    """Score same-shaped [views, rows, cols, features] grids in float32.

    ``eligible[i]`` lists distinct reference views for query view i; the caller
    supplies the window-disjoint policy. There must be at least k per query.
    ``chunk`` limits the number of query views in the temporary pairwise matrices.
    Return three [views, rows, cols] grids and the per-view D_J - D_I gap
    [views, rows, cols, views], with NaN for ineligible pairs.
    """
    if global_fine.ndim != 4 or global_fine.shape != tile.shape or not all(global_fine.shape):
        raise ValueError("expected two nonempty, same-shaped [views, rows, cols, features] grids")
    if global_fine.device != tile.device:
        raise ValueError("global_fine and tile must be on the same device")
    if not global_fine.is_floating_point() or not tile.is_floating_point():
        raise ValueError("global_fine and tile must be floating-point tensors")
    if not isinstance(k, Integral) or k < 1 or not isinstance(chunk, Integral) or chunk < 1:
        raise ValueError("k and chunk must be positive integers")

    views, rows, cols, features = global_fine.shape
    if len(eligible) != views:
        raise ValueError("expected one eligibility list per query view")
    for i, refs in enumerate(eligible):
        if any(not isinstance(j, Integral) or not 0 <= j < views for j in refs):
            raise ValueError(f"query view {i} has an invalid reference index")
        if len(set(refs)) != len(refs) or len(refs) < k:
            raise ValueError(f"query view {i} must have distinct references and at least k={k}")

    tokens = rows * cols
    device = global_fine.device
    arms = ("INDEP_VIEW", "SHARED_VIEW", "SHARED_TOKEN")
    scores = {arm: torch.empty((views, tokens), dtype=torch.float32, device=device) for arm in arms}
    view_gap = torch.full((views, tokens, views), torch.nan, dtype=torch.float32, device=device)
    with torch.autocast(device.type, enabled=False):
        global_tokens = _unit_tokens(global_fine, "global_fine").reshape(-1, features)
        tile_tokens = _unit_tokens(tile, "tile").reshape(-1, features)
        for start in range(0, views, chunk):
            stop = min(start + chunk, views)
            query = slice(start * tokens, stop * tokens)
            block_shape = (stop - start, tokens, views, tokens)
            global_d = (global_tokens[query] @ global_tokens.T).view(block_shape)
            tile_d = (tile_tokens[query] @ tile_tokens.T).view(block_shape)
            global_d.mul_(-0.5).add_(0.5)
            tile_d.mul_(-0.5).add_(0.5)

            global_min = global_d.amin(dim=-1)
            tile_min = tile_d.amin(dim=-1)
            global_d.add_(tile_d).mul_(0.5)
            del tile_d
            joint_min = global_d.amin(dim=-1)
            del global_d

            for ii, i in enumerate(range(start, stop)):
                refs = eligible[i]
                g = global_min[ii][:, refs]
                t = tile_min[ii][:, refs]
                shared_view = 0.5 * (g + t)
                shared_token = joint_min[ii][:, refs]
                scores["INDEP_VIEW"][i] = 0.5 * (g.kthvalue(k).values + t.kthvalue(k).values)
                scores["SHARED_VIEW"][i] = shared_view.kthvalue(k).values
                scores["SHARED_TOKEN"][i] = shared_token.kthvalue(k).values
                view_gap[i][:, refs] = shared_token - shared_view

    return (
        {arm: score.view(views, rows, cols) for arm, score in scores.items()},
        view_gap.view(views, rows, cols, views),
    )
