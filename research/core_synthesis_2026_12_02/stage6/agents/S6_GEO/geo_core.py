"""S6_GEO core (PREREG_GEO v1): arms G0-G4, rank fusion, per-sequence pipeline pieces.

New file.  Reused, never edited: stage5/S5_P5 ``rr_features`` (PCW fit/apply, E21-A1 k3/x30 grids),
stage6/S6_E1 ``e1_variants`` (last-layer variants a/b, one shared 11-block pass), kuo ``lab.py``
(renderer, encoder construction, readout).

Arms (all on point scores after ``lab.readout``; x30 primary, k3 descriptive)
  G0  a tokens, PCW fitted on a (within the sequence)  == PCW_x30
  G1  b tokens, PCW state of a (standard geometry)      primary single-path arm
  G2  b tokens, PCW fitted on b itself                  descriptive
  G3  equal-weight (.5/.5) rank fusion of G0 and G1     primary fusion arm
  G4  equal-weight (.5/.5) rank fusion of G0 and G2     descriptive
"""
from __future__ import annotations

import hashlib
from typing import Callable

import numpy as np
from scipy.stats import rankdata

ARMS = ("G0", "G1", "G2", "G3", "G4")
STATS = ("x30", "k3")
FUSION_WEIGHT = 0.5  # fixed by PREREG §2, never tuned
WINDOW, STRIDE = 240, 60
TOKEN_FP16_LIMIT = 6.0e4


def percentile_rank(score: np.ndarray) -> np.ndarray:
    """Within-sequence percentile rank in (0, 1]: average rank / n (ties get the mean rank)."""
    values = np.asarray(score, dtype=np.float64).reshape(-1)
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError("rank input must be a non-empty finite vector")
    return rankdata(values, method="average") / values.size


def rank_fuse(first: np.ndarray, second: np.ndarray, weight: float = FUSION_WEIGHT) -> np.ndarray:
    """Equal-weight mean of the two within-sequence percentile ranks (weight on ``first``)."""
    a, b = np.asarray(first, dtype=np.float64), np.asarray(second, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("fusion inputs must be equal-length vectors")
    return weight * percentile_rank(a) + (1.0 - weight) * percentile_rank(b)


def round_tokens_fp16(tokens: np.ndarray) -> np.ndarray:
    """Mimic the lab token cache contract (float16 storage) so every arm sees the same precision."""
    arr = np.asarray(tokens, dtype=np.float32)
    if not np.isfinite(arr).all() or float(np.max(np.abs(arr))) >= TOKEN_FP16_LIMIT:
        raise FloatingPointError("tokens are non-finite or exceed the float16 range")
    return arr.astype(np.float16).astype(np.float32)


def state_sha256(state) -> str:
    digest = hashlib.sha256()
    for array in state:
        values = np.ascontiguousarray(np.asarray(array, dtype="<f8"))
        digest.update(str(values.shape).encode("ascii"))
        digest.update(values.view(np.uint8))
    return digest.hexdigest()


def single_path_grids(
    tokens: np.ndarray,
    state,
    starts: np.ndarray,
    *,
    device: str,
    batch_windows: int = 2,
    fit_fn: Callable,
    apply_fn: Callable,
    grids_fn: Callable,
) -> tuple[dict, tuple]:
    """PCW-transform ``tokens`` (fitting its own state when ``state`` is None) -> E21-A1 grids."""
    state = fit_fn(tokens, shrinkage=0.1) if state is None else state
    transformed = apply_fn(tokens, state)
    grids = grids_fn(transformed, starts, device=device, batch_windows=batch_windows)
    del transformed
    return grids, state


def compute_arm_grids(
    tok_a: np.ndarray,
    tok_b: np.ndarray,
    starts: np.ndarray,
    *,
    device: str,
    rr,
    batch_windows: int = 2,
) -> tuple[dict, dict]:
    """E21-A1 k3/x30 grids for the three single-path arms.

    ``rr`` is the ``rr_features`` module.  PCW statistics are estimated *within the sequence*
    (all windows), exactly like ``geometry_tokens`` / the PCW_x30 baseline.
    """
    kwargs = dict(
        device=device, batch_windows=batch_windows,
        fit_fn=rr.fit_pcw_transform, apply_fn=rr.apply_pcw_transform, grids_fn=rr.e21_k3_x30_grids,
    )
    g0, state_a = single_path_grids(tok_a, None, starts, **kwargs)
    g1, _ = single_path_grids(tok_b, state_a, starts, **kwargs)
    g2, state_b = single_path_grids(tok_b, None, starts, **kwargs)
    meta = {"state_a_sha256": state_sha256(state_a), "state_b_sha256": state_sha256(state_b)}
    return {"G0": g0, "G1": g1, "G2": g2}, meta


def arm_point_scores(
    grids: dict, starts: np.ndarray, length: int, readout: Callable
) -> dict[str, np.ndarray]:
    """Point scores for G0-G4 x {x30, k3}.  ``readout`` = ``lab.readout`` (grid, starts, T, W)."""
    out: dict[str, np.ndarray] = {}
    for stat in STATS:
        for arm in ("G0", "G1", "G2"):
            score = np.asarray(readout(grids[arm][stat], starts, length, WINDOW), dtype=np.float64)
            if score.shape != (length,) or not np.isfinite(score).all():
                raise RuntimeError(f"{arm}_{stat}: readout produced an invalid point score")
            out[f"{arm}_{stat}"] = score
        out[f"G3_{stat}"] = rank_fuse(out[f"G0_{stat}"], out[f"G1_{stat}"])
        out[f"G4_{stat}"] = rank_fuse(out[f"G0_{stat}"], out[f"G2_{stat}"])
    return out
