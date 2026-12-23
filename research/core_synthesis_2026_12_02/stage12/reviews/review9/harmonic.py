"""Frozen review candidate. Only NumPy and existing full/left/right ViT curves.

Call estimate(curves), in full/left/right order. Use the cosine similarity
at lags 32, 36, ..., 600 (optional initial lag 28 is ignored).
The result is a period in raw-time units, or None for abstention.
"""

from functools import lru_cache

import numpy as np


@lru_cache(maxsize=16)
def basis(last=600, h=4, step=1):
    grid = np.arange(32, 601, step)
    lag = np.arange(32, last + 1, 4)
    atoms = np.cos(
        (2 * np.pi * lag[None, :, None] / grid[:, None, None]) * np.arange(1, h + 1)
    )
    atoms -= atoms.mean(axis=1, keepdims=True)
    return grid, atoms.transpose(0, 2, 1), np.linalg.pinv(atoms)


def merit(curves, last=600, h=4, step=1):
    grid, atoms, inverse = basis(last, h, step)
    v = np.asarray(curves, dtype=float).reshape(-1, atoms.shape[-1])
    v = v - v.mean(axis=1, keepdims=True)
    v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
    a = (inverse.reshape(-1, v.shape[1]) @ v.T).reshape(len(grid), h, len(v))
    b = (atoms.reshape(-1, v.shape[1]) @ v.T).reshape(a.shape)
    return grid, np.where(a[:, 0, :] > 0, (a * b).sum(1), -np.inf).T


def select(grid, score, tol=0.05):
    j = (score >= score.max(axis=1, keepdims=True) - tol).argmax(axis=1)
    ok = (score[np.arange(len(j)), j] >= 0.5).reshape(-1, 3).all(axis=1)
    p = grid[j].reshape(-1, 3)
    agree = (abs(p - p[:, [0]]) <= np.maximum(8, p[:, [0]] * 0.1)).all(axis=1)
    return np.where(ok & agree, p[:, 0], 0)


def estimate(curves):
    x = np.asarray(curves, dtype=float)
    if x.shape not in ((3, 144), (3, 143)):
        raise ValueError("expected three ViT similarity curves with 143 or 144 lags")
    x = x[:, -143:]
    if not np.isfinite(x).all():
        return None
    return int(select(*merit(x))[0]) or None
