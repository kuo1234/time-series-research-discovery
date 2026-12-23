"""Label-free CPU reader. Input shape (cases, representations, 3, 144)."""

from functools import lru_cache

import numpy as np

REPS = tuple(f"X{i}" for i in range(1, 13)) + ("N3", "N6", "N9", "N12")
METHODS = ("H", "D", "Q", "QD", "DH")
LAGS = np.arange(28, 601, 4)


def check(ok, what):
    if not ok:
        raise ValueError(what)


@lru_cache(maxsize=3)
def basis(step):
    p = np.arange(32, 600 + step, step)
    a = np.cos((2 * np.pi / p[:, None, None]) * np.outer(LAGS[1:], np.arange(1, 5)))
    q, r = np.linalg.qr(a - a.mean(1, keepdims=True))
    return p, q.transpose(0, 2, 1).copy().reshape(-1, 143), np.linalg.inv(r)[:, 0, :]


def agree(p):
    return np.max(abs(p - p[:, 0:1]), axis=1) <= np.maximum(8, p[:, 0] / 10)


def fit(x, step):
    """Return final predictions, all 3 ungated guesses and their selected R²."""
    grid, q, coef = basis(step)
    out = []
    for i in range(0, len(x), 64):
        y = x[i : i + 64, :, 1:].reshape(-1, 143).astype(float)
        y -= y.mean(axis=1, keepdims=True)
        y /= np.maximum(1e-12, np.linalg.norm(y, axis=1, keepdims=True))
        b = (q @ y.T).reshape(len(grid), 4, len(y))
        r2 = np.einsum("ijk,ijk->ik", b, b)
        r2[np.einsum("ij,ijk->ik", coef, b) <= 0] = -np.inf
        j = (r2 >= r2.max(0) - 0.05).argmax(0)
        out.append(np.stack([grid[j], r2[j, np.arange(len(y))]], 1))
    z = np.vstack(out).reshape(-1, 3, 2)
    p, s = z[:, :, 0], z[:, :, 1]
    return np.where(agree(p) & (s >= 0.5).all(1), p[:, 0], 0), p, s


def dip(x):
    x = x.astype(float)
    y = x[:, :, 1:]
    right = np.concatenate([y[:, :, 1:], np.full((*y.shape[:2], 1), -np.inf)], axis=2)
    peaks = (y >= 0.25) & (y >= right) & (y >= x[:, :, :-1])
    ok = (peaks.any(2) & (y.min(2) < 0)).all(1)
    p = LAGS[1:][peaks.argmax(2)]
    return np.where(ok & agree(p), p[:, 0], 0)


def combine(base, mids):
    """A single predeclared rescue/veto-free rule using 3 intermediate answers."""
    # Missing terminal answer: closest agreeing pair, return its midpoint.
    # Present terminal answer: change only with unanimity at a factor of two.
    a = np.sort(np.where(mids > 0, mids, np.nan), axis=1)
    gaps = np.diff(a, axis=1) / a[:, :-1]
    j = np.where(
        np.nan_to_num(gaps[:, 0], nan=2) <= np.nan_to_num(gaps[:, 1], nan=2), 0, 1
    )
    ii = np.arange(len(base))
    fallback = np.where(gaps[ii, j] <= 0.05, (a[ii, j] + a[ii, j + 1]) / 2, 0)
    unanimous = (a[:, 2] - a[:, 0]) <= 0.05 * a[:, 0]
    middle = a[:, 1]
    alias = (abs(middle - 2 * base) <= 0.10 * base) | (
        abs(2 * middle - base) <= 0.05 * base
    )
    return np.where(base == 0, fallback, np.where(unanimous & alias, middle, base))


def predict(x):
    check(
        x.ndim == 4
        and x.shape[1:] == (len(REPS), 3, 144)
        and np.isfinite(x).all()
        and abs(x).max() <= 1.0001,
        "curves",
    )
    flat = x.reshape(-1, 3, 144)
    h = fit(flat, 1)[0]
    d = dip(flat)
    q = fit(flat, 0.25)[0]
    all_methods = np.stack(
        [h, d, q, np.where(q > 0, q, d), np.where(d > 0, d, h)], axis=1
    )
    a = all_methods.reshape(len(x), len(REPS), len(METHODS))
    out = {
        f"{r}.{k}": a[:, i, j]
        for i, r in enumerate(REPS)
        for j, k in enumerate(METHODS)
    }
    for prefix in ("N", "X"):
        for k in METHODS:
            mids = np.stack([out[f"{prefix}{i}.{k}"] for i in (3, 6, 9)], axis=1)
            out[f"{prefix}mix.{k}"] = combine(out[f"{prefix}12.{k}"], mids)
    return out
