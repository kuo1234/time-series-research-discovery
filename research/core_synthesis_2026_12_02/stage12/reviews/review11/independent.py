"""Independent SVD re-read, diagnostic scores, and checks of all 90 columns."""

from itertools import combinations

import numpy as np

L = np.arange(32, 601, 4)
GRID = np.arange(32, 600.25, 0.25)


def check(x, message):
    if not x:
        raise ValueError(message)


def agrees(p):
    return np.all(np.abs(p[:, 1:] - p[:, :1]) <= np.maximum(8, p[:, :1] * 0.1), axis=1)


def centered(x):
    y = x.astype(float)
    y -= y.mean(-1, keepdims=True)
    return y / np.maximum(1e-12, np.linalg.norm(y, axis=-1, keepdims=True))


def dictionary(grid, nuisance=None):
    a = np.cos(np.pi * 2 * np.outer(L, np.arange(1, 5)) / grid[:, None, None])
    a -= a.mean(1, keepdims=True)
    if nuisance is not None:
        a -= nuisance @ (nuisance.T @ a)
    u, s, v = np.linalg.svd(a, full_matrices=False)
    return u.transpose(0, 2, 1).copy().reshape(-1, len(L)), v[:, :, 0] / s


def merit(y, basis):
    u, first = basis
    projections = (u @ y.T).reshape(-1, 4, len(y))
    ok = (projections * first[:, :, None]).sum(1) > 0
    return np.where(ok, np.square(projections).sum(1), -np.inf).T


def select(score, grid, slack=0.05):
    idx = (score >= score.max(1, keepdims=True) - slack).argmax(1)
    return grid[idx], score[np.arange(len(score)), idx]


def peaks(x):
    values = x[..., 1:]
    is_peak = (values >= 0.25) & (values >= x[..., :-1])
    is_peak[..., :-1] &= values[..., :-1] >= values[..., 1:]
    j = L[is_peak.argmax(2)]
    valid = (is_peak.any(2) & (values < 0).any(2)).all(1)
    return np.where(valid & agrees(j), j[:, 0], 0), j, valid


def vote(base, others):
    if not base:
        candidates = [
            ((h - l) / l, l, h)
            for l, h in combinations(sorted(v for v in others if v), 2)
        ]
        if candidates:
            ratio, l, h = min(candidates)
            if ratio <= 0.05:
                return (l + h) / 2
        return 0.0
    l, m, h = sorted(others)
    if (
        l
        and h - l <= 0.05 * l
        and (abs(m - 2 * base) <= 0.1 * base or abs(2 * m - base) <= 0.05 * base)
    ):
        return m
    return base


def audit(curves, meta, pred, t):
    """Labels only used for diagnostics after selecting P. H is Q's integer subset."""
    n, k = curves.shape[:2]
    ix = np.repeat(t, k)
    x = curves.reshape(-1, 3, 144)
    basis = dictionary(GRID)
    out = []
    for start in range(0, len(x), 96):
        y = centered(x[start : start + 96, :, 1:]).reshape(-1, len(L))
        scores = merit(y, basis)
        ph, sh = select(scores[:, ::4], GRID[::4])
        pq, sq = select(scores, GRID)
        pm, sm = select(scores, GRID, 0)
        u = ix[start : start + 96, None]
        parts = [v.reshape(-1, 3) for v in (ph, sh, pq, sq, pm, sm)]
        for target in (u, u / 2):
            close = 10 * np.abs(GRID - target) <= target
            parts.append(np.where(close, scores[::3], -np.inf).max(1, keepdims=True))
        out.append(np.column_stack(parts))
    a = np.vstack(out)
    ph, sh, pq, sq, pm, sm, local = np.split(a, [3, 6, 9, 12, 15, 18], axis=1)

    def gated(p, s):
        return np.where(agrees(p) & (s.min(1) >= 0.5), p[:, 0], 0)

    h, q = gated(ph, sh), gated(pq, sq)
    d, pd, valid = peaks(x)
    y = {}
    for method, ans in [
        ("H", h),
        ("Q", q),
        ("D", d),
        ("QD", np.where(q, q, d)),
        ("DH", np.where(d, d, h)),
    ]:
        for layer, v in zip(meta["reps"], ans.reshape(n, k).T):
            y[f"{layer}.{method}"] = v
        for f in "NX":
            key = [y[f"{f}{l}.{method}"] for l in (12, 3, 6, 9)]
            y[f"{f}mix.{method}"] = np.array([vote(b, v) for b, *v in zip(*key)])
    check(sorted(y) == meta["names"], "unexpected outputs")
    check(
        np.array_equal(pred, np.column_stack([y[key] for key in sorted(y)])),
        "independent replay",
    )
    return {
        key: v.reshape(n, k, -1)
        for key, v in {
            "ph": ph,
            "sh": sh,
            "pq": pq,
            "sq": sq,
            "pm": pm,
            "sm": sm,
            "local": local,
            "pd": pd,
            "valid": valid,
        }.items()
    }
