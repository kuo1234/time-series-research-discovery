"""Post hoc period decoders. All inputs are ViT lag similarities, never wave IDs."""

import numpy as np

from independent import GRID, L, agrees, centered, dictionary, merit, peaks, select


def nearest_top(scores, p):
    """Follow the first accepted interval to its top, without jumping aliases."""
    idx = np.searchsorted(GRID, p)
    ok = scores >= scores.max(1, keepdims=True) - 0.05
    start = np.arange(len(GRID)) >= idx[:, None]
    inside = start & (np.cumsum(start & ~ok, axis=1) == 0)
    return GRID[np.where(inside, scores, -np.inf).argmax(1)]


def harmonic(x, nuisance=0):
    """Nested-regression R² after projecting both response and design off trends."""
    u = L / 600
    if nuisance:
        a = np.column_stack([u**k for k in range(1, nuisance + 1)])
        basis = np.linalg.qr(a - a.mean(0))[0]
    else:
        basis = None
    bank = dictionary(GRID, basis)
    out = []
    for start in range(0, len(x), 96):
        y = centered(x[start : start + 96, :, 1:]).reshape(-1, len(L))
        if basis is not None:
            y = centered(y - (y @ basis) @ basis.T)
        scores = merit(y, bank)
        p, s = select(scores, GRID)
        mode = nearest_top(scores, p)
        out.append(np.column_stack([p, s, mode]))
    return np.vstack(out).reshape(-1, 3, 3).transpose(2, 0, 1)


def gated(terms, threshold=0.5, mode=False):
    p, s, m = terms
    return np.where(agrees(p) & (s.min(1) >= threshold), (m if mode else p)[:, 0], 0)


def odd(x, carrier, *, shape=False):
    """At 2b test additional odd harmonics conditional on observed recurrence b."""
    # A first-order shift in carrier frequency is a nuisance (sin derivative).
    # Keep the regression identical for all three segments of the same record.
    out = []
    for start in range(0, len(x), 128):
        b = carrier[start : start + 128, None]
        w = 2 * np.pi * L / np.maximum(32, b)
        a = np.stack(
            [
                np.ones_like(w),
                w,
                w**2,
                *[np.cos(i * w) for i in range(1, 5)],
                w * np.sin(w),
                np.cos(w * 0.5),
                np.cos(w * 1.5),
            ],
            axis=2,
        )
        norms = np.linalg.norm(a, axis=1, keepdims=True)
        a /= norms
        q, r = np.linalg.qr(a)
        v = x[start : start + 128, :, 1:].astype(float)
        coef = q.transpose(0, 2, 1) @ v.transpose(0, 2, 1)
        beta = np.linalg.solve(r, coef)
        if shape:
            # Unscaled full-segment cosines at 1/b, 2/b, 3/b.
            out.append(beta[:, 3:6, 0] / norms[:, 0, 3:6])
            continue
        err = v.transpose(0, 2, 1) - q @ coef
        sigma = np.sqrt((err**2).sum(1) / (len(L) - a.shape[2]))
        scale = np.linalg.norm(np.linalg.inv(r)[:, -2, :], axis=1, keepdims=True)
        out.append(beta[:, -2] / np.maximum(sigma * scale, 1e-12))
    return np.vstack(out)


def switch(carrier, stat, cut):
    return np.where((carrier <= 300) & (stat.min(1) >= cut), 2 * carrier, carrier)


def variants(x):
    d = peaks(x)[0]
    standard = harmonic(x)
    q = gated(standard)
    mode = gated(standard, mode=True)
    base = np.where(q, q, d)
    tuned = np.where(q, mode, d)
    stat = odd(x, tuned)
    out = {"QD": base, "topD": tuned}
    for cut in (1, 2, 3, 4, 5, 6, 8):
        out[f"odd{cut}"] = switch(tuned, stat, cut)
    for degree in (0, 1, 2):
        fit = harmonic(x, degree) if degree else standard
        for threshold in (0.3, 0.5, 0.7):
            ans = gated(fit, threshold, True)
            out[f"trend{degree}_{threshold}"] = np.where(ans, ans, d)
            out[f"fill{degree}_{threshold}"] = np.where(tuned, tuned, ans)
    return out, stat


def common_peak(x, rho):
    """One positive frequency supported in all three segments of a single case."""
    a = np.cos(2 * np.pi * L / GRID[:, None])
    a = centered(a[:, 1:] - rho * a[:, :-1])
    v = x[..., 1:].astype(float)
    v = centered(v[..., 1:] - rho * v[..., :-1])
    result = []
    for i in range(0, len(v), 128):
        score = (v[i : i + 128] @ a.T).min(1)
        result.append(np.column_stack([GRID[score.argmax(1)], score.max(1)]))
    return np.vstack(result).T


def decode(x, threshold=0.55, cut=6):
    """Main exploratory single-representation rule. No use of labels or cohorts."""
    q = gated(harmonic(x), mode=True)
    return from_q(q, x, threshold, cut)


def from_q(qtop, x, threshold=0.55, cut=6):
    peak, strength = common_peak(x, 0.9)
    base = np.where(qtop, qtop, np.where(strength >= threshold, peak, 0.0))
    return switch(base, odd(x, base), cut)
