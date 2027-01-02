"""Curve-only diagnostic interventions. No targets or metadata in the readers."""

import numpy as np

from replay import L, unit


def evidence(v, base, *, degree=2, order=4, deriv=1, rho=0.0, odd=2, limits=(32, 600)):
    """Conditional signed scores for odd harmonics at 2b, plus leakage diagnostics."""
    result = []
    keep = (L >= limits[0]) & (L <= limits[1])
    for i in range(0, len(v), 128):
        b = base[i : i + 128, None]
        w = 2 * np.pi * L[keep] / np.maximum(b, 32)
        cols = [w**j for j in range(degree + 1)]
        cols.extend(np.cos(j * w) for j in range(1, order + 1))
        cols.extend(w * np.sin(j * w) for j in range(1, deriv + 1))
        cols.extend(np.cos((j + 0.5) * w) for j in range(odd))
        a = np.stack(cols, axis=2)
        x = v[i : i + 128, :, 1:][:, :, keep].transpose(0, 2, 1).astype(float)
        if rho:
            a, x = [z[:, 1:] - rho * z[:, :-1] for z in (a, x)]
        a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
        inverse = np.linalg.pinv(a)
        beta = inverse @ x
        resid = x - a @ beta
        sd = np.sqrt((resid * resid).sum(1) / (a.shape[1] - a.shape[2]))
        magn = np.linalg.norm(inverse[:, -odd:], axis=2)
        stats = beta[:, -odd:] / np.maximum(1e-12, sd[:, None, :] * magn[:, :, None])
        result.append(np.column_stack([stats.min(2), magn]))
    return np.vstack(result)


def project(v, period, rho=0.9):
    """Worst segment normalized similarity to the proposed carrier and its harmonics."""

    def transform(x):
        return unit(x[..., 1:] - rho * x[..., :-1])

    x = transform(v[..., 1:].astype(float))
    template = transform(np.cos(2 * np.pi * L / np.maximum(period[:, None], 8)))
    return (x * template[:, None]).sum(-1).min(-1)


def decide(b, score, cut=6):
    return np.where((b <= 300) & (score >= cut), 2 * b, b)


def witness(v, b):
    """Strongest supported harmonic of b (k=1,...,4) in a single view."""
    return np.column_stack([project(v, b / k) for k in (1, 2, 3, 4)]).max(1)


def safe_flip(b, original, linear, start=150, third=1):
    """Require two positive odd components on long carriers."""
    strong = np.where(
        b >= start, (linear[:, 0] >= 6) & (linear[:, 1] >= third), original >= 6
    )
    return decide(b, strong, 1)


def allow(f, support, cut=0.30, floor=0.55):
    # A high-R² first choice can stand alone. All backups need confirmation.
    return ((f["top"] > 0) & (f["min_r2"] >= floor)) | (support >= cut)


def proposals(x6, n6, f):
    """Return post-hoc ablations. No sample/row identifiers or truth."""
    b = f["b"]
    old = f["coef"][:, :3].min(1)
    linear = evidence(n6, b, degree=1)
    p = decide(b, old)
    revised = safe_flip(b, old, linear)
    a, both = witness(n6, b), witness(x6, b)
    slope = safe_flip(b, old, evidence(n6, b, degree=1, deriv=2), third=3)
    return {
        "original": p,
        "two_odd": revised,
        "gate_only": np.where(allow(f, both), p, 0),
        "self": np.where(allow(f, a, 0.35), revised, 0),
        "dual": np.where(allow(f, both), revised, 0),
        "slope2": np.where(allow(f, both), slope, 0),
    }


def sweep(x, f, reps):
    b = f["b"]
    old = f["coef"][:, :3].min(1)
    n = x[:, reps.index("N6")]
    linear = evidence(n, b, degree=1)
    revised = safe_flip(b, old, linear)
    for cut in [4, 5, 6, 7, 8, 9, 10, 12]:
        yield f"quadratic_{cut}", decide(b, old, cut)
        yield f"linear_{cut}", decide(b, linear[:, 0], cut)
        yield f"mean_{cut}", decide(b, linear[:, :2].mean(1), cut)
    for degree in [0, 1, 2, 3]:
        for rho in [0, 0.5, 0.9]:
            for order in [2, 4, 6, 8]:
                stat = evidence(n, b, degree=degree, rho=rho, order=order)
                for key, s in [("first", stat[:, 0]), ("joint", stat[:, :2].mean(1))]:
                    yield f"fit_{degree}_{rho}_{order}_{key}", decide(b, s)
    for start in [0, 100, 120, 150, 180, 200, 220, 240, 300]:
        for cut in [0, 1, 2, 3, 4, 5, 6]:
            yield f"long_{start}_{cut}", safe_flip(b, old, linear, start, cut)
    for count in range(5):
        extra = evidence(n, b, degree=1, deriv=count)
        support = witness(x[:, 5], b)
        for cut in [1, 1.5, 2, 2.5, 3, 4]:
            candidate = safe_flip(b, old, extra, third=cut)
            yield f"slope_{count}_{cut}", np.where(allow(f, support), candidate, 0)
    for i, r in enumerate(reps):
        v = x[:, i]
        stats = evidence(v, b, degree=1)
        yield f"both_odd_{r}", safe_flip(b, old, stats)
        yield (
            f"first_odd_{r}",
            safe_flip(b, old, np.column_stack([stats[:, 0], linear[:, 1]])),
        )
        yield (
            f"third_odd_{r}",
            safe_flip(b, old, np.column_stack([linear[:, 0], stats[:, 1]])),
        )
        for label, score in [("carrier", project(v, b)), ("any", witness(v, b))]:
            for cut in [0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]:
                yield (
                    f"gate_{label}_{r}_{cut}",
                    np.where(allow(f, score, cut), revised, 0),
                )
    for cut in [0.55, 0.6, 0.65, 0.7]:
        yield f"hp_{cut}", np.where((f["top"] > 0) | (f["strength"] >= cut), revised, 0)
        yield f"Q_{cut}", np.where((f["top"] == 0) | (f["min_r2"] >= cut), revised, 0)
