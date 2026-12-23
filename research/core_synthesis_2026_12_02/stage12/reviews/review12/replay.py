"""Independent PERIOD12 reader. No imports from the frozen estimators."""

import hashlib
import json
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np

PIN = "9cbc9d9cf9fd858afebd1ecade3e300169ab4493"
LOCK = "c0e725ce9b01e537d8de30fbd2d29dc9a54d8ef1040c02caa2b03c1a8c533d27"
SHA = "e420c59548ffa806d1db3328924d50c8ac9b00fc7a522aa987d94d8990f2114b"
SUMMARY = "1400033d77131176ab762f4c250e8ed4db4a5ebaefe0237f4cc4f26e0c31f252"
REPS = [f"X{k}" for k in range(1, 13)] + ["N3", "N6", "N9", "N12"]
L = np.arange(32, 601, 4)
GRID = np.arange(128, 2401) / 4


def require(condition, label):
    if not condition:
        raise ValueError(label)


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def read(folder):
    folder = Path(folder)
    pack = folder / "period12.npz"
    require(
        (folder / "period12.lock").read_text().strip()
        == f"PERIOD12 LOCK {PIN} N 3840 SHA256 {LOCK}",
        "lock receipt",
    )
    require(
        (folder / "period12.sha256").read_text().split() == [SHA, "period12.npz"],
        "result receipt",
    )
    require(digest(pack.read_bytes()) == SHA, "result bytes")
    with np.load(pack, allow_pickle=False) as f:
        raw = f["draw"].tobytes()
        require(digest(raw) == LOCK, "draw bytes")
        design = json.loads(raw)
        m = json.loads(f["meta"].tobytes())
        x, p = f["curves"], f["pred"]
    require(
        m["pin"] == design["pin"] == PIN and m["lock"] == LOCK and m["reps"] == REPS,
        "identity",
    )
    require(
        x.shape == (3840, 16, 3, 144)
        and p.shape == (3840, 51)
        and np.isfinite(x).all()
        and np.isfinite(p).all()
        and digest(x.tobytes()) == m["curve_sha"]
        and digest(p.tobytes()) == m["pred_sha"],
        "array bytes",
    )
    return design["rows"], x, dict(zip(m["names"], p.T.astype(float))), m


def center(v):
    return v - v.mean(axis=-1, keepdims=True)


def unit(v):
    v = center(v)
    return v / np.maximum(np.sqrt((v * v).sum(-1, keepdims=True)), 1e-12)


def agree(p):
    limit = np.maximum(8, 0.1 * p[:, 0])
    return (abs(p[:, 1] - p[:, 0]) <= limit) & (abs(p[:, 2] - p[:, 0]) <= limit)


@lru_cache(maxsize=1)
def bank():
    phase = np.pi * 2 * L / GRID[:, None]
    design = center(np.cos(np.arange(1, 5)[None, :, None] * phase[:, None, :]))
    gram = design @ design.transpose(0, 2, 1)
    require(np.linalg.cond(gram).max() < 1e4, "unstable design")
    return (
        design.reshape(-1, len(L)),
        np.linalg.inv(gram),
        unit(np.cos(phase[:, 1:]) - 0.9 * np.cos(phase[:, :-1])),
    )


def basis_fit(y):
    """Solve normal equations. Compute R² from explained sums of squares."""
    design, inverse, _ = bank()
    xy = (design @ unit(y).T).reshape(-1, 4, len(y))
    beta = inverse @ xy
    values = np.einsum("ijk,ijk->ik", beta, xy)
    values[beta[:, 0, :] <= 0] = -np.inf
    valid = values >= values.max(0) - 0.05
    start = valid.argmax(0)
    score = values[start, np.arange(len(y))]
    # Stop at the first gap after the first accepted point.
    rise = valid & ~np.vstack([np.zeros(len(y), bool), valid[:-1]])
    values[rise.cumsum(0) > 1] = -np.inf
    return np.stack([GRID[start], score, GRID[values.argmax(0)]], 1)


def features(x):
    _, _, templates = bank()
    parts = []
    for i in range(0, len(x), 64):
        y = x[i : i + 64, :, 1:].astype(float)
        fit = basis_fit(y.reshape(-1, len(L))).reshape(-1, 3, 3)
        support = (unit(y[:, :, 1:] - 0.9 * y[:, :, :-1]) @ templates.T).min(1)
        parts.append(
            np.column_stack(
                [fit.reshape(-1, 9), GRID[support.argmax(1)], support.max(1)]
            )
        )
    a = np.vstack(parts)
    guess, score, mode = a[:, :9].reshape(-1, 3, 3).transpose(2, 0, 1)
    valid = agree(guess) & (score.min(1) >= 0.5)
    q = np.where(valid, guess[:, 0], 0.0)
    top = np.where(valid, mode[:, 0], 0.0)
    peak = np.where(a[:, 10] >= 0.55, a[:, 9], 0.0)
    b = np.where(top, top, peak)
    return {
        "q": q,
        "top": top,
        "peak": peak,
        "b": b,
        "strength": a[:, 10],
        "proposal": a[:, 9],
        "min_r2": score.min(1),
        "guess": guess,
        "mode": mode,
    }


def coefficients(x, p, harmonics=4, trend=2, derivatives=1, ar=0.0):
    """Partial regression by pseudoinverse. The two target terms are last."""
    ans = []
    for i in range(0, len(p), 128):
        u = 2 * np.pi * L / np.maximum(p[i : i + 128, None], 32)
        cols = [u**j for j in range(trend + 1)]
        cols.extend(np.cos(j * u) for j in range(1, harmonics + 1))
        cols.extend(u * np.sin(j * u) for j in range(1, derivatives + 1))
        cols.extend([np.cos(0.5 * u), np.cos(1.5 * u)])
        a = np.stack(cols, axis=2)
        v = x[i : i + 128, :, 1:].transpose(0, 2, 1).astype(float)
        if ar:
            a, v = [z[:, 1:] - ar * z[:, :-1] for z in (a, v)]
        # No column rescaling or QR solve. Residual variance is per segment.
        inverse = np.linalg.pinv(a)
        beta = inverse @ v
        resid = v - a @ beta
        sigma = np.sqrt((resid * resid).sum(1) / (a.shape[1] - a.shape[2]))
        scale = np.linalg.norm(inverse[:, -2], axis=1, keepdims=True)
        stat = beta[:, -2] / np.maximum(1e-12, sigma * scale)
        ans.append(
            np.column_stack(
                [
                    stat,
                    beta[:, trend + 1 : trend + 4, 0],
                    beta[:, -2, 0],
                    beta[:, -1, 0],
                ]
            )
        )
    return np.vstack(ans)


def flip(p, coefs, limit=6):
    return np.where((p > 0) & (p <= 300) & (coefs[:, :3].min(1) >= limit), 2 * p, p)


def shape(coefs):
    c1, c2, c3 = coefs[:, 3:6].T
    return (c2 > 0.1 * c1) & (abs(c3) < 0.1 * c1)


def dip(x):
    v = x[:, :, 1:]
    ok = (v >= x[:, :, :-1]) & (v >= 0.25)
    ok[:, :, :-1] &= v[:, :, :-1] >= v[:, :, 1:]
    p = L[ok.argmax(-1)]
    return np.where(agree(p) & (ok.any(-1) & (v.min(-1) < 0)).all(-1), p[:, 0], 0.0)


def vote(a, v):
    l, m, h = sorted(v)
    if a:
        yes = (
            l
            and h <= 1.05 * l
            and (abs(m - 2 * a) <= 0.1 * a or abs(2 * m - a) <= 0.05 * a)
        )
        return m if yes else a
    options = [
        ((b - c) / c, c, b) for c, b in combinations([p for p in sorted(v) if p], 2)
    ]
    if options:
        gap, c, b = min(options)
        if gap <= 0.05:
            return (c + b) / 2
    return 0.0


def audit(x, published):
    y = {}
    parts = {}
    for i, r in enumerate(REPS):
        v = x[:, i]
        f = features(v)
        f["coef"] = coefficients(v, f["b"])
        y[r + ".new"] = flip(f["b"], f["coef"])
        y[r + ".QD"] = np.where(f["q"], f["q"], dip(v))
        if r in ("N6", "N12"):
            for label, key in [("Q", "q"), ("top", "top"), ("base", "b")]:
                y[r + "." + label] = f[key]
        parts[r] = f
    y["Nmix.QD"] = np.array(
        [
            vote(a, v)
            for a, *v in zip(*(y[r + ".QD"] for r in ("N12", "N3", "N6", "N9")))
        ]
    )
    f = parts["N6"]
    a, b = y["N6.new"], f["b"]
    for r in ("N3", "N9", "N12"):
        y["odd." + r] = flip(b, coefficients(x[:, REPS.index(r)], b))
        p = np.where(f["top"], f["top"], parts[r]["peak"])
        y["peak." + r] = flip(p, coefficients(x[:, 13], p))
    for r in ("X4", "N3", "N9", "N12"):
        y["fill." + r] = np.where(a, a, y[r + ".new"])
    y["shape.N6"] = np.where(shape(f["coef"]), a, b)
    z = y["N12.new"]
    yes = (
        (a > 0)
        & (abs(z - 2 * a) <= 0.10 * a)
        & (z >= 400)
        & shape(coefficients(x[:, 13], a))
    )
    y["long.N12"] = np.where(yes, z, a)
    require(sorted(y) == sorted(published), "names")
    for k, p in y.items():
        require(
            np.array_equal(p, published[k]),
            f"{k} differs in {np.count_nonzero(p != published[k])}",
        )
    return parts
