"""Deterministic synthetic schedules. No external signals or label files."""

import hashlib
import json

import numpy as np

SEED = 11072031
N = 2112
NEG = ("white", "pink", "walk", "AR0.5", "AR0.9", "AR0.99", "slow", "drift")
WAVES = ("base", "saw", "pulse", "weak", "low")
T = np.arange(4800, dtype=float)
R = T / 4799
AXIS = (
    32,
    33,
    33.5,
    34,
    36.25,
    38.75,
    40,
    42.5,
    47,
    48,
    55.5,
    80,
    120,
    193.25,
    400,
    571.5,
)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def dump(obj):
    return (
        json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    ).encode()


def starts(seed):
    s = np.arange(77) * 60
    if seed:
        s[1:-1] += 4 * np.random.default_rng(seed).integers(-6, 7, 75)
    return s


def roster():
    rows = []

    def add(task, wave, p, *, alpha=1.0, drift=0.0, sigma=0.12, grid=None):
        rows.append(
            {
                "task": task,
                "wave": wave,
                "p": p,
                "block": b,
                "phase": phase,
                "noise": noise,
                "sigma": sigma,
                "alpha": alpha,
                "drift": drift,
                "grid": layout if grid is None else grid,
            }
        )

    for b in range(8):
        layout = SEED + 100 + b
        rng = np.random.default_rng(SEED + b)
        phase, noise = rng.random(), SEED + 1000 + b
        for p in AXIS:
            add("A", "base", p)
            add("A", "base", p, grid=0)
        for p in (72, 95, 192, 400):
            for a in (0, 0.05, 0.15, 0.30, 0.60, 1.0):
                add("B", "ratio", p, alpha=a)
        for p in (40, 96, 192, 400):
            for sigma in (0.06, 0.24):
                for a in (1.0, 0.08):
                    for d in (0.0, 1.0):
                        add("C", "factor", p, alpha=a, drift=d, sigma=sigma)
    for b in range(32):
        layout = SEED + 200 + b
        rng = np.random.default_rng(SEED + 300 + b)
        for j, (lo, hi) in enumerate(
            [(32, 40), (40, 48), (49, 120), (120, 300), (300, 600)]
        ):
            p = float(rng.uniform(lo, hi))
            phase, noise = rng.random(), SEED + 5000 + 100 * b + j
            s = float(rng.choice([0.06, 0.24]))
            for w in WAVES:
                add("D", w, p, sigma=s)
        for j, w in enumerate(NEG):
            for k in range(2):
                phase, noise = 0.0, SEED + 5000 + 100 * b + 10 + 2 * j + k
                add("negative", w, None, sigma=1.0)
        for j, w in enumerate(("step", "gradual", "multi")):
            phase, noise = rng.random(), SEED + 5000 + 100 * b + 40 + j
            add("ambiguous", w, float(rng.uniform(55, 400)))
    return rows


def signal(row):
    p, w = row["p"], row["wave"]
    rng = np.random.default_rng(row["noise"])
    e = rng.standard_normal(len(T))
    if w in NEG:
        if w == "white":
            return e
        if w == "walk":
            return e.cumsum()
        if w == "slow":
            return R**2 + 0.02 * e
        if w == "pink":
            f = np.fft.rfft(e)
            f[1:] /= np.sqrt(np.arange(1, len(f)))
            return np.fft.irfft(f)
        rho = 0.8 if w == "drift" else float(w[2:])
        for i in range(1, len(e)):
            e[i] = rho * e[i - 1] + np.sqrt(1 - rho * rho) * e[i]
        return e + 3 * R if w == "drift" else e
    cycles = T / p
    if w == "step":
        cycles = np.minimum(T, 2400) / p + np.maximum(T - 2400, 0) / (1.3 * p)
    if w == "gradual":
        cycles = T * (1 - 0.15 * R) / p
    q = cycles + row["phase"]
    u = 2 * np.pi * q
    a = row["alpha"]
    if w == "saw":
        x = 2 * (q % 1) - 1
    elif w == "pulse":
        x = 2 * (q % 1 < 0.15) - 1
    elif w == "weak":
        x = 0.15 * np.sin(u) + np.sin(2 * u + 0.7)
    elif w == "low":
        x = 0.08 * np.sin(u) + R**2
    elif w == "multi":
        x = np.sin(u) + np.sin(2 * np.pi * T / (np.sqrt(2) * p) + 0.31)
    elif w == "ratio":
        x = (a * np.sin(u) + np.sin(2 * u + 0.7)) / np.sqrt(1 + a * a)
    elif w == "factor":
        x = a * np.sin(u) + row["drift"] * R**2
    elif w in ("base", "step", "gradual"):
        x = np.sin(u) + 0.35 * np.sin(2 * u + 0.7)
    else:
        raise ValueError("wave")
    return x + row["sigma"] * e
