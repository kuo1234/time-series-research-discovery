"""Synthetic PERIOD12 schedule. Never import this module in the reader."""

import re

import numpy as np
from design11 import NEG, WAVES, T
from design11 import signal as original
from reader11 import check

BLOCKS = 64
N = BLOCKS * 60
BANDS = ((32, 40), (40, 48), (49, 120), (120, 300), (300, 600))
ALPHAS = (0.0, 0.05, 0.15, 0.30)


def roster(seed):
    check(bool(re.fullmatch("[0-9a-f]{32}", seed)), "128-bit draw")
    rows = []
    # Stable PCG64 streams, disjoint by block and purpose. Use explicit Python
    # multiply and add (two roundings), never platform-dependent uniform().
    for block in range(BLOCKS):
        for stress in (0, 1):
            rng = np.random.Generator(np.random.PCG64([int(seed, 16), block, stress]))

            def u(lo=0, hi=1, rng=rng):
                scaled = float(rng.random()) * (hi - lo)
                return lo + scaled

            def key(rng=rng):
                return int(rng.integers(2**40, 2**61))

            grid = key()
            if not stress:
                for lo, hi in BANDS:
                    p, phase, noise, sigma = (
                        u(lo, hi),
                        u(),
                        key(),
                        (0.06 if u() < 0.5 else 0.24),
                    )
                    for w in WAVES:
                        rows.append(
                            {
                                "task": "D",
                                "block": block,
                                "grid": grid,
                                "wave": w,
                                "p": p,
                                "phase": phase,
                                "noise": noise,
                                "sigma": sigma,
                            }
                        )
                for w in NEG:
                    for _ in range(2):
                        rows.append(
                            {
                                "task": "negative",
                                "block": block,
                                "grid": grid,
                                "wave": w,
                                "p": None,
                                "phase": 0.0,
                                "noise": key(),
                                "sigma": 1.0,
                            }
                        )
                for w in ("step", "gradual", "multi"):
                    rows.append(
                        {
                            "task": "ambiguous",
                            "block": block,
                            "grid": grid,
                            "wave": w,
                            "p": u(55, 400),
                            "phase": u(),
                            "noise": key(),
                            "sigma": 0.12,
                        }
                    )
                continue

            for lo, hi in ((400, 480), (480, 600)):
                group = {
                    "task": "ratio",
                    "block": block,
                    "grid": grid,
                    "wave": "ratio",
                    "p": u(lo, hi),
                    "band": lo,
                    "phase": u(),
                    "second": u(),
                    "noise": key(),
                    "sigma": 0.12,
                }
                rows.extend(dict(group, alpha=a) for a in ALPHAS)
            for center, radius in ((40, 2), (259, 12)):
                for jitter in (False, True):
                    rows.append(
                        {
                            "task": "sharp",
                            "block": block,
                            "grid": grid,
                            "wave": "sharp",
                            "center": center,
                            "jitter": jitter,
                            "p": u(center - radius, center + radius)
                            if jitter
                            else center,
                            "phase": u(),
                            "second": u(),
                            "third": u(),
                            "noise": key(),
                            "sigma": 0.12,
                        }
                    )
            for lo, hi in ((60, 100), (160, 240)):
                rows.append(
                    {
                        "task": "stress",
                        "block": block,
                        "grid": grid,
                        "wave": "reset",
                        "p": u(lo, hi),
                        "phases": [u() for _ in range(8)],
                        "noise": key(),
                        "sigma": 0.12,
                    }
                )
            for rho in (0.95, 0.99):
                rows.append(
                    {
                        "task": "stress",
                        "block": block,
                        "grid": grid,
                        "wave": "resonance",
                        "p": u(60, 240),
                        "rho": rho,
                        "noise": key(),
                    }
                )

    check(len(rows) == N and len({r["grid"] for r in rows}) == 2 * BLOCKS, "schedule")
    return rows


def signal(row):
    w = row["wave"]
    if row["task"] in ("D", "negative", "ambiguous"):
        return original({**row, "alpha": 1.0})
    rng = np.random.default_rng(row["noise"])
    p = row["p"]
    if w == "resonance":
        # Rotating AR(1) in two dimensions with a stationary initial draw.
        z = rng.standard_normal(len(T)) + 1j * rng.standard_normal(len(T))
        rho = row["rho"]
        a = rho * np.exp(2j * np.pi / p)
        scale = np.sqrt(1 - rho * rho)
        for i in range(1, len(z)):
            z[i] = a * z[i - 1] + scale * z[i]
        return z.real
    if w == "reset":
        q = T / p + np.repeat(row["phases"], 600)
        x = np.sin(2 * np.pi * q)
    else:
        theta = 2 * np.pi * (T / p + row["phase"])
        second = np.sin(2 * theta + 2 * np.pi * row["second"])
        if w == "ratio":
            a = row["alpha"]
            x = (a * np.sin(theta) + second) / np.sqrt(1 + a * a)
        else:
            check(w == "sharp", "wave")
            x = (
                np.sin(theta)
                + 0.7 * second
                + 0.45 * np.sin(3 * theta + 2 * np.pi * row["third"])
            )
    return x + row["sigma"] * rng.standard_normal(len(T))
