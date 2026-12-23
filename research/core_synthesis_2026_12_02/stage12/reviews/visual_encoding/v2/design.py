"""Fixed V4 v2 roster. Anchors are absolute indices. Intervals are half-open."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ARMS = ("B0", "V4", "V1", "V3")
SYNTH = (*ARMS, "V4mask")
INDEX = "89862fe26197dd5a95912328a2370bf5a8266b5b46c31f8636983f8ffb0e7411"
WEIGHTS = "8fb26589b9a8bab2e7a683d280e48df89b8e742f3a82132707282620b36facba"


def require(test, name):
    if not test:
        raise ValueError(name)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as fp:
        for block in iter(lambda: fp.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def canonical(value):
    return (
        json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    ).encode()


def views(t):
    return np.arange(0, t - 239, 60, dtype=np.int64)


def candidates(t, cut):
    return np.arange(cut, t // 60 * 60 - 239, 60, dtype=np.int64)


def synthetic():
    rows = []
    for family, t, start_seed in [("A", 9600, 120400), ("B", 11040, 121400)]:
        for i in range(32):
            sign = 1 if (i // 4) % 2 == 0 else -1
            background = {
                "set": family,
                "block": i,
                "T": t,
                "train_end": 4800,
                "seed": start_seed + i,
                "period": (60, 80, 120, 0)[i % 4],
            }
            variants = [("clean", [])]
            if family == "A":
                variants.extend([("affine", []), ("drift", [])])
                for offset in (0, 1, 2, 15, 59):
                    for width in (1, 4, 16, 64, 320):
                        for amp in (1, 3):
                            variants.append(
                                (
                                    f"d{offset}_w{width}_a{amp}",
                                    [[6600 + offset, width, sign * amp]],
                                )
                            )
            else:
                first = [6600, 4, sign * 3]
                variants.append(("first", [first]))
                for gap in (60, 180, 480):
                    second = [6600 + gap, 4, -sign * 2]
                    variants.extend(
                        [(f"second{gap}", [second]), (f"pair{gap}", [first, second])]
                    )
            for name, injections in variants:
                rows.append(
                    dict(
                        **background,
                        id=f"{family}{i:02d}_{name}",
                        variant=name,
                        injections=injections,
                    )
                )
    return rows


def signal(row):
    rng = np.random.Generator(np.random.PCG64(row["seed"]))
    n, p = row["T"], row["period"]
    eps = rng.standard_normal(n)
    if p:
        u = 2 * np.pi * np.arange(n) / p + 2 * np.pi * rng.random()
        x = np.sin(u) + 0.35 * np.cos(2 * u + 0.4) + 0.1 * eps
    else:
        x = eps.copy()
        for j in range(1, n):
            x[j] = 0.85 * x[j - 1] + np.sqrt(1 - 0.85**2) * eps[j]
    cut = row["train_end"]
    sd = x[:cut].std()
    if row["variant"] == "affine":
        x = 2 * x + 1
    if row["variant"] == "drift":
        x[cut:] += np.linspace(0, 0.5 * sd, n - cut)
    for start, width, amp in row["injections"]:
        x[start : start + width] += amp * sd
    return x


def roster(index):
    require(file_sha(index) == INDEX, "R01 index")
    with Path(index).open(encoding="utf-8", newline="") as f:
        rows = [
            {
                "set": "D",
                "id": r["id"],
                "T": int(r["T"]),
                "train_end": int(r["train_end"]),
                "input_sha": r["input_sha"],
                "group": r["group"],
                "E": r["E"],
                "stratum": r["stratum"],
            }
            for r in csv.DictReader(f)
        ]
    rows.sort(key=lambda r: (r["T"], r["id"]))
    require(len(rows) == len({r["id"] for r in rows}) == 559, "DEV list")
    pilot = rows[:5] + sorted(rows, key=lambda r: (-r["T"], r["id"]))[:5]
    require(len({r["id"] for r in pilot}) == 10, "pilot")
    for row in rows:
        row["pilot"] = row in pilot
    return synthetic() + rows


def cases(rows, stage):
    for i, row in enumerate(rows):
        dev = row["set"] == "D"
        if (
            (stage == "g0" and not row.get("pilot"))
            or (stage == "g1" and dev)
            or (stage == "g2" and not dev)
        ):
            continue
        require(stage in ("g0", "g1", "g2"), "stage")
        for arm in ARMS if dev else SYNTH:
            yield f"{i:04d}_{arm}", row, arm


def inventory(rows):
    result = {}
    for group, arms in zip(("A", "B", "D"), (SYNTH, SYNTH, ARMS)):
        current = [r for r in rows if r["set"] == group]
        v = sum(len(views(r["T"])) for r in current)
        ns = [len(candidates(r["T"], r["train_end"])) for r in current]
        result[group] = {
            "n": len(current),
            "views": v,
            "candidates": sum(ns),
            "slots": sum((n + 99) // 100 for n in ns),
            "arms": len(arms),
            "images": v * len(arms),
        }
    return result
