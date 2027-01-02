"""Read-only CPU checks of the public PR 123 visual plan and existing outcomes.

Usage: python check_v1.py /path/to/time-series-research-discovery
Python 3.10+, NumPy and Git. Use --dev-only to skip the MGH commit. No network,
unpublished labels, checkpoint, training, or GPU is needed.
"""

import argparse
import csv
import io
import json
import math
import subprocess
from collections import defaultdict
from itertools import pairwise
from statistics import mean

import numpy as np

P = "309946a4eb3beb970d202fb6fba6a46a0be9a2df"
S = "6dd01a6eb2e307d9a23e4ad6d2c418cf4d1d168b"
D = "research/core_synthesis_2026_12_02/stage12/"
M = "S12_R/R1PRE/A1/"


def rows(repo, path, rev=P):
    raw = subprocess.check_output(["git", "-C", repo, "show", f"{rev}:{D}{path}"])
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))


def mgh(repo):
    pool = rows(repo, M + "pooled/series.csv", S)
    batches = [rows(repo, M + f"B{i}/open/series.csv", S) for i in (1, 2, 3)]
    assert (
        pool == [item for batch in batches for item in batch]
        and len({r["id"] for r in pool}) == 300
    )
    for cohort in (batches[-1], pool):
        pos = [r for r in cohort if int(r["events"])]
        print(
            "n / eventful / events",
            len(cohort),
            len(pos),
            sum(int(r["events"]) for r in pos),
        )
        for arm in ("B0", "R1", "Q1"):
            print(
                arm,
                "hit / midpoint / half (%)",
                *[
                    round(
                        100
                        * mean(int(r[f"{arm}_{key}"]) / int(r["events"]) for r in pos),
                        5,
                    )
                    for key in ("hit", "mid", "half")
                ],
                "R",
                round(mean(int(r[arm + "_R"]) for r in cohort), 4),
            )
    assert all(int(r["Q1_R"]) > int(r["B0_R"]) for r in pool)


def x30_counts(n_views):
    """Count legal references and S7 rounding differences without any scores."""
    ids = np.arange(n_views)
    refs = (
        ids
        if n_views <= 1500
        else np.unique(np.linspace(0, n_views - 1, 1500, dtype=np.int64))
    )
    # Separation >=240 with 60-point stride excludes the seven indices i-3..i+3.
    illegal = np.searchsorted(refs, ids + 4) - np.searchsorted(refs, ids - 3)
    legal = len(refs) - illegal
    exact = (3 * legal + 9) // 10
    actual = np.ceil(legal.astype(np.float32) * np.float32(0.30)).astype(int)
    capacity = math.ceil(0.30 * len(refs))
    return legal, exact, actual, capacity


def audit_roster(index):
    counts = [x30_counts(int(row["T"]) // 60 - 3) for row in index.values()]
    windows = sum(len(legal) for legal, *_ in counts)
    diff = [int(np.count_nonzero(actual != exact)) for _, exact, actual, _ in counts]
    overflow = sum(
        np.count_nonzero(actual > capacity) for _, _, actual, capacity in counts
    )
    print(
        "x30 views, min legal, affected IDs, views, over capacity",
        windows,
        min(int(c[0].min()) for c in counts),
        sum(bool(n) for n in diff),
        sum(diff),
        overflow,
    )
    assert (windows, sum(bool(n) for n in diff), sum(diff), overflow) == (
        591977,
        94,
        32719,
        19989,
    )
    assert sum(bool(np.any(a > c)) for _, _, a, c in counts) == 10
    assert all(np.all(n[a > c] == 1500) for n, _, a, c in counts)
    keys = defaultdict(set)
    for r in index.values():
        keys[r["input_sha"]].add(r["group"])
    distinct = len({(r["input_sha"], r["train_end"]) for r in index.values()})
    print(
        "input SHA, SHA+cut, cross-group SHA",
        len(keys),
        distinct,
        sum(len(g) > 1 for g in keys.values()),
    )
    assert (
        len(keys) == 475 and distinct == 542 and all(len(g) == 1 for g in keys.values())
    )


def layout(z, period=60):
    """One uint8 RGB image from an already normalized 240-point window."""
    z = np.asarray(z, dtype=float)
    if z.shape != (240,) or not np.isfinite(z).all() or period not in (60, 80, 120):
        raise ValueError("expected 240 finite values and a supported layout")
    q = np.floor(255 * np.clip(z, 0, 1) + 0.5).astype(np.uint8)
    r = 240 // period
    panorama = np.tile(q, (48, 1))
    local = q.reshape(r, period).repeat(r, axis=1).repeat(192 // r, axis=0)
    return np.vstack((panorama, local))[:, :, None].repeat(3, axis=2)


def interpolate(a, axis):
    """16-fold bilinear factor along one axis with half-pixel centers."""
    t = np.clip((np.arange(16 * a.shape[axis]) + 0.5) / 16 - 0.5, 0, a.shape[axis] - 1)
    i = np.floor(t).astype(int)
    j = np.minimum(i + 1, a.shape[axis] - 1)
    f = (t - i).reshape((-1, 1) if axis == 0 else (1, -1))
    return np.take(a, i, axis=axis) * (1 - f) + np.take(a, j, axis=axis) * f


def read_local(a, period=60):
    """Reference readout for synthetic distance grids only, evaluated in float64."""
    a = np.asarray(a, dtype=float)
    if a.shape != (15, 15) or not np.isfinite(a).all() or period not in (60, 80, 120):
        raise ValueError("invalid grid or period")
    r = 240 // period
    parts = []
    for local in np.split(a[3:], r, axis=0):
        h = interpolate(interpolate(local, 0), 1)
        v = np.sort(h, axis=0)[-len(h) // 4 :].mean(0)
        parts.append(v.reshape(period, r).mean(1))
    return np.concatenate(parts)


def select(scores, starts, gap=120):
    """Operate on one pre-averaged score per candidate, including invalid slots."""
    scores = np.asarray(scores, dtype=float)
    starts = np.asarray(starts)
    picks = []
    for j in np.lexsort((starts, -scores)):
        if np.isfinite(scores[j]) and all(
            abs(int(starts[j]) - s) >= gap for s in picks
        ):
            picks.append(int(starts[j]))
            if len(picks) == (len(scores) + 99) // 100:
                break
    return picks


def fixtures():
    z = np.arange(240) / 255
    for p in (60, 80, 120):
        image = layout(z, p)
        r = 240 // p
        assert image.shape == (240, 240, 3) and image.dtype == np.uint8
        assert np.array_equal(image, image[:, :, [1, 2, 0]])
        assert (image[:48, :, 0] == np.arange(240)).all()
        local = image[48:, :, 0].reshape(r, 192 // r, p, r)
        assert (local == np.arange(240).reshape(r, 1, p, 1)).all()
        for band in range(r + 1):
            a = np.zeros((15, 15))
            expect = np.zeros(240)
            if band == 0:
                a[:3] = 1
            else:
                start = 3 + (band - 1) * (12 // r)
                a[start : start + 12 // r] = 1
                expect[(band - 1) * p : band * p] = 1
            np.testing.assert_array_equal(read_local(a, p), expect)
    a = np.zeros((15, 15))
    a[9:12, 4] = 1
    v = read_local(a)
    assert np.array_equal(np.flatnonzero(v > 0), np.arange(134, 142))
    print(
        "synthetic V4 input [136,140), interpolation support",
        np.flatnonzero(v > 0).tolist(),
    )
    # A plateau with one non-finite window and then only one usable slot.
    grid = 60 * np.arange(101)
    ties = np.ones(101)
    ties[0] = np.nan
    assert select(ties, grid) == [60, 180]
    ties[2:] = np.nan
    assert select(ties, grid) == [60]
    # Test quantization and indices on both sides of every seam.
    for t in (0, 15, 16, 59, 60, 119, 120, 137, 179, 180, 239):
        x = np.zeros(240)
        x[t] = 0.49 / 255
        assert not layout(x).any()
        x[t] = 0.51 / 255
        pix = layout(x)[:, :, 0]
        assert pix.sum() == 240 and (pix[:48, t] == 1).all()
        b, j = divmod(t, 60)
        assert (pix[48 + 48 * b : 96 + 48 * b, 4 * j : 4 * j + 4] == 1).all()
    # G1 and an extra G0 ranking test. Index 11 is blocked by index 10.
    for t, n in [(9600, 77), (11040, 101)]:
        grid = np.arange(4800, t - 239, 60)
        scores = np.zeros(len(grid))
        scores[[10, 11, 12, 18]] = [4, 3, 2, 1]
        assert len(grid) == n
        primary = select(scores, grid)
        pressure = select(scores, grid, 480)
        assert primary == ([5400] if n == 77 else [5400, 5520])
        assert pressure == ([5400] if n == 77 else [5400, 5880])
        print("n, K, picks at gap 120 and 480", n, (n + 99) // 100, primary, pressure)


def dev(repo):
    manifest = rows(repo, "S12_R/R01/index.csv")
    index = {r["id"]: r for r in manifest}
    assert len(manifest) == 559 and len({r["group"] for r in manifest}) == 226
    audit_roster(index)
    original = [r for r in rows(repo, "S12_R/R01/series.csv") if r["system"] == "B0"]
    assert len(original) == 559
    base = {r["id"]: r for r in original}
    assert len(index) == 559 and index.keys() == base.keys()
    events = defaultdict(list)
    for r in rows(repo, "S12_TAXONOMY/full/events.csv"):
        a, b = int(r["start"]), int(r["end"])
        meta = index[r["id"]]
        assert int(meta["train_end"]) <= a < b <= int(meta["T"])
        events[r["id"]].append((a, b))
    ledger = []
    image = cand = slots = points = segments = eligible = 0
    for name, r in base.items():
        meta = index[name]
        assert meta["group"] == r["group"]
        assert (meta["T"], meta["train_end"]) == (r["T"], r["train_end"])
        t, cut = int(meta["T"]), int(meta["train_end"])
        grid = range(cut, t // 60 * 60 - 239, 60)
        n = len(grid)
        k = (n + 99) // 100
        starts = sorted(json.loads(r["starts"]))
        assert (
            n > 15 * (k - 1)
            and n == int(meta["candidates"]) == int(r["candidates"])
            and k == len(starts) == int(r["K"])
        )
        assert all(s in grid for s in starts)
        assert all(v - u >= 120 for u, v in pairwise(starts))
        image += len(range(0, t - 239, 60))
        cand += n
        slots += k
        eligible += cut >= 4800
        intervals = []
        for s in starts:
            if intervals and s <= intervals[-1][1]:
                intervals[-1][1] = s + 240
            else:
                intervals.append([s, s + 240])
        segments += len(intervals)
        points += sum(v - u for u, v in intervals)
        hits = 0
        for a, b in events[name]:
            mid = (a + b - 1) // 2
            c = sum(max(0, min(b, v) - max(a, u)) for u, v in intervals)
            hits += c > 0
            ledger.append(
                (
                    r["group"],
                    name,
                    b - a,
                    c > 0,
                    any(u <= mid < v for u, v in intervals),
                    2 * c >= b - a,
                    mid < grid[-1] + 240,
                )
            )
        assert len(events[name]) == int(r["events"]) and hits == int(r["event_hits"])
    assert (image, cand, slots, eligible) == (591977, 465517, 4935, 303)
    assert (points, segments, len(ledger)) == (947340, 2864, 15054)
    print("views, candidates, K, F2 eligible", image, cand, slots, eligible)
    print("U, R, pressure U, R", points, segments, 240 * slots, slots)
    print(
        "K=1, aligned cut",
        sum(int(r["K"]) == 1 for r in base.values()),
        sum(int(r["train_end"]) % 60 == 0 for r in base.values()),
    )
    fractions = np.array([int(r["K"]) / int(r["candidates"]) for r in base.values()])
    print(
        "IDs above 5% / largest K/n (%)",
        int((fractions > 0.05).sum()),
        float(fractions.max() * 100),
    )
    short = defaultdict(list)
    for name, ev in events.items():
        if ev:
            short[base[name]["group"]].append(mean(b - a <= 60 for a, b in ev))
    print(
        "short-event weight in overall macro (%)",
        round(100 * mean(mean(z) for z in short.values()), 5),
    )
    print("unreachable midpoints", sum(not row[-1] for row in ledger))
    for lo, hi in [
        (0, float("inf")),
        (0, 60),
        (0, 1),
        (1, 60),
        (60, 240),
        (240, float("inf")),
    ]:
        groups = defaultdict(lambda: defaultdict(list))
        for group, name, width, *flags in ledger:
            if lo < width <= hi:
                groups[group][name].append(flags)
        avg = np.mean(
            [
                np.mean([np.mean(z, axis=0) for z in ids.values()], axis=0)
                for ids in groups.values()
            ],
            axis=0,
        )
        total = sum(len(z) for ids in groups.values() for z in ids.values())
        if lo == 0 and hi == float("inf"):
            assert (len(groups), sum(map(len, groups.values())), total) == (
                225,
                558,
                15054,
            )
            np.testing.assert_allclose(
                100 * avg, [61.7394, 56.2139, 53.1383, 97.4000], atol=0.00005, rtol=0
            )
        print(
            (lo, hi),
            "groups, ids, events",
            len(groups),
            sum(map(len, groups.values())),
            total,
            "hit / midpoint / half / reachable (%)",
            np.round(100 * avg, 4),
        )


def geometry():
    # Artificial readout vectors, not ViT predictions.
    starts = np.arange(0, 9600 - 239, 60)
    raw = np.random.default_rng(12345).random((len(starts), 240))
    bands = raw.reshape(-1, 4, 60)

    def scores(v, cut):
        x = np.zeros(9600)
        w = np.zeros_like(x)
        for i, y in zip(starts, v.reshape(-1, 240)):
            x[i : i + 240] += y
            w[i : i + 240] += 1
        x /= w
        return np.array([x[i : i + 240].mean() for i in range(cut, 9600 - 239, 60)])

    for cut in (4800, 4801):
        first = scores(raw, cut)
        print("cut, n, K", cut, len(first), (len(first) + 99) // 100)
        assert len(first) == (77 if cut == 4800 else 76)
        for name, v in [
            ("reverse60", bands[:, :, ::-1]),
            ("mean60", bands.mean(2).repeat(60, axis=1)),
            ("coarse16", raw.reshape(-1, 15, 16).mean(2).repeat(16, axis=1)),
            ("swap", np.roll(bands, -1, axis=1)),
        ]:
            delta = np.abs(scores(v, cut) - first)
            print(
                name, "max abs / count over 1e-12", delta.max(), (delta > 1e-12).sum()
            )
            if cut == 4800 and name in ("reverse60", "mean60"):
                assert delta.max() < 1e-12
            else:
                assert (delta > 1e-12).all()

    # Even a nonzero cut phase uses at most two sums per absolute 60-point band.
    residuals = []
    for r in range(60):
        v = bands.copy()
        for lo, hi in ((0, r), (r, 60)):
            if lo < hi:
                v[:, :, lo:hi] = v[:, :, lo:hi].mean(axis=2, keepdims=True)
        a = scores(raw, 4800 + r)
        b = scores(v, 4800 + r)
        residuals.append(np.max(abs(b - a)))
    print("60 phases, largest residual after two-piece mean", float(max(residuals)))
    assert max(residuals) < 1e-12


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O. Checks depend on assertions.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=str, help="Path inside the repository")
    parser.add_argument(
        "--dev-only",
        action="store_true",
        help="Do not read the separate MGH research commit",
    )
    args = parser.parse_args()
    if not args.dev_only:
        mgh(args.repo)
    dev(args.repo)
    fixtures()
    geometry()
    print(
        "PASS: published ledgers and deterministic CPU fixtures only. No V4 inference."
    )
