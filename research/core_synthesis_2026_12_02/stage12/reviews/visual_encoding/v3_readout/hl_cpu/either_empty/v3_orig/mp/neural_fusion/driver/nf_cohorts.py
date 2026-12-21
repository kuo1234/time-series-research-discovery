"""neural-v1 synthetic TEST batches (RUN.md F). Only truth() constructs labels.

Recipe = tri-v1 generator at 4841f6ea (its _stress/_square from the tri tree's
ad_validation/driver/cohorts.py, and a verbatim copy of tri-v1 _close with the
tag and batch name as parameters). With tag='tri-v1' the functions reproduce the
tri-v1 rosters exactly (tested in tests.py), with tag='tri-v2' the reserved v2
rosters (collision check only).
"""
from itertools import product

import numpy as np
import pandas as pd

import legacy
import nf

TAG = "neural-v1"
SEEDS = dict(nf.PLAN["seeds"])
EXPECTED = dict(nf.PLAN["expected_series"])
CLOSE = nf.PLAN["synthetic"]["close3"]


def old():
    return legacy.cohorts("tri").old  # tri tree's AD-v1.2 cohorts (generators)


def _close(seed, tag, batch):
    o = old()
    spec = CLOSE
    n = spec["T"]
    t = np.arange(n, dtype=float)
    for family, p, r in product(o.FAMILIES, range(len(spec["width_patterns"])), range(spec["repeats"])):
        widths = tuple(spec["width_patterns"][p])
        rng = np.random.default_rng([seed, o.FAMILIES.index(family), n, p, r])
        phase = 2 * np.pi * t / rng.integers(43, 156) + rng.uniform(0, 2 * np.pi)
        x = rng.normal(0, 0.16, n)
        if family == "sin":
            x += np.sin(phase) + 0.3 * np.cos(phase * 2)
        elif family == "square":
            x += np.sign(np.cos(phase))
        elif family == "chirp":
            x += np.sin(phase * (1 + 0.55 * t / n)) + 0.6 * t / n
        else:
            assert family == "ar"
            for j in range(1, n):
                x[j] += 0.91 * x[j - 1]
        span = sum(widths) + 240 * (len(widths) - 1)
        a = int(rng.integers(240, n - 240 - span + 1))
        sigma = x.std(ddof=0)
        amps = [(2, -2, 4 * (-1) ** j, -4 * (-1) ** j)[r] * sigma for j in range(len(widths))]
        name = f"{tag}/{batch}/{seed}/{family}/{p}/{r}"
        info = dict(T=n, family=family, block=o._id(name), p=p, pattern=widths, r=r)
        yield "", o._id(name + "/normal"), x, dict(info, side="normal", gap=None, amplitudes=[], events=[])
        for gap in spec["gaps"]:
            z, start, events = x.copy(), a, []
            for w, amp in zip(widths, amps, strict=True):
                end = start + w
                assert 240 <= start < end <= n - 240
                if events:
                    assert start - events[-1][1] == gap > 0
                z[start:end] += amp
                events.append((start, end))
                start = end + gap
            assert len(events) == len(widths) and np.count_nonzero(z != x) == sum(widths)
            yield "", o._id(f"{name}/gap/{gap}"), z, dict(
                info, side="injected", gap=gap, amplitudes=amps, events=events)


def kind(batch):
    if batch.startswith("CLOSE"):
        return "close"
    if batch.startswith("Q"):
        return "square"
    if batch.startswith("SMOKE"):
        return "smoke"
    return "stress"


def _cases(batch, seed=None, tag=TAG):
    o = old()
    seed = SEEDS[batch] if seed is None else seed
    k = kind(batch)
    if k == "close":
        yield from _close(seed, tag, batch)
        return
    pairs = o._square(seed) if k == "square" else o._stress(seed, k == "smoke")
    for j, (x, info) in enumerate(pairs):
        prefix = f"{tag}/{batch}/{seed}/"
        if k == "square":
            block = prefix + "{width}/{h}/{s}/{r}".format(**info)
            info["block"] = o._id(block)
            name = block + "/" + info["condition"]
        else:
            name = prefix + "{family}/{T}/{i}".format(**info)
        pair = o._id(name)
        z = x.copy()
        a, b = info["start"], info["end"]
        z[a:b] += info["sign"] * info["strength"] * x.std(ddof=0)
        assert np.count_nonzero(x != z) == b - a
        if k == "smoke" and j == 0:
            tail = ("", o._id(name + "/tail"), x[:-7].copy(),
                    dict(info, T=len(x) - 7, start=None, end=None, width=0,
                         sign=0, strength=0, side="tail"))
        yield pair, o._id(name + "/0"), x, dict(info, side="normal")
        yield pair, o._id(name + "/1"), z, dict(info, side="injected")
    if k == "smoke":
        yield tail


def inputs(batch, seed=None, tag=TAG):
    seed = SEEDS[batch] if seed is None else seed
    for pair, key, x, info in _cases(batch, seed, tag):
        x = np.ascontiguousarray(x, dtype="<f8")
        assert np.isfinite(x).all() and x.std() > 0
        yield dict(cohort=batch, seed=seed, source=info["family"],
                   group=info.get("block", info["family"]), key=key, pair=pair,
                   T=len(x), windows=1 + (len(x) - 240) // 60, input_sha256=nf.sha(x.tobytes())), x


def roster(batch, seed=None, tag=TAG, expected=None):
    d = pd.DataFrame([m for m, _ in inputs(batch, seed, tag)])
    n = (EXPECTED if expected is None else expected)[batch]
    assert len(d) == d.key.nunique() == d.input_sha256.nunique() == n
    if kind(batch) == "close":
        assert d.pair.eq("").all() and d.group.value_counts().eq(6).all()
    elif kind(batch) != "smoke":
        assert d[d.pair != ""].pair.value_counts().eq(2).all()
        if kind(batch) == "square":
            assert d.group.nunique() == 96
    return d


def truth(batch, seed=None, tag=TAG):
    """Reveal-only. key -> dict(events, widths, side, T, pair, block, ...)."""
    out = {}
    k = kind(batch)
    for pair, key, _, info in _cases(batch, seed, tag):
        y = np.zeros(info["T"], bool)
        if info["side"] == "injected":
            if k != "close":
                info["events"] = [(info["start"], info["end"])]
            for a, b in info["events"]:
                y[a:b] = True
        assert key not in out
        ev = nf.runs(y)
        if k != "close" and info["side"] == "injected":
            assert ev == [tuple(e) for e in info["events"]]
        if k == "close":
            assert [tuple(e) for e in info.get("events", [])] == ev
        rec = {kk: vv for kk, vv in info.items() if kk != "events"}
        rec.update(pair=pair, events=[(int(a), int(b)) for a, b in ev],
                   widths=[b - a for a, b in ev], T=int(info["T"]))
        rec.setdefault("block", pair)
        out[key] = rec
    return out
