"""tri-v2. Only truth() constructs label vectors."""
import importlib.util
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OLD = HERE.parents[1] / "ad_validation/driver"
PROTOCOL = HERE.parent / "protocol.json"
PLAN = json.loads(PROTOCOL.read_bytes())
V1DRV = HERE.parents[1] / "tri_validation/driver"
FORMAL = ("S7", "S8", "S9", "CLOSE2", "Q3")
DEV = ("S4", "S5", "S6", "CLOSE", "Q2", "R_P11", "R_EXT6")
LEGACY = ("S1", "S2", "S3", "Q", *DEV)


def legacy_module(name):
    spec = importlib.util.spec_from_file_location("tri_v1_" + name, V1DRV / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


old = legacy_module("cohorts")
_id, sha = old._id, old.sha
FAMILIES, LENGTHS, WIDTHS, REAL = old.FAMILIES, old.LENGTHS, old.WIDTHS, old.REAL
SEEDS = {**{b: old.SEEDS[b] for b in LEGACY}, **PLAN["seeds"]}


def _close(seed):
    spec = PLAN["synthetic"]["close2"]
    n = spec["T"]
    t = np.arange(n, dtype=float)
    for family, p, r in product(FAMILIES, range(len(spec["width_patterns"])), range(4)):
        widths = tuple(spec["width_patterns"][p])
        rng = np.random.default_rng([seed, FAMILIES.index(family), n, p, r])
        # Same background arithmetic and random draws as old._stress, no old onset.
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
        span = sum(widths) + 240 * (len(widths)-1)
        a = int(rng.integers(240, n-240-span+1))
        sigma = x.std(ddof=0)
        amps = [(2, -2, 4*(-1)**j, -4*(-1)**j)[r] * sigma for j in range(len(widths))]
        name = f"tri-v2/CLOSE2/{seed}/{family}/{p}/{r}"
        info = dict(T=n, family=family, block=_id(name), p=p, pattern=widths, r=r)
        yield "", _id(name + "/normal"), x, dict(info, side="normal", gap=None, amplitudes=[], events=[])
        for gap in spec["gaps"]:
            z, start, events = x.copy(), a, []
            for w, amp in zip(widths, amps, strict=True):
                end = start + w
                assert 240 <= start < end <= n-240
                if events:
                    assert start - events[-1][1] == gap > 0
                z[start:end] += amp
                events.append((start, end))
                start = end + gap
            assert len(events) == len(widths) and np.count_nonzero(z != x) == sum(widths)
            yield "", _id(f"{name}/gap/{gap}"), z, dict(
                info, side="injected", gap=gap, amplitudes=amps, events=events)


def _cases(batch):
    seed = SEEDS[batch]
    if batch == "CLOSE2":
        yield from _close(seed)
        return
    pairs = old.old._square(seed) if batch == "Q3" else old.old._stress(seed, batch == "SMOKE2")
    for j, (x, info) in enumerate(pairs):
        prefix = f"tri-v2/{batch}/{seed}/"
        if batch == "Q3":
            block = prefix + "{width}/{h}/{s}/{r}".format(**info)
            info["block"] = _id(block)
            name = block + "/" + info["condition"]
        else:
            name = prefix + "{family}/{T}/{i}".format(**info)
        pair = _id(name)
        z = x.copy()
        a, b = info["start"], info["end"]
        z[a:b] += info["sign"] * info["strength"] * x.std(ddof=0)
        assert np.count_nonzero(x != z) == b - a
        if batch == "SMOKE2" and j == 0:
            tail = ("", _id(name + "/tail"), x[:-7].copy(),
                    dict(info, T=len(x)-7, start=None, end=None, width=0,
                         sign=0, strength=0, side="tail"))
        yield pair, _id(name + "/0"), x, dict(info, side="normal")
        yield pair, _id(name + "/1"), z, dict(info, side="injected")
    if batch == "SMOKE2":
        yield tail


def inputs(batch):
    if batch in LEGACY:
        yield from old.inputs(batch)
        return
    for pair, key, x, info in _cases(batch):
        x = np.ascontiguousarray(x, dtype="<f8")
        assert np.isfinite(x).all() and x.std() > 0
        yield dict(cohort=batch, seed=SEEDS[batch], source=info["family"],
                   group=info.get("block", info["family"]), key=key, pair=pair,
                   T=len(x), windows=1+(len(x)-240)//60, input_sha256=sha(x.tobytes())), x


def truth(batch):
    if batch in LEGACY:
        return old.truth(batch)
    else:
        out = {}
        for pair, key, _, info in _cases(batch):
            y = np.zeros(info["T"], bool)
            if info["side"] == "injected":
                if batch != "CLOSE2":
                    info["events"] = [(info["start"], info["end"])]
                for a, b in info["events"]:
                    y[a:b] = True
            assert key not in out
            out[key] = dict(info, pair=pair, y=y)
    for v in out.values():
        edges = np.flatnonzero(np.diff(np.r_[False, v["y"], False])).tolist()
        events = list(zip(edges[::2], edges[1::2], strict=True))
        assert v.get("events", []) == events
        v.update(events=events, widths=[b-a for a, b in events])
        v.setdefault("block", v["pair"])
    return out


def manifest(batch):
    if batch in LEGACY:
        return old.manifest(batch)
    d = pd.DataFrame([dict(m, status="pending") for m, _ in inputs(batch)])
    assert len(d) == d.key.nunique() == d.input_sha256.nunique() == PLAN["expected_series"][batch]
    if batch == "CLOSE2":
        assert d.pair.eq("").all() and d.group.value_counts().eq(6).all()
    else:
        assert d[d.pair != ""].pair.value_counts().eq(2).all()
        if batch == "Q3":
            assert d.group.nunique() == 96
    return d
