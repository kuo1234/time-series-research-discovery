"""AD-v1 cohorts. Only truth() constructs label vectors."""

from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]))
from cohort import FAMILIES, LENGTHS, WIDTHS, sha

SEEDS = dict(SMOKE=2026122100, S1=2026122101, S2=2026122102,
             S3=2026122103, Q=2026122104, OLD=2026122002)
FORMAL = ("S1", "S2", "S3", "Q")
REAL = ("R_P11", "R_EXT6")
SEEDS.update(dict.fromkeys(REAL))


def _id(name):
    return sha(name.encode("utf-8"))[:24]


def _stress(seed, smoke):
    # Keep arithmetic and draw order identical to cohort.stress().
    for family, n, i in product(FAMILIES, (1440,) if smoke else LENGTHS, range(1 if smoke else 24)):
        rng = np.random.default_rng([seed, FAMILIES.index(family), n, i])
        t = np.arange(n, dtype=float)
        phase = 2 * np.pi * t / rng.integers(43, 156) + rng.uniform(0, 2 * np.pi)
        x = rng.normal(0, 0.16, n)
        if family == "sin":
            x += np.sin(phase) + 0.3 * np.cos(phase * 2)
        elif family == "square":
            x += np.sign(np.cos(phase))
        elif family == "chirp":
            x += np.sin(phase * (1 + 0.55 * t / n)) + 0.6 * t / n
        else:
            for j in range(1, n):
                x[j] += 0.91 * x[j - 1]
        w = WIDTHS[i % 6]
        a = int(rng.integers(240, n - w - 239))
        assert 240 <= a <= n - w - 240
        yield x, dict(family=family, T=n, i=i, start=a, end=a+w, width=w,
                      sign=1 if i < 12 else -1, strength=2 if (i // 6) % 2 == 0 else 4)


def _square(seed):
    t = np.arange(2880)
    for w, h, s, r in product(WIDTHS, (2, 4), (-1, 1), range(4)):
        rng = np.random.default_rng([seed, w, h, int(s > 0), r])
        a = int(rng.integers(720, 2160))
        noise = rng.normal(0, 0.16, len(t))
        block = _id(f"ad-v1/Q/{seed}/square_q/2880/{w}/{h}/{s}/{r}")
        for condition in ("outside", "inside", "cross"):
            if condition == "cross":
                if w == 1:
                    continue
                c, v = a + w // 2, s if r % 2 == 0 else -s
            else:
                c, v = a - (144 - w) // 2, s if condition == "outside" else -s
            platform = v * (1 - 2 * (((t - c) // 144) % 2))
            assert np.count_nonzero(np.diff(platform[a:a+w])) == int(condition == "cross")
            yield platform + noise, dict(family="square_q", T=len(t), i=r, start=a,
                end=a+w, width=w, sign=s, strength=h, h=h, s=s, r=r,
                condition=condition, block=block)


def _cases(batch):
    seed = SEEDS[batch]
    pairs = _square(seed) if batch == "Q" else _stress(seed, batch == "SMOKE")

    def identifier(name):
        return _id(f"mp/{seed}/{_id(name)}") if batch == "OLD" else _id(name)

    for j, (x, info) in enumerate(pairs):
        family = info["family"]
        field = f"{family}/{len(x)}/{info['i']}"
        if batch == "Q":
            field = "square_q/2880/{width}/{h}/{s}/{r}/{condition}".format(**info)
        name = f"test/{field}" if batch == "OLD" else f"ad-v1/{batch}/{seed}/{field}"
        pair = identifier(name)
        z = x.copy()
        a, b = info["start"], info["end"]
        z[a:b] += info["sign"] * info["strength"] * x.std(ddof=0)
        assert np.count_nonzero(x != z) == b - a and np.all(x[a:b] != z[a:b])
        if batch == "SMOKE" and j == 0:
            tail = (_id(name + "/tail"), _id(name + "/tail/0"), x[:-7].copy(),
                    dict(info, T=len(x)-7, start=None, end=None, width=0,
                         sign=0, strength=0, side="tail"))
        for flag, v in enumerate((x, z)):
            yield pair, identifier(f"{name}/{flag}"), v, dict(info, side="injected" if flag else "normal")
    if batch == "SMOKE":
        yield tail


def inputs(batch):
    if batch in REAL:
        import real
        for meta, x, _ in real.rows(batch):
            yield meta, x
        return
    for pair, key, x, info in _cases(batch):
        x = np.ascontiguousarray(x, dtype="<f8")
        assert np.isfinite(x).all() and x.std() > 0
        yield dict(cohort=batch, seed=SEEDS[batch], source=info["family"],
                   group=info.get("block", info["family"]), key=key, pair=pair,
                   T=len(x), windows=1+(len(x)-240)//60, input_sha256=sha(x.tobytes())), x


def truth(batch):
    if batch in REAL:
        import real
        return real.truth(batch)
    out = {}
    for pair, key, _, info in _cases(batch):
        y = np.zeros(info["T"], bool)
        if info["side"] == "injected":
            y[info["start"]:info["end"]] = True
        assert key not in out
        out[key] = dict(info, pair=pair, y=y)
    return out


def manifest(batch):
    d = pd.DataFrame([dict(m, status="pending") for m, _ in inputs(batch)])
    n = {"SMOKE": 9, "Q": 544, "R_P11": 492, "R_EXT6": 42}.get(batch, 576)
    assert len(d) == d.key.nunique() == n
    assert d.input_sha256.nunique() == (488 if batch == "R_P11" else n)
    if batch in REAL:
        assert d.pair.equals(d.key)
    elif batch != "SMOKE":
        assert d.pair.value_counts().eq(2).all()
    return d
