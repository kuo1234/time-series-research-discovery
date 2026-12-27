"""Propose new disjoint windows outside the original ten; bill every visible position."""
import numpy as np
from scipy.ndimage import maximum_filter1d
from base16 import shared, old, require

KSET = (1, 3, 5)
POOLS = ("CTX", "B16", "B_CLUSTER", "B_SOLO", "B_TOKEN", "B_RANDOM", "B_SHIFT")


def marks(score, starts, count=None, gap=3):
    count = 5*len(starts) if count is None else count
    pos = np.asarray([i for s in starts for i in range(s, s+61)], dtype=int)
    require(len(np.unique(pos)) == len(pos) and all(0 <= s <= len(score)-61 for s in starts),
            "bad window geometry")
    out = []
    for i in pos[np.lexsort((pos, -score[pos]))]:
        if len(out) == count:
            break
        if all(abs(int(i)-j) >= gap for j in out):
            out.append(int(i))
    require(len(out) == count, "mark budget")
    return out


def signals(x):
    # Reuse only visual maps. No raw signal or horizontal label shifts.
    ink = x["ink"]
    padded = np.pad(ink, 8, mode="edge")
    flank = np.stack([padded[8+t:8+t+len(ink)] for t in (-8,-6,-4,-3,3,4,6,8)])
    contrast = np.maximum(ink-np.median(flank, axis=0), 0.)
    fine = old.mid(x["fine"])
    local = old.mid(x["local"])
    token = np.minimum(fine, local)
    solo = np.minimum(old.mid(contrast), np.maximum(fine, local))
    solo[(ink <= 0) | (contrast <= 0)] = 0.
    return solo, token


def tops(values, legal, group):
    if group:
        # Votes from distinct, moderately strong peaks, no benefit for flat plateaus.
        peak = (values >= .85) & (values == maximum_filter1d(values, 5, mode="nearest"))
        for lag in (1, 2):
            peak[lag:] &= values[lag:] > values[:-lag]
        c = np.r_[0, np.cumsum(np.where(peak, np.rint(1000*(values-.8)), 0).astype(np.int64))]
        mass = c[legal+61]-c[legal]
        order = np.lexsort((legal, -values[legal+30], -mass))
        return legal[order[mass[order] > 0]]
    legal = legal[values[legal+30] > 0]
    return legal[np.lexsort((legal, -values[legal+30]))]


def alternate(orders, limit):
    iters = [iter(row) for row in orders]
    starts = []
    while len(starts) < limit and iters:
        it = iters.pop(0)
        for s in it:
            if all(abs(int(s)-t) >= 61 for t in starts):
                starts.append(int(s))
                iters.append(it)
                break
    return starts


def propose(x):
    if not len(x["boxes"]):
        return dict(first=None, pools={}, output={}, reason="no_parent")
    replay = shared.predict({k:x[k] for k in shared.KEYS}, x["boxes"])
    first = replay["first"]["peak"][0]
    ctx = [int(w[0]) for w in replay["arms"]["context"][:10]]
    n = len(x["d"])
    legal, _ = shared.outside(n, x["boxes"], first)
    blocked = np.zeros(n-60, bool)
    for s in ctx:
        blocked[max(0, s-60):s+61] = True
    novel = legal[~blocked[legal]]
    solo, token = signals(x)
    rng = np.random.default_rng(16)
    orders = dict(cluster=tops(solo, novel, True), solo=tops(solo, novel, False),
                  token=tops(token, novel, False), random=rng.permutation(novel),
                  shift=tops(np.roll(solo, n//2), novel, True))
    pools, output, inserted = {}, {}, {}
    for name in POOLS:
        kinds = ["cluster", "solo"] if name == "B16" else [name[2:].lower()]
        fresh = [] if name == "CTX" else alternate([orders[t] for t in kinds], min(4, len(ctx)))
        if name in ("B_RANDOM", "B_SHIFT"):
            fresh = fresh[:inserted["B16"]]
        inserted[name] = len(fresh)
        # Interleave new candidates at positions 1, 5, 7 and 9. Always fill from CTX.
        pool, index = [], 0
        for i in range(len(ctx)):
            if i in (0, 4, 6, 8) and fresh:
                pool.append(fresh.pop(0))
            else:
                pool.append(ctx[index])
                index += 1
        pools[name] = pool
        for k in KSET:
            starts = pool[:k]
            output[f"{name}/{k}"] = dict(starts=starts, marks=marks(x["ink"], starts))
    return dict(first=first, pools=pools, output=output, inserted=inserted, legal=len(legal), novel=len(novel),
                reason="ok" if len(ctx) >= 5 else "short_pool")
