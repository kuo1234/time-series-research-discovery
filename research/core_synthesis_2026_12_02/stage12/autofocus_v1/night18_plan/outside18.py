"""Independent of scoring. Use NIGHT16 legal, disjoint starts and replayed CTX."""
from operator import index

import numpy as np
from scipy.stats import rankdata


def marks(v, starts):
    pos = np.array([i for s in starts for i in range(s, s+61)], dtype=int)
    keep = []
    for i in pos[np.lexsort((pos, -v[pos]))]:
        if all(abs(i-t) >= 3 for t in keep):
            keep.append(int(i))
            if len(keep) == 25:
                return keep
    raise ValueError("unfilled K5")


def propose(ctx, novel, ink, fine, local):
    """ctx in original order. novel prefiltered against entire old pool and PEAK."""
    ctx, novel = [list(map(index, ss)) for ss in (ctx, novel)]
    x, a, b = [np.asarray(v, dtype=float) for v in (ink, fine, local)]
    if not 5 <= len(ctx) <= 10 or len(novel) > 4 or x.ndim != 1 or not x.size:
        raise ValueError("K5 pool")
    if any(v.shape != x.shape or not np.isfinite(v).all() for v in (x, a, b)):
        raise ValueError("invalid maps")
    pool = sorted(ctx + novel)
    if pool[0] < 0 or pool[-1]+61 > len(x) or any(j-i < 61 for i, j in zip(pool, pool[1:])):
        raise ValueError("geometry")
    def mid(v):
        return (rankdata(v, method="average")-.5)/len(v)
    evidence = np.minimum(mid(a), mid(b))
    joint = np.minimum(mid(x), evidence)
    point = mid(x) + .12*evidence

    def value(s):
        # Charge at most three separated peaks. Ties keep the earlier pool entry.
        order = sorted(range(s, s+61), key=lambda i: -joint[i])
        used = []
        for i in order:
            if all(abs(i-t) >= 3 for t in used):
                used.append(i)
                if len(used) == 3:
                    return sum(max(0., joint[t]-.80) for t in used)
        raise ValueError("bad window")

    windows = {"W0": ctx[:5]}
    for name, options in (("W1", ctx[4:]), ("W2", ctx[4:]+novel)):
        windows[name] = ctx[:4]+[max(options, key=value)]
    output = {}
    for w, starts in windows.items():
        for m, score in (("M0", x), ("M1", point)):
            output[w+"_"+m] = dict(starts=starts, marks=marks(score, starts))
    return output
