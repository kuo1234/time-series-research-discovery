"""Second post-open falsification. Add TWO exchanges only on sustained visual bands."""
import numpy as np
from scipy.ndimage import maximum_filter1d

from geometry import safe
from predict import rank, flank, exchanges


def experiments(p, x):
    lanes = [rank(x[k]) for k in ("d", "fine", "local")]
    z = np.stack([v-flank(v) for v in lanes])
    prominence = np.median(maximum_filter1d(z, 5, axis=1, mode="nearest"), axis=0)
    first = [v for v, _ in exchanges(p, "GAIN") if prominence[v] < .25]
    second = [v for v, _ in exchanges(p, "TWO") if prominence[v] < .25 and v not in first]
    l = lanes[2]
    l4 = p.top(l)
    anchor = {v: next(int(t) for (a, b), t in zip(x["boxes"], x["p0"]) if a <= v < b)
              for v in second}
    other = {"G": p.g, "SPIRE": p.spire}
    for percentage in (70, 80, 90):
        high = (p.m >= percentage/100).astype(int)
        sums = np.r_[0, high.cumsum()]
        for shape in ("LINK", "CORE", "WIDE", "RUN"):
            drop = set(first)
            for v in second:
                if len(drop) >= min(4, len(p.cells)):
                    break
                a, b = sorted((v, anchor[v]))
                if b-a > 60 or not safe(p.n, p.d, p.d-drop-{v}):
                    continue
                starts = np.arange(max(0, b-60), min(a, p.n-61)+1)
                support = max(sums[starts+61]-sums[starts])/61
                band = high[a:b+1].mean()
                accept = dict(LINK=band >= .8, CORE=band == 1, WIDE=band >= .8 and support >= .8,
                              RUN=support == 1)[shape]
                if accept:
                    drop.add(v)
            for name, score in other.items():
                for mode in ("APPEND", "RERANK"):
                    new = l4[:len(first)]
                    if len(drop) > len(first):
                        if mode == "RERANK":
                            new = []
                        for t in p.top(score):
                            if t//60 not in {u//60 for u in new}:
                                new.append(t)
                            if len(new) == len(drop):
                                break
                    yield f"{shape}_{percentage}_{name}_{mode}", sorted(drop), sorted(new)
