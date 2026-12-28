"""Opening process only. One file at a time. No blind module imports this."""
from bisect import bisect_left
from itertools import product
from operator import index


def cells(n, events, d0, raw, smooth, retained):
    """All events including misses. Retained includes D0. Do not publish private IDs."""
    tracks = []
    for points in (d0, raw, smooth, retained):
        v = sorted(set(map(index, points)))
        if v and (v[0] < 0 or v[-1] >= n):
            raise ValueError("position")
        tracks.append(v)
    if not set(tracks[0]).issubset(tracks[3]):
        raise ValueError("missing D0")
    counts = {key: 0 for key in product(("single", "short2", "long"), ("0", "1"),
                                      ("0", "1"), ("0", "1"), ("0", "1"))}
    last = -1
    for l, r in events:
        l, r = index(l), index(r)
        if not last < l < r <= n:
            raise ValueError("need ordered maximal runs")
        last = r
        group = "single" if r-l == 1 else "short2" if r-l <= 60 else "long"
        bits = tuple(str(int(bisect_left(v, r) > bisect_left(v, l))) for v in tracks)
        counts[(group, *bits)] += 1
    return counts
