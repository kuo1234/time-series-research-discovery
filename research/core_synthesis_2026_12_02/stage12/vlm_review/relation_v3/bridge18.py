"""Blind local handoff. The returned rows are private, never model input."""
from bisect import bisect_left
import hashlib
import json
import math
from operator import index

MAPS = ("raw", "smooth", "j14", "taper", "local")


def coordinates(seq, n):
    xs = sorted(index(i) for i in seq)
    if len(xs) != len(set(xs)) or any(i < 0 or i >= n for i in xs):
        raise ValueError("invalid positions")
    return xs


def build(maps, boxes, p0, retained):
    """One supplemental slot per file with an eligible disagreement. No truth."""
    if set(maps) != set(MAPS):
        raise ValueError("map names")
    n = len(maps["raw"])
    if not n or any(len(m) != n or not all(math.isfinite(float(x)) for x in m)
                    for m in maps.values()):
        raise ValueError("bad visual tracks")
    old = coordinates(retained, n)
    if len(p0) != len(boxes):
        raise ValueError("anchors")
    last = -1
    rows = []
    for (l, r), anchor in zip(boxes, p0):
        l, r, anchor = map(index, (l, r, anchor))
        if not last < l <= anchor < r <= n or anchor not in old:
            raise ValueError("parents or anchor")
        last = r
        votes = {}
        for name in MAPS:
            p = max(range(l, r), key=lambda i: float(maps[name][i]))
            j = bisect_left(old, p)
            if any(abs(p-t) < 3 for t in old[max(0, j-1):j+1]):
                continue
            votes.setdefault(p, []).append(name)
        if len(votes) < 2:
            continue
        order = sorted(votes, key=lambda p: (-len(votes[p]), -float(maps["raw"][p]), p))
        a, b = order[:2]
        rows.append(dict(lo=l, hi=r, anchor=anchor, stay=a, other=b,
                         pool=[[i, votes[i]] for i in order]))
    rows.sort(key=lambda row: (-len(row["pool"][1][1]), -len(row["pool"]), row["lo"]))
    return dict(n=n, boxes=[[index(l), index(r)] for l, r in boxes],
                anchors=list(map(index, p0)), keep=old, options=rows, k=int(bool(rows)))


def seal(case):
    payload = json.dumps(case, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


def apply(case, choice, expected):
    if seal(case) != expected or choice not in ("stay", "other"):
        raise ValueError("changed slate or unrecognized action")
    keep = case["keep"]
    if not case["options"]:
        if case["k"] or choice != "stay":
            raise ValueError("no slot")
        return list(keep)
    p = case["options"][0][choice]
    if case["k"] != 1 or any(abs(p-i) < 3 for i in keep):
        raise ValueError("budget or gap")
    return coordinates([*keep, p], case["n"])
