"""REL1. No labels, sources, raw signal values or model calls in these decisions."""
from hashlib import sha256
import json
import math
from pathlib import Path


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(path):
    with Path(path).open("rb") as stream:
        return sha256(stream.read()).hexdigest()


def write(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, allow_nan=False, ensure_ascii=False, sort_keys=True)
        stream.write("\n")
    return digest(path)


def load(path, pin):
    require(digest(path) == pin, "seal mismatch")
    return json.loads(Path(path).read_text(encoding="utf-8"))


def boxes_ok(n, parents):
    end = 0
    for l, r, p in parents:
        require(all(type(v) is int for v in (l, r, p)) and end <= l <= p < r <= n, "bad parent")
        end = r


def best(d, start):
    return max(range(start, start + 5), key=lambda x: d[x])


def supply(d, parents):
    """At most 8 parents, two disjoint five-sample options per parent, no P0."""
    n = len(d)
    require(n and all(math.isfinite(x) for x in d), "invalid frozen scores")
    boxes_ok(n, parents)
    rows, failures = [], {}
    for i, (l, r, p) in enumerate(parents):
        # Allow immediate neighbours on both sides even within the P0 grid cell.
        grid = set(range(l + (-l) % 5, r - 4, 5)) | {p - 5, p + 1}
        starts = [x for x in grid if max(4, l) <= x and x + 5 <= min(r, n-4)
                  and not x <= p < x+5]
        def rank(x):
            return (-float(d[best(d, x)]), x)
        if not starts:
            failures[str(i)] = "no_grid"
            continue
        a = min(starts, key=lambda x: (abs(x+2-p), *rank(x)))
        options = [x for x in starts if abs(x-a) >= 5]
        if not options:
            failures[str(i)] = "no_pair"
            continue
        b = min(options, key=lambda x: ((x+2)//60 == p//60, *rank(x)))
        hi = [best(d, a), best(d, b)]
        vals = [float(d[t]) for t in hi]
        rows.append(dict(i=i, starts=[a, b], hi=hi, vals=vals, base=int(vals[1] > vals[0])))
    rows.sort(key=lambda v: (-max(v["vals"]), v["i"]))
    for row in rows[8:]:
        failures[str(row["i"])] = "cap"
    return dict(n=n, parents=parents, pool=rows[:8], skipped=failures, k=min(4, len(rows)))


# Relation order in tuple = candidate A, B after decoding each display permutation.
REL = ("NEW", "FIX", "SAME", "BG", "UNCLEAR")
ARMS = ("plain", "true", "sham")


def relation(text, order):
    tokens = text.split()
    require(len(tokens) == 2 and all(t in REL for t in tokens), "relation format")
    require(sorted(order) == [0, 1], "bad relation permutation")
    return tuple(tokens[order.index(i)] for i in range(2))


def point(text, order):
    require(sorted(order) == list(range(5)), "bad micro permutation")
    label = text.strip()
    require(label in list("ABCDE")+["NONE", "MULTIPLE", "UNSURE"], "point format")
    return order["ABCDE".index(label)] if label in list("ABCDE") else None


def decode_pair(replies, orders, reader):
    require(len(replies) == len(orders) == 2 and orders[0] != orders[1], "need two views")
    u, v = [reader(t, o) for t, o in zip(replies, orders)]
    return u if u == v else None


def pick(row, rel):
    # No forced switches on disagreement, ties or two weak replies.
    if rel is None:
        return row["base"], False
    require(len(rel) == 2 and all(t in REL for t in rel), "bad class")
    weights = [dict(NEW=2, FIX=1).get(t, 0) for t in rel]
    j = row["base"] if weights[0] == weights[1] else int(weights[1] > weights[0])
    return j, bool(weights[j])


def predictions(plan, votes):
    """Votes keyed by integer parent id, two micro offsets or None, three relation pairs."""
    pool, k = plan["pool"], plan["k"]
    require(set(votes) == {c["i"] for c in pool}, "missing or surplus vote")
    out = {name: {} for name in ("HEIGHT_GRID", "NEAR", "DIVERSE", "CENTER",
                                  "MICRO", "V4", "REFUSE", "PREFIX")}
    for arm in ARMS:
        out[arm+"_score"] = {}
        out[arm+"_micro"] = {}
    accepted, rejected = [], []
    for t, row in enumerate(pool):
        i, base = row["i"], row["base"]
        v = votes[i]
        coords = []
        for j, x in enumerate(row["starts"]):
            offset = v["offset"][j]
            require(offset is None or type(offset) is int and 0 <= offset < 5, "bad offset")
            coords.append(row["hi"][j] if offset is None else x+offset)
        choice, ok = pick(row, v["true"])
        (accepted if ok else rejected).append((i, coords[choice]))
        if t >= k:
            continue
        for arm in ARMS:
            j, _ = pick(row, v[arm])
            out[arm+"_score"][i] = row["hi"][j]
            out[arm+"_micro"][i] = coords[j]
        out["HEIGHT_GRID"][i] = row["hi"][base]
        out["NEAR"][i], out["DIVERSE"][i] = row["hi"]
        out["CENTER"][i] = row["starts"][base] + 2
        out["MICRO"][i] = coords[base]
    out["V4"] = dict((accepted + rejected)[:k])
    out["REFUSE"] = dict(accepted[:k])
    out["PREFIX"] = dict(list(out["HEIGHT_GRID"].items())[:len(out["REFUSE"])])
    for name, marks in out.items():
        require(len(marks) == (min(k, len(accepted)) if name in ("REFUSE", "PREFIX") else k),
                "slot count changed")
    return out
