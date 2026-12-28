"""Blind REL2 decisions. No file labels, sources, event IDs or raw signals."""
from hashlib import sha256
from itertools import product
from legacy import boxes_ok, pick, require


def cover(n, ref, kept, width=61):
    """Every width-long interval inside [0,n) containing ref also hits kept."""
    require(width > 0 and 0 <= ref < n, "bounds")
    # Eligible starts are integers in [left,right]. Cover them by a union.
    left, right = max(0, ref-width+1), min(ref, n-width)
    for p in sorted(kept):
        require(0 <= p < n, "kept point")
        if p-width+1 > left:
            break
        left = max(left, p+1)
    return left > right


def protected(n, parents, ref, proposal):
    """Same frames. Roll back locally without observing any labels."""
    require(ref.keys() == proposal.keys(), "different frame sets")
    result = {}
    for i, h in ref.items():
        x = proposal[i]
        l, r, p = parents[i]
        require(l <= x < r and x != p and l <= h < r and h != p, "bad extra")
        result[i] = x if cover(n, h, [p, x]) else h
    return result


def valid(n, parents, marks, k):
    boxes_ok(n, parents)
    require(len(marks) == k and len(set(marks.values())) == k, "bad budget")
    for i, x in marks.items():
        require(type(i) is int and 0 <= i < len(parents) and type(x) is int, "bad key")
        l, r, p = parents[i]
        require(l <= x < r and x != p, "bad position")


def factorial(plan, votes):
    """B=frame membership, G=grid selection, P=point. B never uses G's choice."""
    n, parents, pool, k = (plan[x] for x in ("n", "parents", "pool", "k"))
    require(len(pool) <= 8 and k == min(4, len(pool)), "unexpected plan")
    require(len(pool) == len(votes) and set(votes) == {r["i"] for r in pool}, "votes")
    out, orders = {}, {}
    original = [r["i"] for r in pool]
    rows = {r["i"]:r for r in pool}

    def positions(order, selection, micro, center=False):
        marks = {}
        for i in order[:k]:
            row, v = rows[i], votes[i]
            j = row["base"] if selection is None else pick(row, v[selection])[0]
            start, hi = row["starts"][j], row["hi"][j]
            offset = v["offset"][j] if micro else None
            require(offset is None or type(offset) is int and 0 <= offset < 5, "offset")
            x = start+2 if center else hi if offset is None else start+offset
            require(start <= x < start+5, "grid")
            marks[i] = x
        return marks

    for mark in ("true", "plain", "sham"):
        accept, decisive = [], []
        for i in original:
            rel = votes[i][mark]
            if pick(rows[i], rel)[1]:
                accept.append(i)
                if rel[0] != rel[1]:
                    decisive.append(i)
        for tag, yes in (("all", accept), ("decisive", decisive)):
            order = yes + [i for i in original if i not in yes]
            orders[mark+"_"+tag] = order
            if tag == "decisive":
                out[mark+"_tie_off"] = positions(order, mark, True)
                continue
            for b,g,p in product((0,1), repeat=3):
                out[f"{mark}_{b}{g}{p}"] = positions(order if b else original,
                                                     mark if g else None, p)
        first = original[:k]
        alt = next((i for i in accept if i not in first), None)
        if alt is not None:
            first = first[:-1] + [alt]
        out[mark+"_last"] = positions(first, mark, True)
    out["CENTER"] = positions(original, None, False, True)
    out["HASH"] = positions(sorted(original, key=lambda i: sha256(
        f"REL2|4218431|{n}|{parents[i]}".encode()).digest()), None, False)
    out["MICRO2_L61"] = protected(n, parents, out["true_000"], out["true_001"])
    for marks in out.values():
        valid(n, parents, marks, k)
    return out, orders


def full(record, n):
    """Original LOCAL2 private record. Preserve both the historical and lifted grids."""
    parents = [b["b"] for b in record["parents"]]
    arms = {}
    for name in ("HEIGHT","ADD1","EXTRA_MICRO","EXTRA_SEC_MAX","EXTRA_CENTER","EXTRA_MIRROR"):
        marks = {}
        for i, row in enumerate(record["parents"]):
            xs = row["extras"][name]
            require(len(xs) <= 1, "one extra per frame")
            if xs:
                marks[i] = xs[0]
        valid(n, parents, marks, len(marks))
        arms[name] = marks
    h, a = arms["HEIGHT"], arms["ADD1"]
    m = arms["EXTRA_MICRO"]
    require(h.keys() == a.keys() and m.keys() <= a.keys(), "frame nesting")
    require(all(a[i] == x for i,x in m.items()), "ADD1 and grid disagree")
    for name in ("SEC_MAX","CENTER","MICRO","MIRROR"):
        sub = arms["EXTRA_"+name]
        require(sub.keys() == m.keys(), "common frames")
        arms["LIFT_"+name] = h | sub
    arms["OUT_ONLY"] = a | {i:h[i] for i in m}
    for name in ("LIFT_MICRO","OUT_ONLY","ADD1"):
        arms[name+"_L61"] = protected(n, parents, h, arms[name])
    return parents, arms
