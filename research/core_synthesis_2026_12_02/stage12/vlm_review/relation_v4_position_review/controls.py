"""Blind position controls for the host. No labels, models, or file I/O.

Coordinates here are absolute zero-based integer sample indices unless noted.
Use only in a shadow copy. No function certifies that a change preserves events.
"""
import json
from math import isfinite
from operator import index


def integer(x):
    if isinstance(x, bool):
        raise ValueError("Boolean index")
    return index(x)


def ordered(points):
    return tuple(sorted(integer(x) for x in points))


def spaced(points):
    return all(b - a >= 3 for a, b in zip(points, points[1:]))


def partition(starts, points):
    starts = tuple(integer(x) for x in starts)
    points = ordered(points)
    if len(starts) != 5 or starts[0] < 0 or any(b - a < 61 for a, b in zip(starts, starts[1:])):
        raise ValueError("five ordered disjoint windows")
    windows = tuple(tuple(p for p in points if a <= p < a + 61) for a in starts)
    if len(points) != 25 or not spaced(points) or sum(windows, ()) != points:
        raise ValueError("invalid global geometry")
    return windows


def check_file(starts, original, proposed):
    old, new = partition(starts, original), partition(starts, proposed)
    for a, b in zip(old, new):
        if len(a) != len(b) or len(set(b) - set(a)) > 2:
            raise ValueError("quota or edit cap")
    return old, new


def flanks(old, new):
    """All dropped O marks flanked within 2, reported as (left, O, right)."""
    incoming = ordered(set(new) - set(old))
    if len(incoming) != 2:
        return ()
    a, b = incoming
    return tuple((a, x, b) for x in ordered(set(old) - set(new))
                 if 1 <= x - a <= 2 and 1 <= b - x <= 2 and b - a >= 3)


def rollback(starts, original, proposed, rule="width3"):
    """Revert a complete flagged window, preserving each original quota."""
    old, new = check_file(starts, original, proposed)
    if rule not in ("width3", "both", "near1", "two"):
        raise ValueError(rule)
    flags, result = [], []
    for j, (a, b) in enumerate(zip(old, new)):
        pairs = flanks(a, b)
        added, dropped = set(b) - set(a), set(a) - set(b)
        flag = {
            "width3": any(r - l == 3 for l, _, r in pairs),
            "both": bool(pairs),
            "near1": any(abs(x - y) == 1 for x in dropped for y in added),
            "two": len(added) == 2,
        }[rule]
        if flag:
            flags.append(j)
        result.extend(a if flag else b)
    if not spaced(result):
        return ordered(original), tuple(flags), "seam_fallback"
    check_file(starts, original, result)
    return tuple(result), tuple(flags), "ok"


def separated(start, values):
    """Top two under greedy distance-3 suppression, with no access to O/V/L sites."""
    a = integer(start)
    if len(values) != 61:
        raise ValueError("supply the 61 V scores of this window")
    order = sorted(range(61), key=lambda j: (-integer(values[j]), j))
    x = order[0]
    y = next(i for i in order if abs(i - x) >= 3)
    return a + x, a + y


def decode(start, reverse, finish, text):
    """Strict one-view answer. Only explicit ids in [0,60] are point proposals."""
    def unique(pairs):
        if len(dict(pairs)) != len(pairs):
            raise ValueError("duplicate key")
        return dict(pairs)

    if finish != "stop" or type(text) is not str or type(reverse) is not bool:
        return "technical", ()
    try:
        obj = json.loads(text, object_pairs_hook=unique)
        if type(obj) is not dict or set(obj) != {"kind", "ids"}:
            return "invalid", ()
        kind, ids = obj["kind"], obj["ids"]
        if kind not in ("points", "none", "uncertain") or type(ids) is not list:
            return "invalid", ()
        if any(type(j) is not int or not 0 <= j <= 60 for j in ids):
            return "invalid", ()
        allowed = (1, 2) if kind == "points" else (0,)
        if len(set(ids)) != len(ids) or len(ids) not in allowed:
            return "invalid", ()
        return kind, tuple(integer(start) + (60 - j if reverse else j) for j in ids)
    except (ValueError, RecursionError, TypeError):
        return "invalid", ()


def consensus(start, forward, reverse):
    """Each receipt is (finish, response). Never backfill from the other view."""
    f, a = decode(start, False, *forward)
    r, b = decode(start, True, *reverse)
    common = tuple(x for x in a if x in b)
    return f, r, common


def covered61(x, same_window, p0, length):
    """Every legal length-61 interval containing x retains at least one mark."""
    support = set(same_window) | set(p0)
    return all(any(lo <= p < lo + 61 for p in support)
               for lo in range(max(0, x - 60), min(x, length - 61) + 1))


def shadow(starts, original, ranked, p0, length, ink, far_only=True):
    """One swap per window. Same rule for all proposers, no V-score reranking.

    ranked is a length-five sequence of ordered proposal lists (absolute ids).
    ink is a mapping from all O coordinates to their presealed ink midranks.
    Return the full file, per-window swaps, and any seam fallback status.
    """
    old = partition(starts, original)
    if len(ranked) != 5 or starts[-1] + 61 > length:
        raise ValueError("file extent or proposal count")
    anchors = ordered(original)
    if any(not isfinite(float(ink[p])) for p in anchors):
        raise ValueError("nonfinite ink rank")
    p0 = ordered(p0)
    if any(p < 0 or p >= length for p in p0):
        raise ValueError("P0")
    chosen, swaps = [], []
    for a, marks, proposals in zip(starts, old, ranked):
        ids = tuple(integer(p) for p in proposals)
        if len(set(ids)) != len(ids) or len(ids) > 2 or not all(a <= p < a + 61 for p in ids):
            raise ValueError("proposal budget or coordinates")
        opts = []
        for priority, p in enumerate(ids):
            if p in anchors or (far_only and min(abs(p - t) for t in anchors) <= 2):
                continue
            for d in marks:
                changed = ordered((set(marks) - {d}) | {p})
                if not spaced(ordered((set(anchors) - {d}) | {p})):
                    continue
                if covered61(d, changed, p0, length):
                    opts.append((priority, float(ink[d]), d, p, changed))
        if opts:
            _, _, donor, point, changed = min(opts)
            chosen.extend(changed)
            swaps.append((a, donor, point))
        else:
            chosen.extend(marks)
    if not spaced(chosen):
        return anchors, tuple(swaps), "seam_fallback"
    check_file(starts, original, chosen)
    return tuple(chosen), tuple(swaps), "ok"
