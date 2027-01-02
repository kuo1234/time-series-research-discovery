"""Blind candidate accounting, separate from ranking, alerts, and fixed O."""
import numpy as np

from visual26 import budget, intervals, select, vector


def pool(curves, code="floor"):
    if len(curves) != 4:
        raise ValueError("four frozen score tracks")
    n = len(vector(curves[0]))
    use = np.zeros(n, bool)
    for x in curves:
        use[select(vector(x, n), code)] = True
    return use


def representatives(mask, strength):
    """Return first and separated second peaks per connected region.
    Collapse equal plateaus to the first point. Endpoints are one-sided.
    """
    v = vector(strength)
    mask = np.asarray(mask)
    if mask.shape != v.shape:
        raise ValueError("mask axis")
    first, second = [], []
    for a, b in intervals(mask):
        primary = int(a + np.argmax(v[a:b]))
        first.append(primary)
        if b - a < 4:
            continue
        seg = v[a:b]
        start = np.r_[0, 1 + np.flatnonzero(np.diff(seg))]
        level = seg[start]
        high = (level > np.r_[-np.inf, level[:-1]]) & (level > np.r_[level[1:], -np.inf])
        alternatives = start[high] + a
        alternatives = alternatives[np.abs(alternatives-primary) >= 3]
        if len(alternatives):
            other = int(alternatives[np.argmax(v[alternatives])])
            l, r = sorted((primary, other))
            if np.min(v[l+1:r]) < min(v[primary], v[other]):
                second.append(other)
    return np.asarray(first, dtype=int), np.asarray(second, dtype=int)


def schedule(mask, strength, k, mode="two"):
    """Indices in selection order, plus first/second/fill counts.
    No minimum separation for the ranking-copy list. NOT a legal replacement for O.
    """
    v = vector(strength)
    mask = np.asarray(mask)
    if type(k) is not int or k < 0 or k > len(v):
        raise ValueError("bad quota")
    one, two = representatives(mask, v)
    def sorted_peak(ids):
        return ids[np.lexsort((ids, -v[ids]))]
    all_ids = np.flatnonzero(mask)
    if mode == "one_only":
        out = sorted_peak(one)[:k]
        return out, (len(out), 0, 0)
    if mode not in ("point", "one", "two"):
        raise ValueError("mode")
    first = sorted_peak(one)[:k] if mode != "point" else one[:0]
    second = sorted_peak(two)[:k-len(first)] if mode == "two" else two[:0]
    left = mask.copy()
    left[first] = left[second] = False
    tail = sorted_peak(np.flatnonzero(left))[:k-len(first)-len(second)]
    out = np.r_[first, second, tail]
    if len(out) != min(len(all_ids), k) or len(np.unique(out)) != len(out):
        raise RuntimeError("payment mismatch")
    return out, (len(first), len(second), len(tail))


def candidates(curves, w_rx, code="floor"):
    """AE union is always computed at the requested quota, before grouping."""
    m = pool(curves, code)
    x = vector(w_rx, len(m))
    k = budget(len(x), code)
    for mode in ("point", "one_only", "one", "two"):
        yield mode, schedule(m, x, k, mode)


def exchange(base, strength, locked, offers):
    """Exploratory equal-K index copy. One donor per run, never touches actual alerts/O."""
    v = vector(strength)
    old, fixed = np.asarray(base), np.asarray(locked)
    if any(m.dtype.kind != 'b' or m.shape != v.shape for m in (old, fixed)):
        raise ValueError("base and lock masks must align")
    donor = []
    for a, b in intervals(old):
        p = a + np.argmax(v[a:b])
        candidates = [i for i in range(a, b) if i != p and not fixed[i]]
        if candidates:
            donor.append(min(candidates, key=lambda i: (v[i], -i)))
    donor.sort(key=lambda i: (v[i], -i))
    new, used = old.copy(), []
    for i in offers:
        if not isinstance(i, (int, np.integer)) or not 0 <= i < len(v):
            raise ValueError("offer outside axis")
        if len(used) == len(donor):
            break
        if old[i] or new[i] or fixed[i]:
            continue
        d = donor[len(used)]
        new[d], new[i] = False, True
        used.append((int(d), int(i)))
    if new.sum() != old.sum() or np.any((new != old) & fixed):
        raise RuntimeError("unpaid change")
    return new, used
