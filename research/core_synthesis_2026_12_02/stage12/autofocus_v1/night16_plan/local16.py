"""Fixed-budget mark diversification on two frozen window sets. No access to truth."""
import numpy as np
from base16 import old, require
from supply16 import signals


def covered61(points, n):
    """Intervals of feasible starts of 61-sample events touched by at least one mark."""
    require(n >= 61, "short file")
    runs = []
    for p in sorted(points):
        require(0 <= p < n, "point out of range")
        l, r = max(0, p-60), min(p, n-61)+1
        if runs and l <= runs[-1][1]:
            runs[-1][1] = max(r, runs[-1][1])
        else:
            runs.append([l, r])
    return runs


def preserves(before, after, n):
    supplied = covered61(after, n)
    return all(any(a <= l and r <= b for a, b in supplied) for l, r in covered61(before, n))


def cautious(before, proposal, n):
    """Try the complete set first, otherwise safe individual swaps, never truth-based."""
    require(len(before) == len(proposal) and len(set(before)) == len(before)
            and len(set(proposal)) == len(proposal), "duplicate or unequal marks")
    if preserves(before, proposal, n):
        return list(proposal)
    current = set(before)
    for new in proposal:
        if new in current:
            continue
        for old_mark in reversed(before):
            if old_mark not in current or old_mark in proposal:
                continue
            test = (current-{old_mark}) | {new}
            if (all(b-a >= 3 for a, b in zip(sorted(test), sorted(test)[1:]))
                    and preserves(before, test, n)):
                current = test
                break
    require(preserves(before, current, n), "long guard failed")
    return sorted(current)


def diverse(x, starts, token, ink, policy):
    """Soft penalty only if a nearby prior mark and the intervening visual ridge agree."""
    ids = [p for l in starts for p in range(l, l+61)]
    selected = []
    # Candidate and prior mark must lie in the same window for either penalty.
    while len(selected) < 5*len(starts):
        def merit(p):
            penalty = 0.
            for q in selected:
                if abs(p-q) > 12 or not any(l <= min(p, q) and max(p, q) < l+61 for l in starts):
                    continue
                if policy == "distance":
                    penalty = 1.
                elif policy == "ridge":
                    penalty = max(penalty, float(np.min(token[min(p, q):max(p, q)+1])))
            return (.8*ink[p]+.2*token[p]-.15*penalty, -p)
        legal = [p for p in ids if all(abs(p-q) >= 3 for q in selected)]
        require(bool(legal), "mark supply exhausted")
        selected.append(max(legal, key=merit))
    return selected


def extend(x, plan):
    if not plan["output"]:
        return plan
    _, token = signals(x)
    ink = old.mid(x["ink"])
    for ref in ("CTX", "B16"):
        for k in (1, 3, 5):
            original = plan["output"][f"{ref}/{k}"]
            starts, before = original["starts"], original["marks"]
            variants = {name:diverse(x, starts, token, ink, name)
                        for name in ("blend", "distance", "ridge")}
            variants["C16"] = cautious(before, variants["ridge"], len(ink))
            variants["blend_safe"] = cautious(before, variants["blend"], len(ink))
            variants["distance_safe"] = cautious(before, variants["distance"], len(ink))
            for name, v in variants.items():
                require(len(v) == len(before) and len(set(v)) == len(v), "bad quota")
                plan["output"][f"{ref}_{name}/{k}"] = dict(starts=starts, marks=v)
    return plan
