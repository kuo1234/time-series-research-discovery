"""Bound alternate filters by enumerating ordered overlaps, without time coordinates."""

from itertools import combinations, product

FILTERS = ["P", "CORE", "HL", "HH", "SHIFT", "RANK"]
SCOPES = ["one", "two60", "long"]


def bits(xs):
    return sum(1 << int(i) for i in xs)


def union(xs):
    v = 0
    for x in xs:
        v |= x
    return v


def capacity(edges, target):
    # First as-yet unused intersecting event, in temporal order.
    used = 0
    for mask in edges:
        free = mask & target & ~used
        used |= free & -free
    return used.bit_count()


def match(alerts, events, ceilings):
    """All matches compatible with these necessary conditions, not inferred raw data."""
    assert [r.event for r in events] == list(range(len(events)))
    assert [r.alert for r in alerts] == list(range(len(alerts)))
    keep = {k: [r.alert for r in alerts if getattr(r, k)] for k in FILTERS}
    hit = {k: bits(r.event for r in events if getattr(r, k + "_hit")) for k in FILTERS}
    peak = {
        k: bits(r.event for r in events if getattr(r, k + "_peak")) for k in FILTERS
    }
    target_h = bits(r.event for r in events if r.H_peak)
    assert hit["P"] == bits(r.event for r in events if r.H_hit)
    scopes = {w: bits(r.event for r in events if r.scope == w) for w in SCOPES}
    scopes["short"] = scopes["one"] | scopes["two60"]
    scopes["lost_short"] = scopes["short"] & bits(
        r.event for r in events if r.L_peak and not r.H_peak
    )
    assert len(ceilings) == 8
    for r in ceilings:
        mask = scopes[r.scope]
        assert (r.events, r.covered, r.exact) == (
            mask.bit_count(),
            (mask & hit[r.arm]).bit_count(),
            (mask & peak[r.arm]).bit_count(),
        )
    true = [r for r in alerts if r.pairs]
    covered = [r.event for r in events if r.H_hit]
    duplicates = sum(r.pairs for r in true) - len(covered)
    assert duplicates >= 0
    solutions = set()
    # The last event touched by one alert is the only possible repetition
    # at the beginning of the next true alert. Each alert's list is contiguous.
    for repeats in combinations(range(1, len(true)), duplicates):
        i = 0
        rel = [0] * len(alerts)
        for j, r in enumerate(true):
            if j in repeats:
                i -= 1
                if i < 0 or i >= len(covered) or events[covered[i]].scope == "one":
                    break
            targets = covered[i : i + r.pairs]
            if len(targets) != r.pairs or targets[-1] - targets[0] + 1 != r.pairs:
                break
            mask = bits(targets)
            if (mask & scopes["short"]).bit_count() != r.short_pairs:
                break
            rel[r.alert] = mask
            i += r.pairs
        else:
            if i != len(covered) or any(
                union(rel[j] for j in keep[k]) != hit[k] for k in FILTERS
            ):
                continue
            if any(
                capacity([rel[j] for j in keep[r.arm]], scopes[r.scope]) != r.upper
                for r in ceilings
            ):
                continue

            def assignments(field, target, rel=rel):
                opts = []
                for j, r in enumerate(alerts):
                    opts.append(
                        [1 << i for i in covered if (rel[j] & target) & (1 << i)]
                        if getattr(r, field)
                        else [0]
                    )
                return (v for v in product(*opts) if union(v) == target)

            if next(assignments("H_exact", target_h), None) is None:
                continue
            for marks in assignments("L_exact", peak["P"]):
                if all(union(marks[j] for j in keep[k]) == peak[k] for k in FILTERS):
                    solutions.add((tuple(rel), marks))
    assert solutions, (alerts[:1], events[:1])
    return sorted(solutions), scopes


def group(frame, order):
    return {
        idx: list(g.itertuples(index=False))
        for idx, g in frame.sort_values(order).groupby(["key", "alpha"])
    }


def reconstruct(t):
    a = group(t["alarms"], "alert")
    e = group(t["events"], "event")
    c = group(t["ceilings"], "scope")
    maps = {}
    for idx, limits in c.items():
        solutions, scopes = match(a.get(idx, []), e.get(idx, []), limits)
        maps[idx] = (solutions, scopes)
    return maps
