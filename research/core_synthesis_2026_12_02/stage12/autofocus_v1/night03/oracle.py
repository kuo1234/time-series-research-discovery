"""Offline bounds for old-anchor coverage and short-event loss."""

from bisect import bisect_left
from itertools import accumulate


def bounds(n: int, old: list[int], p0: list[int], take: list[int],
           events: list[tuple[int, int]]) -> dict:
    """Return capacity, min_loss and an optimal drop for a feasible fixed take.

    Points are distinct within each list, p0 is a subset of old, and take
    contains at most four new points. Events are disjoint and half-open.
    New points can save short events but cannot replace old coverage anchors.
    """
    x = [-1, *sorted(old), n]
    locked = set(p0)
    m = len(take)
    end = len(x) - 1

    # Index each originally hit short event by its first and last old hit.
    # The second pair omits events already saved by a new point.
    starts, ends = [0] * len(x), [0] * len(x)
    exposed_starts, exposed_ends = [0] * len(x), [0] * len(x)
    for lo, hi in events:
        if hi - lo > 60:
            continue
        a, b = bisect_left(x, lo), bisect_left(x, hi) - 1
        if a > b:
            continue
        starts[a] += 1
        ends[b] += 1
        if not any(lo <= p < hi for p in take):
            exposed_starts[a] += 1
            exposed_ends[b] += 1
    starts, ends, exposed_starts, exposed_ends = (
        list(accumulate(counts))
        for counts in (starts, ends, exposed_starts, exposed_ends)
    )

    # Both DPs traverse the same DAG. An adjacent edge always preserves
    # coverage, even across a pre-existing empty gap wider than 61.
    inf = len(x)
    hops = [inf] * len(x)
    hops[0] = 0
    loss = [[inf] * (m + 1) for _ in x]
    parent = [[None] * (m + 1) for _ in x]
    loss[0][0] = 0
    for j in range(1, end + 1):
        for i in range(j - 1, -1, -1):
            skipped = j - i - 1
            if skipped and x[j] - x[i] > 61:
                break

            # Disjoint events have the same first-hit and last-hit order.
            # An edge loses exactly the events with i < first <= last < j.
            if ends[j - 1] <= starts[i]:
                hops[j] = min(hops[j], hops[i] + 1)

            if skipped <= m:
                cost = max(0, exposed_ends[j - 1] - exposed_starts[i])
                for d in range(skipped, m + 1):
                    candidate = loss[i][d - skipped] + cost
                    if candidate < loss[j][d]:
                        loss[j][d] = candidate
                        parent[j][d] = i

            if x[i] in locked:
                break  # May keep i as an endpoint, never jump over it.

    if loss[end][m] == inf:
        raise ValueError("fixed take has no feasible old-anchor deletion set")
    drop = []
    j, d = end, m
    while j:
        i = parent[j][d]
        drop.extend(x[i + 1:j])
        d -= j - i - 1
        j = i
    return dict(capacity=end - hops[end], min_loss=loss[end][m], drop=sorted(drop))
