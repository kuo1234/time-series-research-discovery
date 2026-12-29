"""Lightweight geometry for a full-length local file. Standard library only.

Inputs are positions already held by the caller. No scores or labels are
required. 'offers' must already satisfy the exterior and five-point rules.
Outputs contain counts only. For witnesses use geometry.Paths on small grids.
"""
from collections import deque


def frontier(n, old, locks, offers, cap=4, length=61, cell=60):
    """Min protected set size by number r of new centers; r keys are attainable at fixed K.

    The leftmost predecessor for x is monotone:
        max(last locked, min(last old, x-length)).
    Three sliding minima per insertion count: previous cells and two states
    within this cell. Dominated predecessors expire no later than their
    dominators. All paths start at -1 and end at n.
    """
    d, p, q = map(set, (old, locks, offers))
    k = len(d)
    if n <= 0 or length <= 0 or cell <= 0 or not p <= d or d & q or any(x < 0 or x >= n for x in d | q):
        raise ValueError("invalid geometry")
    limit = min(k-len(p), k if cap is None else cap, len({x//cell for x in q}))
    if limit < 0:
        raise ValueError("negative exchange cap")
    # Before this cell, within cell with no insertion, within cell with insertion.
    history, empty, busy = [[deque() for _ in range(limit+1)] for _ in range(3)]
    history[0].append((-1, 0))
    start, last_old, last_lock = 0, -1, -1
    sentinel = k+1

    def push(queue, pos, size):
        if size <= k:
            while queue and queue[-1][1] >= size:
                queue.pop()
            queue.append((pos, size))

    def best(queue, low):
        while queue and queue[0][0] < low:
            queue.popleft()
        return queue[0][1] if queue else sentinel

    for x in [*sorted(d | q), n]:
        low = max(last_lock, min(last_old, x-length))
        if x//cell != start:
            for r, queue in enumerate(history):
                # Linear merge, keeping the storage bounded by the unexpired suffix.
                a, b = empty[r], busy[r]
                while a or b:
                    z = a if not b or (a and a[0][0] <= b[0][0]) else b
                    push(queue, *z.popleft())
            start = x//cell
        # Backwards scan avoids reusing a new vertex as its own predecessor.
        result = {}
        for r in range(limit, -1, -1):
            free = min(best(history[r], low), best(empty[r], low))
            used = best(busy[r], low)
            if x == n:
                if min(free, used) <= k:
                    result[r] = min(free, used)
            elif x in q:
                if r < limit:
                    push(busy[r+1], x, free+1)
            else:
                push(empty[r], x, free+1)
                push(busy[r], x, used+1)
        if x in d:
            last_old = x
        if x in p:
            last_lock = x
    return result


def counts(n, old, locks, offers, cap=4):
    """Comparable exact counts when old points are inside alarms and proposals outside."""
    d, p, q = map(set, (old, locks, offers))
    f = frontier(n, d, p, q, cap)
    old_spare = len(d)-f[0]
    return dict(K=len(d), P0=len(p), old_spare=old_spare,
                old_moves=min(old_spare, cap if cap is not None else len(d), len({x//60 for x in q})),
                patched_moves=max(f), spare_after_protection=len(d)-min(f.values()))


if __name__ == "__main__":
    print(counts(240, [15, 45, 98, 130], [15, 130], [72, 191]))
