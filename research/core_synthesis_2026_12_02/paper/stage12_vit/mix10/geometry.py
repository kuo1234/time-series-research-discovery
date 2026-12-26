"""Finite point budgets, locked D anchors, at most one NEW point per cell."""
from bisect import bisect_left, bisect_right
from itertools import pairwise


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def safe(n, old, final, length=61):
    """Entire final set. Sentinels are not selected positions."""
    v = [-1, *sorted(final), n]
    for p in set(old) - set(final):
        j = bisect_left(v, p)
        if v[j] - v[j-1] > length:
            return False
    return True


def windows(n, points, length=61):
    """Independent bitset, one bit for every length-L interval start."""
    bits = 0
    for p in points:
        a, b = max(0, p-length+1), min(p, n-length)
        if a <= b:
            bits |= ((1 << (b-a+1))-1) << a
    return bits


class Paths:
    """DAG of certified consecutive centers. A path contains ALL locks.

    The cell flag tracks use by an insertion even if there is an intervening
    old vertex within the same cell. A new point never doubles as an old one.
    """
    def __init__(self, n, old, locks, offers, length=61, cell=60):
        self.n, self.d, self.locks, self.q = n, set(old), set(locks), set(offers)
        self.length, self.cell = length, cell
        require(n > 0 and length > 0 and cell > 0 and not self.q & self.d and
                self.locks <= self.d and all(0 <= x < n for x in self.d | self.q), "bad domain")
        self.vertices = [-1, *sorted(self.d | self.q), n]
        self.edges = [[]]
        old, locked = sorted(self.d), sorted(self.locks)
        for j, b in enumerate(self.vertices[1:], 1):
            h = bisect_left(old, b)
            prev_d = old[h-1] if h else -1
            u = bisect_left(locked, b)
            # Cannot jump over a lock. With a skipped old point, span <= L.
            floor = max(locked[u-1] if u else -1, min(prev_d, b-length))
            low = bisect_left(self.vertices, floor)
            self.edges.append([(i, h-bisect_right(old, a), a//cell == b//cell)
                               for i in range(low, j) for a in [self.vertices[i]]])

    def capacity(self, cap=None):
        """For each number of insertions, min anchors; pad by restoring old.

        Return minimum path size (below K allowed) and a feasible exact-K
        witness for every possible number of moves. No labels, no peak utility.
        """
        k = len(self.d)
        lim = min(k-len(self.locks), k if cap is None else cap)
        tab = [{(0, False): (0, ())}]
        for b, edges in zip(self.vertices[1:], self.edges[1:]):
            new = b in self.q
            states = {}
            for i, _, same in edges:
                for (r, used), (cost, path) in tab[i].items():
                    busy = same and used
                    if new and (busy or r == lim):
                        continue
                    key = r+new, new or busy
                    z = cost + (b != self.n)
                    if z <= k and (key not in states or z < states[key][0]):
                        states[key] = z, path+(b,) if b != self.n else path
            tab.append(states)
        out = {}
        for (r, _), (size, path) in tab[-1].items():
            if r not in out or size < out[r][0]:
                fill = sorted(self.d-set(path))[:k-size]
                out[r] = size, tuple(sorted(path+tuple(fill)))
        require(0 in out, "lost baseline")
        return out

    def optimize(self, cap, utility):
        """Exact additive vertex/edge objective with a separate record for each r.

        utility(a,b) is credited for b, including the edge to the right sentinel.
        Do not prune partial paths by checking safety of D minus deletions.
        """
        tab = [{(0, 0, False): (0, ())}]
        for b, edges in zip(self.vertices[1:], self.edges[1:]):
            new = b in self.q
            states = {}
            for i, skip, same in edges:
                if skip > cap or not tab[i]:
                    continue
                gain = utility(self.vertices[i], b)
                for (drop, add, used), (score, path) in tab[i].items():
                    busy = same and used
                    if drop+skip > cap or (new and (busy or add == cap)):
                        continue
                    key = drop+skip, add+new, new or busy
                    val = score+gain
                    if key not in states or val > states[key][0]:
                        states[key] = val, path+(b,) if b != self.n else path
            tab.append(states)
        out = {}
        for (drop, add, _), entry in tab[-1].items():
            if add == drop and (add not in out or entry[0] > out[add][0]):
                out[add] = entry
        require(0 in out, "lost unchanged path")
        return out


def validate(n, d, p0, q, x, cap=4, added=False, length=61, cell=60):
    """No label use; reject a bad proposal, never repair an unsafe experiment."""
    d, p0, q = set(d), set(p0), set(q)
    require(len(x) == len(set(x)), "duplicate coordinate")
    x = set(x)
    new = x-d
    require(all(0 <= p < n for p in x) and p0 <= x and new <= q, "illegal points")
    require((d <= x if added else len(d) == len(x)) and len(new) <= cap, "budget")
    require(len({p//cell for p in new}) == len(new), "repeat new cell")
    require(safe(n, d, x, length), "unsafe final gap")
    require(not windows(n, d, length) & ~windows(n, x, length), "unsafe window")
