"""Independent full enumeration on reduced domains; includes adversarial examples."""
from itertools import combinations, product
from geometry import Paths, require, safe, validate, windows


def powers(s):
    for r in range(len(s)+1):
        for t in combinations(sorted(s), r):
            yield set(t)


def exhaustive():
    pairs = tests = dag = ties = 0
    for n in range(1, 9):
        bits = range(1 << n)
        spans = [(b-a, ((1 << (b-a))-1) << a) for a in range(n) for b in range(a+1, n+1)]
        points = [{p for p in range(n) if v >> p & 1} for v in bits]
        for d, x in product(bits, repeat=2):
            largest = max((size for size, m in spans if m & d and not m & x), default=0)
            pairs += 1
            for l in range(1, n+2):
                want = largest < l
                a, b = points[d], points[x]
                require(safe(n, a, b, l) == want, "gap vs interval")
                require((not windows(n, a, l) & ~windows(n, b, l)) == want, "windows vs interval")
                tests += 1

    # 0 absent, 1 removable, 2 locked, 3 legal new. Brute force partial and full allocations.
    for n in range(1, 7):
        for labels in product(range(4), repeat=n):
            d = {i for i, v in enumerate(labels) if v in (1, 2)}
            p = {i for i in d if labels[i] == 2}
            q = {i for i, v in enumerate(labels) if v == 3}
            def score(a, b):
                return (b*7-a*3) % 13 - 6
            for l in (1, 2, 3, n+1):
                cell = 3
                costs, best = {}, {}
                ranges = [set(range(j, j+l)) for j in range(n-l+1) if set(range(j, j+l)) & d]
                for xs in powers((d-p) | q):
                    x = p | xs
                    new = x-d
                    r = len(new)
                    if len(x) > len(d) or len({i//cell for i in new}) < r:
                        continue
                    if not all(x & interval for interval in ranges):
                        continue
                    costs[r] = min(costs.get(r, n+1), len(x))
                    if len(x) == len(d):
                        path = [-1, *sorted(x), n]
                        val = sum(score(a, b) for a, b in zip(path, path[1:]))
                        best[r] = max(best.get(r, -10**6), val)
                paths = Paths(n, d, p, q, l, cell)
                c, o = paths.capacity(), paths.optimize(len(d), score)
                require(costs == {r: val for r, (val, _) in c.items()}, "capacity frontier")
                require(best == {r: val for r, (val, _) in o.items()}, "utility frontier")
                for r, (_, z) in list(c.items()) + list(o.items()):
                    validate(n, d, p, q, z, len(d), length=l, cell=cell)
                    require(len(set(z)-d) == r, "bad move witness")
                    ties += 1
                dag += 1
    return dict(pairs=pairs, interval_tests=tests, dp_tests=dag, checked_paths=ties)


def examples():
    cases = [
        ("left60", 61, [0, 60], [60], True), ("left61", 62, [0, 61], [61], False),
        ("right60", 61, [0, 60], [0], True), ("right61", 62, [0, 61], [0], False),
        ("inner60", 62, [0, 20, 40, 61], [0, 61], True),
        ("inner61", 63, [0, 20, 40, 62], [0, 62], False),
        ("singleA", 63, [0, 20, 40, 62], [0, 20, 62], True),
        ("singleB", 63, [0, 20, 40, 62], [0, 40, 62], True),
        ("edge_empty", 60, [2, 3], [], True), ("edge_fail", 61, [2, 3], [], False),
        ("no_old_in_big_gap", 400, [0, 1, 399], [1, 399], True),
        ("shifted_long", 200, [10, 130], [10, 50], False),
        ("consecutive", 100, [5, 40, 41, 42, 90], [5, 90], False),
    ]
    for name, n, d, x, want in cases:
        require(safe(n, d, x) == want, name)
    # Count equality alone is insufficient: two length-61 events, different IDs.
    d, x = {10, 92}, {92, 175}
    ev = [set(range(61)), set(range(130, 191))]
    require([bool(e & d) for e in ev] == [True, False] and
            [bool(e & x) for e in ev] == [False, True] and not safe(200, d, x), "long swap")
    old, p0, q = {15, 45, 98, 130}, {15, 130}, {72, 191}
    a = Paths(240, old, p0, set()).capacity()
    b = Paths(240, old, p0, q).capacity()
    require(a[0][0] == 4 and b[1][0] == 3 and b[2][1] == (15, 72, 130, 191), "bridge")
    validate(240, old, p0, q, b[2][1])
    # No increase in free slots despite more replacements.
    c = Paths(240, {15, 45, 130}, p0, {72}).capacity()
    require(c[1][0] == c[0][0] == 3, "paid substitution")
    return dict(boundary_cases=len(cases), swapped_long_identity=True,
                bridge_moves=2, bridge_free=1, paid_substitution_free=0)


if __name__ == "__main__":
    print(examples(), exhaustive())
