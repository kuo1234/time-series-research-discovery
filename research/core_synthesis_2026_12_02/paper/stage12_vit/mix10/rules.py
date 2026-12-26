"""Blind visual-map decisions only. No event data or file/scene identity."""
from bisect import bisect_right
from functools import lru_cache
from itertools import combinations
from math import comb
import numpy as np
from geometry import Paths, require, safe, validate, windows


def rank(a):
    _, inv, counts = np.unique(a, return_inverse=True, return_counts=True)
    return ((counts.cumsum()-.5*counts)/len(a))[inv]


def peaks(a):
    if np.ptp(a) == 0:
        return np.array([], dtype=int)
    i = np.r_[0, np.nonzero(np.diff(a))[0]+1]
    v = a[i]
    return i[np.r_[True, v[1:] > v[:-1]] & np.r_[v[:-1] > v[1:], True]]


def flank(v):
    t = np.arange(len(v))
    lo, l = np.maximum(t-30, 0), np.maximum(t-4, 0)
    r, hi = np.minimum(t+5, len(v)), np.minimum(t+31, len(v))
    u = np.r_[0., np.cumsum(v)]
    return (u[l]-u[lo]+u[hi]-u[r]) / (l-lo+hi-r)


class Pool:
    def __init__(self, view, cfg):
        self.cfg = cfg
        self.n = n = view.visual.shape[1]
        self.d, self.p = set(view.old), set(view.locks)
        self.boxes = view.boxes
        require(view.visual.shape == (3, n) and n >= 60 and np.isfinite(view.visual).all(), "maps")
        require(len(self.d) == len(view.old) and self.p <= self.d and
                all(any(a <= x < b for a, b in self.boxes) for x in self.d), "anchors")
        permit = np.ones(n, bool)
        permit[:2] = permit[-2:] = False
        for a, b in self.boxes:
            permit[max(0, a-2):b+2] = False
        self.q = {int(x) for v in view.visual for x in peaks(v) if permit[x] and 2 <= x%60 <= 57}
        self.cells = {}
        for x in sorted(self.q):
            self.cells.setdefault(x//60, []).append(x)
        self.h, f, l = map(rank, view.visual)
        self.a = np.minimum(f, l)
        self.g = np.sqrt(self.h*self.a)
        self.m = np.median(np.array([self.h, f, l]), axis=0)
        self.raw = view.visual[0]
        self.sharp = np.clip(2*(self.m-flank(self.m)), 0, 1)
        self.spire = .45*rank(self.a-flank(self.a))+.35*self.a+.20*self.h
        self.strength = .5*(self.h+self.a)
        self.ridge = {}
        last, run = -1000, 0
        for i in np.flatnonzero(self.m >= cfg["ridge_floor"]):
            if i-last > cfg["connect"]:
                run += 1
            self.ridge[int(i)] = run
            last = i

    def top(self, *scores, cap=4):
        rows = [iter(sorted(self.q, key=lambda t: (-s[t], t))) for s in scores]
        used, ans = set(), []
        for i in range(min(cap, len(self.cells))):
            x = next(t for t in rows[i % len(rows)] if t//60 not in used)
            used.add(x//60)
            ans.append(x)
        return ans

    def diverse(self):
        # Maximize two-view evidence and distance from already represented centers.
        out = []
        while len(out) < min(4, len(self.cells)):
            def value(x):
                novelty = min(1, min(abs(x-y) for y in self.d.union(out))/120)
                return .75*self.m[x]+.25*novelty
            remaining = [x for x in self.q if all(x//60 != y//60 for y in out)]
            out.append(min(remaining, key=lambda x: (-value(x), x)))
        return out

    def order(self, name):
        if name == "FAR":
            return self.diverse()
        if name == "BRAID":
            return self.top(self.raw, self.spire)
        s = {"RAW": self.raw, "TWO": self.m, "TWO_ORDER": self.m, "GAIN": self.g,
             "AGREE": self.a, "COVER_ORDER": self.g+self.cfg["sharp_bonus"]*self.sharp}
        return self.top(s[name])

    def lab(self, name):
        """Implement 9347106c: round 1 RAW/AGREE/BRAID and round 2 GAIN/TWO."""
        alive, chosen = self.d.copy(), set()
        extra = sorted(self.d-self.p)
        floor = np.median(self.g[extra]) if extra else 1.
        for dest in self.order(name):
            donors = [t for t in extra if t in alive and safe(self.n, self.d, alive-{t})]
            if not donors:
                break
            if name in ("GAIN", "TWO"):
                if name == "GAIN":
                    if self.g[dest] <= floor:
                        continue
                    donors = [t for t in donors if self.h[dest] > self.h[t] and self.a[dest] > self.a[t]]
                elif self.m[dest] < .99:
                    continue
                if not donors:
                    continue
                old = min(donors, key=lambda t: (self.g[t], t))
            else:
                def cost(t):
                    dist = min(abs(t-x) for x in (alive-{t}) | {-1, self.n})
                    return self.strength[t]+.10*min(1, dist/30), t
                old = min(donors, key=cost)
            alive.remove(old)
            chosen.add(dest)
        return alive | chosen

    def guarded(self, name):
        """Conservative comparison: two-view peaks, remove only visually redundant donors."""
        alive, chosen = self.d.copy(), set()
        candidates = self.top(self.m, cap=len(self.cells) if name == "RIDGE" else 4)
        for dest in candidates:
            if self.m[dest] < self.cfg["gate"] or len(chosen) == 4:
                break
            if name == "RIDGE" and any(self.ridge.get(x) == self.ridge[dest] for x in alive | chosen):
                continue
            donors = [x for x in alive-self.p if self.m[x] < self.cfg["gate"]
                      and self.sharp[x] < .5 and safe(self.n, self.d, alive-{x})]
            if donors:
                x = min(donors, key=lambda a: (self.g[a]+self.sharp[a], a))
                alive.remove(x)
                chosen.add(dest)
        return alive | chosen

    def path_rule(self, name):
        """Quantized additive utility. NO_PATCH enumerates every safe deletion set."""
        cfg = self.cfg
        limit = 1 if name == "ONE" else 4
        sharp = self.sharp if name != "NO_SHARP" else np.zeros(self.n)
        retain = cfg["old_strength"]*self.g + cfg["old_sharp"]*sharp
        income = self.g + cfg["sharp_bonus"]*sharp - cfg["income_offset"]
        gate = {t for t in self.q if self.m[t] >= cfg["gate"]}
        offers = self.q if name in ("OPEN", "BRIDGE") else gate
        weight = {x: round(10**6 * float(retain[x])) for x in self.d}
        for x in offers:
            value = -cfg["rescue_cost"] if name == "BRIDGE" and x not in gate else income[x]
            weight[x] = round(10**6 * float(value))
        penalty = 0 if name == "NO_RUN" else round(10**6*cfg["repeat_penalty"])

        def reward(a, b):
            same = a in self.ridge and self.ridge[a] == self.ridge.get(b)
            return weight.get(b, 0)-penalty*(same and (a in offers or b in offers))

        if name == "NO_PATCH":
            result = {}
            extra = sorted(self.d-self.p)
            for r in range(min(limit, len(extra))+1):
                for removed in combinations(extra, r):
                    locks = self.d-set(removed)
                    if not safe(self.n, self.d, locks):
                        continue
                    opt = Paths(self.n, self.d, locks, offers).optimize(r, reward)
                    if r in opt and (r not in result or opt[r][0] > result[r][0]):
                        result[r] = opt[r]
        else:
            result = Paths(self.n, self.d, self.p, offers).optimize(limit, reward)
        best = max(result, key=lambda r: (result[r][0], -r))
        return set(result[best][1])

    def predict(self):
        arms = {}
        for name in self.cfg["fixed"]:
            if name == "D":
                x = self.d.copy()
            elif name in ("GAIN", "TWO", "RAW", "BRAID", "AGREE", "FAR"):
                x = self.lab(name)
            elif name in ("TWO_GUARD", "RIDGE"):
                x = self.guarded(name)
            else:
                require(name in {"COVER", "NO_RUN", "NO_SHARP", "NO_PATCH", "OPEN", "ONE", "BRIDGE"}, name)
                x = self.path_rule(name)
            validate(self.n, self.d, self.p, self.q, x)
            arms[name] = sorted(x)
        for name in self.cfg["plus"]:
            x = self.d.union(self.order(name))
            validate(self.n, self.d, self.p, self.q, x, added=True)
            arms["PLUS_"+name] = sorted(x)
        return arms


class Matched:
    """Condition cell-uniform, then peak-uniform sampling on the final safety test.

    Missing window starts are ordered. A selected point must cover the first
    missing start, be too early, or the sorted path is dead. Summing suffix
    mass counts each cell subset once. Also maximize raw utility exactly.
    """
    def __init__(self, pool, final):
        self.keep = pool.d & set(final)
        self.r = len(pool.d-self.keep)
        self.cells = list(pool.cells.values())
        mask = windows(pool.n, pool.d) & ~windows(pool.n, self.keep)
        starts = [i for i in range(pool.n-60) if (mask >> i) & 1]
        size = len(self.cells)
        self.steps = {}

        @lru_cache(None)
        def calc(i, left, j):
            if left == 0:
                return (1., 0., ()) if j == len(starts) else (0., 0., ())
            if size-i < left:
                return 0., 0., ()
            options, mass, best = [], 0., (-float("inf"), ())
            for p in [None, *self.cells[i]]:
                if p is not None and j < len(starts) and p > starts[j]+60:
                    continue
                nxt = (i+1, left-(p is not None), j if p is None else bisect_right(starts, p, lo=j))
                m, s, path = calc(*nxt)
                if m > 0:
                    if p is not None:
                        m /= len(self.cells[i])
                        s += float(pool.raw[p])
                        path = (p,)+path
                    mass += m
                    options.append((mass, p, nxt))
                    if s > best[0]:
                        best = (s, path)
            self.steps[i, left, j] = options
            return mass, *best

        weight, _, path = calc(0, self.r, 0)
        require(weight > 0, "no matching completion")
        self.acceptance = weight/comb(size, self.r)
        self.raw = sorted(self.keep.union(path))
        calc.cache_clear()

    def draw(self, rng):
        state, out = (0, self.r, 0), self.keep.copy()
        while state[1]:
            options = self.steps[state]
            u = rng.random()*options[-1][0]
            _, p, state = next(option for option in options if option[0] > u)
            if p is not None:
                out.add(p)
        return sorted(out)
