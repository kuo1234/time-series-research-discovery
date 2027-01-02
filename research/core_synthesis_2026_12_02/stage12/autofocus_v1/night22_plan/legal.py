"""LC1. Local reference implementation. Zero-based coordinates, no labels/files/network."""
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations, product
from math import isfinite
import json


def need(test, why):
    if not test:
        raise ValueError(why)


def digest(data):
    return sha256(json.dumps(data, sort_keys=True, ensure_ascii=True, allow_nan=False,
                             separators=(",", ":")).encode("ascii")).hexdigest()


@dataclass(frozen=True)
class File:
    length: int
    starts: tuple
    original: tuple
    fixed: tuple = ()

    def __post_init__(self):
        need(type(self.length) is int and self.length >= 305, "length")
        for xs in (self.starts, self.original, self.fixed):
            need(type(xs) is tuple and all(type(x) is int and 0 <= x < self.length
                                          for x in xs), "coordinates")
            need(tuple(sorted(set(xs))) == xs, "order/duplicate")
        need(len(self.starts) == 5 and self.starts[-1]+61 <= self.length
             and spaced(self.starts, 61), "five windows")
        need(len(self.original) == 25 and spaced(self.original), "25 marks")
        need(sum(len(self.part(a)) for a in self.starts) == 25, "outside")

    def part(self, a):
        need(type(a) is int and a in self.starts, "unknown window")
        return tuple(i for i in self.original if a <= i < a+61)

    def seal(self, key, input_hash, d0_hash):
        """Private roster join only. Never use the key or digest to rank points."""
        need(isinstance(key, str) and key, "private key")
        for h in (input_hash, d0_hash):
            need(isinstance(h, str) and len(h) == 64 and
                 all(c in "0123456789abcdef" for c in h), "digest")
        return digest(["LC1", key, input_hash, self.length, self.starts, self.original,
                       self.fixed, d0_hash])


def spaced(seq, gap=3):
    s = sorted(seq)
    return all(b-a >= gap for a, b in zip(s, s[1:]))


def supported(f, d, points):
    q = set(points).union(f.fixed, (-1, f.length))
    return d in q or min(x for x in q if x > d) - max(x for x in q if x < d) <= 61


@dataclass(frozen=True, order=True)
class Edit:
    a: int
    p: int
    d: int
    r: int | None = None


def reasons(f, e, far=True):
    """All geometry failures for a single proposed exchange. Score is separate."""
    a, p, d, r = e.a, e.p, e.d, e.r
    old = f.part(a)
    need(type(p) is int and type(d) is int and a <= p < a+61 and d in old, "pair")
    need(r is None or (type(r) is int and r in old and r != d), "r")
    final = (set(old)-{d}) | {p}
    return tuple(k for k, bad in (
        ("old", p in f.original), ("fixed", d in f.fixed),
        ("near", far and abs(p-d) < 3),
        ("gap", any(abs(p-x) < 3 for x in f.original if x != d)),
        ("cover", not supported(f, d, final))) if bad)


def slate(f, edits, *, far=True, limit=1):
    """Return full valid slate or None. Recheck singles, combined support and seams."""
    need(limit in (1, 2), "edit limit")
    edits = tuple(edits)
    if any(reasons(f, e, far) for e in edits):
        return None
    ins, drops = {e.p for e in edits}, {e.d for e in edits}
    if len(ins) != len(edits) or len(drops) != len(edits) or any(e.r in drops for e in edits):
        return None
    new = tuple(sorted((set(f.original)-drops) | ins))
    if len(new) != 25 or not spaced(new):
        return None
    for a in f.starts:
        rows = [e for e in edits if e.a == a]
        pts = [p for p in new if a <= p < a+61]
        if len(rows) > limit or len(pts) != len(f.part(a)):
            return None
        for e in rows:
            if not supported(f, e.d, pts):
                return None
            if any(1 <= e.d-x.p <= 2 for x in rows) and any(1 <= x.p-e.d <= 2 for x in rows):
                return None
    return new


def track(seq):
    v = tuple(seq)
    need(len(v) == 61 and all(type(x) in (int, float) and isfinite(x) for x in v),
         "expected 61 finite native numbers")
    return v


def trace(f, a, score, far=True):
    """Full private ledger including rejected pairs, never export positions."""
    v = track(score)
    for p in range(a, a+61):
        for d in f.part(a):
            other = [x for x in f.part(a) if x != d]
            r = min(other, key=lambda x: (abs(x-p), x), default=None)
            e = Edit(a, p, d, r)
            yield e, reasons(f, e, far), v[p-a] > v[d-a]


def peak95(v, j):
    return (v[j] > sorted(v)[57] and (not j or v[j] > v[j-1])
            and (j == 60 or v[j] >= v[j+1]))


def nominate(f, a, score, *, mode="L2", second=None, require_r=False, slots=2):
    """Blind single-edit candidates. Each list holds all allowed donors for one p."""
    need(mode in ("L1", "L2", "L3") and slots in (2, 4), "arm")
    v = track(score)
    u = track(second) if mode == "L3" else v
    groups = {}
    for e, bad, better in trace(f, a, v):
        if bad or not better or (require_r and e.r is None):
            continue
        if mode == "L1" and not peak95(v, e.p-a):
            continue
        groups.setdefault(e.p, []).append(e)
    chosen = []
    for i in range(slots):
        pool = [p for p in groups if all(abs(p-q) >= 3 for q in chosen)]
        if not pool:
            break
        key = v if i % 2 == 0 else u
        chosen.append(min(pool, key=lambda p: (-key[p-a], p)))
    return [sorted(groups[p], key=lambda e: (v[e.d-a], e.d)) for p in chosen]


def shortlist(f, a, z21, z15, require_r=True):
    """Shared primary. Pick two legal centers, keep all d privately. Send at most one d per p."""
    return nominate(f, a, z21, mode="L3", second=z15, require_r=require_r)


def accept_visual(e, z21, z15):
    """Frozen visual-only veto for the blind control. No edits on ties."""
    a, p, d = e.a, e.p, e.d
    return all(v[p-a] > v[d-a] for v in (track(z21), track(z15)))


def choose(f, approved, *, limit=1, far=True):
    """List approved edits in priority order per window. Always include unchanged."""
    need(set(approved) == set(f.starts), "missing window")
    options = []
    for a in f.starts:
        row = tuple(approved[a])
        need(len(row) <= 2 and all(e.a == a for e in row), "two approved slots")
        opts = [c for n in range(limit+1) for c in combinations(row, n)]
        options.append(opts)
    best = (0, (), f.original)
    for parts in product(*options):
        edits = tuple(e for part in parts for e in part)
        marks = slate(f, edits, limit=limit, far=far)
        if marks is None:
            continue
        key = (-len(edits), tuple((e.a, approved[e.a].index(e), e.p, e.d) for e in edits), marks)
        best = min(best, key)
    return best[-1]
