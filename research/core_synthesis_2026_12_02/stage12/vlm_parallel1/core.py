"""Shared rules of plan parallel-20261224.1: schedule, references, decoding, routing, safe box edits. No truth, no files.

A cell is (W, j) = [W*j, W*j+W). Signs: 1 different, -1 confirmed same, 0 scheduled without a usable decision.
"""
import numpy as np
from scipy.signal import fftconvolve

LEVELS, PER_BOX, TOP = (60, 240, 960), 12, 16
CAPS = dict(q1=32, retry=8, center=16, q2=8, locate=8, pair=8)
ORDERS = ("Q12", "Q21", "1Q2", "12Q", "2Q1", "21Q")


# ---------------------------------------------------------------- schedule
def fits(T, W):
    return T >= 3 * W + 2 * max(3 * W, T // 10)


def check_input(z, d, P):
    """Reason to keep the whole file, or None."""
    z, d, P = np.asarray(z), np.asarray(d), np.asarray(P).reshape(-1, 3); T = len(d)
    if len(z) != T or T == 0: return "length"
    if not (np.isfinite(z).all() and np.isfinite(d).all()): return "not_finite"
    if P.dtype.kind not in "iu": return "box_dtype"
    if len(P) and not ((0 <= P[:, 0]).all() and (P[:, 0] < P[:, 1]).all() and (P[:, 1] <= T).all() and (P[1:, 0] >= P[:-1, 1]).all() and (P[:, 0] <= P[:, 2]).all() and (P[:, 2] < P[:, 1]).all()): return "box_order"
    return None


def parent_grid(T, a, b, p):
    """(W, all cell numbers touching [a, b), selected cell numbers) or None when no level fits."""
    ok = [W for W in LEVELS if fits(T, W)]
    if not ok: return None
    span = lambda W: (a // W, (b - 1) // W)
    W = next((W for W in ok if span(W)[1] - span(W)[0] + 1 <= PER_BOX), None)
    if W: lo, hi = span(W); return W, list(range(lo, hi + 1)), list(range(lo, hi + 1))
    W = ok[-1]; lo, hi = span(W); J = np.rint(np.linspace(lo, hi, PER_BOX)).astype(int).tolist(); q = p // W
    if q not in J: i = min(range(1, PER_BOX - 1), key=lambda i: (abs(J[i] - q), J[i])); J[i] = q; J.sort()
    return W, list(range(lo, hi + 1)), J


def schedule(d, P):
    """Cells in asking order and one record per box. Cells without a complete span or context keep a reason and are never sent."""
    T = len(d); cells = {}; boxes = []
    n = T // 60
    if n:
        m = d[:60 * n].reshape(n, 60).max(1)
        for j in sorted(range(n), key=lambda j: (-m[j], j))[:TOP]: cells.setdefault((60, j), set()).add(0)
    for a, b, p in np.asarray(P).tolist():
        g = parent_grid(T, a, b, p)
        if g is None: boxes.append(dict(interval=[a, b], peak=p, level=0, grid=[], cells=[], coverage="none")); continue
        W, G, J = g
        for j in J: cells.setdefault((W, j), set()).add(1 if j in (G[0], G[-1]) else 2)
        boxes.append(dict(interval=[a, b], peak=p, level=W, grid=[G[0], G[-1]], cells=J, coverage="full" if len(J) == len(G) else "partial"))
    out = []
    for (W, j), roles in cells.items():
        whole = W * j + W <= T; why = "tail" if not whole else "edge" if W * j - W < 0 or W * j + 2 * W > T else "level" if not fits(T, W) else ""
        out.append(dict(W=W, j=j, role=min(roles), roles=sorted(roles), top=float(d[W * j:W * j + W].max()), why=why))
    return sorted(out, key=lambda c: (c["role"], -c["top"], c["W"] * c["j"], c["W"])), boxes


# ---------------------------------------------------------------- references
def costs(z, W, a):
    """Integer cost of every 3W window: squared distance to the target on the two outer parts."""
    c = z.mean(); s, q = z - c, z[a:a + 3 * W] - c; w = np.ones(3 * W); w[W:2 * W] = 0; q = q * w
    return np.rint(np.maximum(fftconvolve(s * s, w[::-1], "valid") - 2 * fftconvolve(s, q[::-1], "valid") + (q * q).sum(), 0) * 1e9).astype(np.int64)


def best_pair(cost, ok, a, gap):
    """Legal pair i + gap <= k with the smallest (cost sum, distance sum to the target, i, k)."""
    n = len(cost); big = np.int64(1) << 60; c = np.where(ok, cost, big); left = np.minimum.accumulate(c)
    if n <= gap: return None
    tot = c[gap:] + left[:n - gap]; m = tot.min()
    if m >= big: return None
    ks = np.flatnonzero(tot == m) + gap; best = None; run, at = None, 0
    for k in ks.tolist():                                      # ties only; the left candidate is kept while k grows
        while at <= k - gap:
            if c[at] < big and (run is None or (c[at], abs(at - a), at) < run): run = (int(c[at]), abs(at - a), at)
            at += 1
        t = (abs(run[2] - a) + abs(k - a), run[2], k)
        if best is None or t < best: best = t
    return [best[1], best[2]]


def references(z, W, j, P, policy="outbox", avoid=()):
    """([nearest, other], how). policy: far, outbox (middle outside every box), flank (whole window outside). avoid: windows not to touch."""
    T = len(z); a = W * j - W; gap = max(3 * W, T // 10)
    if a < 0 or a + 3 * W > T: return None, "edge"
    cost = costs(z, W, a); at = np.arange(len(cost)); far = np.abs(at - a) >= gap
    for r in avoid: far &= np.abs(at - r) >= 3 * W
    m = np.zeros(T + 1, int)
    for s, e, _ in np.asarray(P).tolist(): m[s:e] = 1
    k = np.r_[0, np.cumsum(m[:T])]; free = dict(far=far, outbox=far & (k[at + 2 * W] == k[at + W]), flank=far & (k[at + 3 * W] == k[at]))[policy]
    for ok, how in ((free, policy), (far, "fallback")):
        p = best_pair(cost, ok, a, gap)
        if p: return sorted(p, key=lambda s: (cost[s], abs(s - a), s)), how
    return None, "no_reference"


# ---------------------------------------------------------------- decoding and routing
def row_reading(views, answers):
    """Q1, retry, center: two valid views, second order = first rotated by one, both restored to Q/1/2."""
    if len(views) != 2: return "invalid"
    o = [v["order"] for v in views]
    if o[0] not in ORDERS or o[1] != o[0][1:] + o[0][:1] or views[0]["png"] == views[1]["png"]: return "invalid"
    a = [answers.get(v["body"]) for v in views]
    if None in a: return "missing"
    if any(x not in ("A", "B", "C", "SAME", "DIFFERENT", "UNSURE") for x in a): return "invalid"
    m = [k["ABC".index(x)] if x in "ABC" else x for k, x in zip(o, a)]
    if m[0] != m[1]: return "unknown"
    return dict(Q="D", SAME="S", DIFFERENT="mixed", UNSURE="unknown").get(m[0], "ref_odd")


def time_reading(views, answers):
    if len(views) != 2 or views[0]["png"] == views[1]["png"]: return "invalid"
    a = [answers.get(v["body"]) for v in views]
    if None in a: return "missing"
    return a[0] if a[0] == a[1] and a[0] in ("ALIGNED", "SHIFTED", "NO_FEATURE", "UNSURE") else "split"


def final_sign(first, center, time, how, gate=("ALIGNED",)):
    """Section 3 table. first: D/S of the first usable question. A sign never flips; anything missing keeps."""
    if first == "D": return 1 if center == "D" else 0
    if first == "S": return -1 if center == "S" and how != "fallback" and (gate is None or time in gate) else 0
    return 0


# ---------------------------------------------------------------- curve and boxes
def state(T, signs):
    """Per point: 1, -1, 0 scheduled but undecided or in conflict, 9 never scheduled. Finest scheduled cell rules, an opposite coarser sign cancels."""
    s = np.full(T, 9, np.int8)
    for W in LEVELS:
        lay = np.full(T, 9, np.int8)
        for (w, j), v in signs.items():
            if w == W: lay[max(0, W * j):W * j + W] = v
        new = s == 9; clash = ~new & (np.abs(s) == 1) & (lay == -s); s[new] = lay[new]; s[clash] = 0
    return s


def curve(d, signs, up=2., down=.5):
    T = len(d); s = state(T, signs); w = np.zeros(T); mu, sd = d.mean(), d.std()
    for W in LEVELS[::-1]:
        l = np.arange(W); r = np.minimum(1, np.minimum((l + 1) / 8, (W - l) / 8))
        for (w0, j), v in signs.items():
            if w0 == W and W * j + W <= T: w[W * j:W * j + W] = r
    return d + np.where(s == 1, up * sd * w, 0) - np.where(s == -1, down * np.maximum(d - mu, 0), 0)


def edit(d, P, signs, cuts=(), adds=(), drop=True, trim=True, guard=.01, cellcut=False):
    """[(a, b, peak, parent)], log. Only points with a confirmed "same" can leave a box. cuts: [(p, v, q)], adds: [(a, b)] in order."""
    T = len(d); s = state(T, signs); out, log = [], []; top = np.argsort(-d, kind="stable")[:max(1, int(np.ceil(guard * T)))] if guard else np.zeros(0, int); hot = np.zeros(T, bool); hot[top] = True
    for i, (a, b, p) in enumerate(np.asarray(P).tolist()):
        v = s[a:b]; keep = np.ones(b - a, bool); act = []
        if drop and (v == -1).all() and not hot[a:b].any(): log.append((i, "drop")); continue
        if trim and (v == 1).any():
            lo, hi = np.flatnonzero(v != -1)[[0, -1]]; lo, hi = min(lo, max(0, p - 2 - a)), max(hi, min(b - a - 1, p + 2 - a)); keep[:lo] = keep[hi + 1:] = False
            if not keep.all(): act.append("trim")
        if cellcut:                                            # exploration only: a confirmed gap directly between two different cells
            e = np.flatnonzero(np.diff(np.r_[9, v, 9].astype(int))); 
            for x, y in zip(e[:-1], e[1:]):
                if v[x] == -1 and x > 0 and y < b - a and v[x - 1] == 1 and v[y] == 1 and not x <= p - a < y: keep[x:y] = False; act.append("cellcut")
        for l, c, r in list(cuts):
            if a <= l < c < r < b and keep[[l - a, c - a, r - a]].all() and c != p: keep[c - a] = False; act.append("cut")
        e = np.flatnonzero(np.diff(np.r_[0, keep, 0])); out += [(a + int(x), a + int(y), i) for x, y in zip(e[::2], e[1::2])]
        log += [(i, x) for x in act] or [(i, "keep")]
    for a, b in adds:
        hit = [k for k, (x, y, _) in enumerate(out) if x < b and a < y]; by = [k for k, (x, y, _) in enumerate(out) if x == b or y == a]
        if hit or len(by) > 1: log.append((-1, "add_skipped"))
        elif by: x, y, i = out[by[0]]; out[by[0]] = (min(x, a), max(y, b), i); log.append((i, "extend"))
        else: out.append((a, b, -1)); log.append((-1, "add"))
    return [(a, b, a + int(np.argmax(d[a:b])), i) for a, b, i in sorted(out)], log
