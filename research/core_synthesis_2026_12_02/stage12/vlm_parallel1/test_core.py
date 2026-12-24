"""Counterexamples of the 2026-12-24 review plus exhaustive small cases. python test_core.py"""
import itertools
import numpy as np
import core as C


def seg(d, P, s, **k): return [(a, b) for a, b, *_ in C.edit(d, P, s, **k)[0]]


def boxes():
    d = np.zeros(20000); d[[10, 5000, 305]] = 1, 2, 3
    assert seg(d[:1200], [(0, 180, 10)], {(60, 0): 0, (60, 1): -1, (60, 2): 1}) == [(0, 180)]
    s = {(960, 1): -1, (960, 2): -1, (960, 3): -1, (960, 5): 1}; assert seg(d, [(960, 15360, 5000)], s) == [(3840, 15360)]
    assert seg(d[:12005], [(11880, 12005, 11900)], {(60, 198): 1, (60, 199): 0}) == [(11880, 12005)]
    c = {(240, j): -1 for j in (1, 2, 3, 4)}; assert seg(d, [(240, 1200, 305)], c | {(60, 5): 1}, guard=0)[0][1] >= 360
    assert seg(d, [(240, 1200, 305)], c, guard=0) == [] and seg(d, [(240, 1200, 305)], c) == [(240, 1200)]
    assert C.curve(np.arange(1200.), c | {(60, 5): 1})[300:360].tolist() == np.arange(300., 360.).tolist()      # opposite signs cancel
    assert (C.state(1200, c | {(60, 5): 0})[300:360] == 0).all()                                               # undecided finer cell blocks
    n = 0
    for k in range(1, 7):
        for v in itertools.product((1, -1, 0), repeat=k):
            for off, cut in ((0, 0), (17, 23)):
                a, b = 600 + off, 600 + 60 * k - cut
                if b - a < 5: continue
                for p in (a, (a + b) // 2, b - 1):
                    s = {(60, 10 + i): x for i, x in enumerate(v)}; x = np.zeros(1300); x[p] = 1; st = C.state(1300, s)
                    for full in (False, True):
                        g = seg(x, [(a, b, p)], s, guard=0, cellcut=full); kept = np.zeros(1300, bool)
                        for u, w in g: kept[u:w] = True
                        assert (st[a:b][~kept[a:b]] == -1).all() and not kept[:a].any() and not kept[b:].any()
                        assert (g == []) == all(t == -1 for t in v) and (not g or any(u <= p < w for u, w in g)); n += 1
                        if not any(v) or -1 not in v: assert g == [(a, b)]
    for tail in range(1, 60):
        T = 1200 + tail; x = np.zeros(T); x[1150] = 1; s = {(60, 19): 1, (60, 20): 0}; assert seg(x, [(1140, T, 1150)], s) == [(1140, T)]
        c, bx = C.schedule(x, [(1140, T, 1150)]); assert [q["why"] for q in c if q["j"] == 20] == ["tail"]
    x = np.zeros(900); x[[110, 160]] = 1; out, log = C.edit(x, [(100, 200, 110)], {(60, 2): 1}, cuts=[(110, 130, 160)], adds=[(200, 205), (300, 305), (302, 310)])
    assert [q[:3] for q in out] == [(100, 130, 110), (131, 205, 160), (300, 305, 300)] and [l[1] for l in log] == ["cut", "extend", "add", "add_skipped"]
    x = np.random.default_rng(1).normal(size=3000); P = [(100, 400, 100 + int(np.argmax(x[100:400]))), (400, 420, 400 + int(np.argmax(x[400:420])))]
    assert [q[:3] for q in C.edit(x, P, {})[0]] == P and np.array_equal(C.curve(x, {}), x); return n


def refs():
    z = np.r_[np.zeros(180), np.ones(20), np.zeros(180), np.ones(160)]; assert sorted(C.references(z, 60, 1, [], "far")[0]) == [180, 360]
    r = np.random.default_rng(2)
    for t in range(400):
        n, gap = int(r.integers(4, 40)), int(r.integers(1, 9)); c = r.integers(0, 4, n).astype(np.int64); ok = r.random(n) < .7; a = int(r.integers(0, n))
        L = [(c[i] + c[k], abs(i - a) + abs(k - a), i, k) for i in range(n) for k in range(i + gap, n) if ok[i] and ok[k]]
        got = C.best_pair(c, ok, a, gap); want = min(L) if L else None
        assert (got is None) == (want is None) and (want is None or (c[got].sum(), abs(got[0] - a) + abs(got[1] - a)) == want[:2]), (got, want)
    z = np.sin(np.arange(5000) / 30); P = [(1000, 2000, 1500)]
    for pol in ("far", "outbox", "flank"):
        (u, v), how = C.references(z, 60, 5, P, pol); assert how == pol and min(abs(u - 240), abs(v - 240), abs(u - v)) >= 500
        if pol == "outbox": assert all(not (s + 60 < 2000 and 1000 < s + 120) for s in (u, v))
    n, how = C.references(z, 60, 5, P, "outbox", (u, v)); assert all(abs(x - y) >= 180 for x in n for y in (u, v))
    assert C.references(z, 60, 5, [(0, 5000, 0)], "outbox")[1] == "fallback" and C.references(z, 60, 0, P)[1] == "edge"


def decode():
    for o in C.ORDERS:
        v = [dict(order=o, png="a", body="1"), dict(order=o[1:] + o[:1], png="b", body="2")]
        for t in "Q12":
            a = {q["body"]: "ABC"[q["order"].index(t)] for q in v}; assert C.row_reading(v, a) == ("D" if t == "Q" else "ref_odd")
        for x, w in (("SAME", "S"), ("DIFFERENT", "mixed"), ("UNSURE", "unknown")): assert C.row_reading(v, {"1": x, "2": x}) == w
        assert C.row_reading(v, {"1": "SAME"}) == "missing" and C.row_reading(v[:1], {"1": "SAME"}) == "invalid" and C.row_reading([v[0], v[0]], {"1": "SAME"}) == "invalid" and C.row_reading(v, {"1": "A", "2": "Z"}) == "invalid"
        assert C.time_reading(v, {"1": "ALIGNED", "2": "ALIGNED"}) == "ALIGNED" and C.time_reading(v, {"1": "ALIGNED", "2": "NO_FEATURE"}) == "split"
    F = C.final_sign; R = ("D", "S", "unknown", "missing", None)
    for f, c, t, h in itertools.product(R, R, ("ALIGNED", "NO_FEATURE", "SHIFTED", "split", None), ("outbox", "fallback")):
        s = F(f, c, t, h); assert (s == 1) == (f == c == "D") and (s == -1) == (f == c == "S" and t == "ALIGNED" and h == "outbox")


def plan():
    d = np.zeros(20000); d[3] = 1; c, b = C.schedule(d, [(0, 14000, 3)]); assert len(b[0]["cells"]) == 12 and b[0]["coverage"] == "partial" and 0 in b[0]["cells"]
    assert C.schedule(np.zeros(539), [(0, 100, 0)])[1][0]["coverage"] == "none" and C.fits(540, 60) and not C.fits(539, 60)
    d = np.zeros(20000); d[7000] = 1; assert 7000 // 960 in C.schedule(d, [(0, 14000, 7000)])[1][0]["cells"]
    assert C.check_input(np.zeros(5), np.zeros(5), np.zeros((0, 3), int)) is None and C.check_input(np.zeros(5), np.full(5, np.nan), np.zeros((0, 3), int)) and C.check_input(np.zeros(9), np.zeros(9), np.array([[2, 5, 1]]))


if __name__ == "__main__":
    n = boxes(); refs(); decode(); plan(); print("OK", n, "box cases")
