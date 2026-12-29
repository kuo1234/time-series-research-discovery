"""CPU tests for zoom.py and zgate.py on small invented arrays."""
import itertools, math
import numpy as np, torch
import vp_common as C, zoom as Z, zgate as G

r = np.random.default_rng(7)
# maxima: plateaus, edges, constants, against a slow definition
for _ in range(3000):
    v = r.integers(0, 4, r.integers(1, 12)).astype(float); got = Z.maxima(v); want = []
    if not (v == v[0]).all():
        for t in range(len(v)):
            u = t
            while u + 1 < len(v) and v[u + 1] == v[t]: u += 1
            if (t == 0 or v[t - 1] != v[t]) and (t == 0 or v[t - 1] < v[t]) and (u + 1 == len(v) or v[u + 1] < v[t]): want.append((t, int(t == 0 or u + 1 == len(v))))
    assert got == want
    p = 100 + int(r.integers(len(v))); c = Z.candidates(v, 100, p)
    assert all(abs(t - p) >= 2 for t in c["top"]) and all(abs(a - b) >= 2 for a, b in itertools.combinations(c["top"], 2)) and len(c["top"]) <= 3
    assert c["top"] == c["spaced"][:3] and set(c["spaced"]) <= set(c["all"]) and [v[t - 100] for t in c["top"]] == sorted((v[t - 100] for t in c["top"]), reverse=True)
# schedule: chosen before looking at maxima, narrow segments out, hash order
A = np.zeros(1000); segs = [(10, 11), (20, 22), (30, 60), (100, 140), (200, 260), (300, 330), (400, 480)]; pk = [10, 20, 40, 120, 230, 310, 440]
for i, p in enumerate(pk): A[p] = [9, 9, 1, 5, 5, 2, 3][i]
pool, ch = Z.schedule("k", A, segs, pk); assert pool == [2, 3, 4, 5, 6] and [i for i, h in ch if h == "top"] == [3, 4]
assert [i for i, h in ch if h == "hash"] == sorted([2, 5, 6], key=lambda i: C.sha_key(f"P2|k|{i}|62202"))[:2]
assert Z.interval(0, 500, 300) == (204, 397) and Z.interval(290, 500, 300) == (290, 397)
# windows: common references, no 240-window intersection, touching allowed, tail included
for T in (240, 479, 480, 700, 3157):
    w = Z.windows(0, min(193, T), min(96, T - 1), T); assert [c for c, _ in w] == sorted({*range(0, min(193, T), 15), min(96, T - 1), min(193, T) - 1})
    for c, ref in w:
        s = Z.start(c, 240, T); full = [x for x in Z.refs_of(T) if abs(Z.start(int(x), 240, T) - s) >= 240]; assert ref == full
        for W in Z.WS:
            q = Z.start(c, W, T); assert 0 <= q <= T - W and s <= q and q + W <= s + 240
            assert all(Z.start(x, W, T) >= q + W or Z.start(x, W, T) + W <= q for x in ref)
assert all(not ref for _, ref in Z.windows(0, 100, 50, 400))
# distances and nearest 30 % against loops
q, R = [torch.nn.functional.normalize(torch.randn(n, 225, 6), dim=-1) for n in (2, 7)]
d = Z.distances(q, R)
for b, i, j in ((0, 0, 0), (1, 224, 6), (0, 100, 3)): assert abs(float(d[b, i, j]) - (1 - max(float(q[b, i] @ R[j, k]) for k in range(225))) / 2) < 1e-5
assert torch.allclose(Z.nearest30(d), d.sort(-1).values[..., :math.ceil(2.1)].mean(-1))
# encode_file with an invented encoder: coverage, deduplication, equal-weight overlap
T = 900; z = r.random(T); rows = [dict(alarm_id=0, I=[400, 470], windows=Z.windows(400, 470, 433, T)), dict(alarm_id=1, I=[0, 40], windows=Z.windows(0, 40, 3, T))]; calls = []
def enc(z, st, W): calls.append(list(st)); return torch.stack([torch.from_numpy(np.random.default_rng(int(s) * 1000 + W).normal(size=(225, 896))).half() for s in st])
def col(g, w): return np.repeat(np.asarray(g, float).mean(1, keepdims=True), w, 1)
for W in Z.WS:
    out, cost = Z.encode_file(z, rows, W, enc, "cpu", col); assert calls[-1] == sorted(set(calls[-1])) and cost["images"] == len(calls[-1])
    assert out[0].shape == (70,) and np.isfinite(out[0]).all() and out[1].shape == (40,)
    f = torch.nn.functional.normalize(enc(z, calls[-1], W).float(), dim=-1); ix = {s: i for i, s in enumerate(calls[-1])}; v = {}
    for c, ref in rows[0]["windows"]:
        s = Z.start(c, W, T); rs = sorted({Z.start(x, W, T) for x in ref}); dd = np.array([[(1 - float((f[ix[s], i] @ f[ix[x]].T).max())) / 2 for x in rs] for i in range(225)])
        v[s, tuple(rs)] = np.sort(dd, 1)[:, :math.ceil(.3 * len(rs))].mean()
        if W == 240: break
    if W != 240:
        for t in (400, 437, 469): assert abs(out[0][t - 400] - np.mean([x for (s, _), x in v.items() if s <= t < s + W])) < 1e-5
none, _ = Z.encode_file(z, [dict(alarm_id=0, I=[0, 5], windows=[(2, [])])], 30, enc, "cpu", col); assert none[0] is None
# matching against brute force
for _ in range(500):
    n, e = int(r.integers(1, 5)), [set(np.flatnonzero(r.random(4) < .4).tolist()) for _ in range(int(r.integers(1, 5)))]
    best = max(len({x for x in p if x is not None}) if len([x for x in p if x is not None]) == len({x for x in p if x is not None}) else 0 for p in itertools.product(*[[None, *s] for s in e]))
    assert G.matching(e, 4) == best
# hand case: two peaks in one segment, anchor on the first
row = lambda top: dict(alarm_id=0, I=[90, 130], anchor=102, k3=1, k4=1, **{s: dict(all=t, spaced=t, top=t) for s, t in top.items()})
R1 = [row(dict(A=[125], Z240=[125], Z60=[125, 108], Z30=[108]))]; f = G.pair_flags((100, 105), (106, 111), [(90, 130)], [102], R1)
assert f["same_segment"] and f["anchor_hit"] and f["interval"] and (f["A_top"], f["Z60_top"], f["Z60_first"], f["Z30_first"]) == (0, 1, 0, 1)
c = G.ceilings([(100, 105), (106, 111), (500, 501)], [(90, 130)], [102], R1); assert c["N0", "hit", "short"] == 1 and c["A", "top", "short"] == 1 and c["Z60", "top", "short"] == 2 and c["Z60", "first", "short"] == 1 and c["", "segment", "short"] == 2 and c["", "events", "one"] == 1
cond, bp, n = G.decide(c, [dict(gap=1, **f)]); assert [x["ok"] for x in cond] == [True] * 4 and bp["A"] == 0 and n == 1
off = G.pair_flags((100, 105), (106, 111), [(90, 130)], [95], [dict(R1[0], anchor=95)]); assert not off["anchor_hit"] and not off["Z60_top"]
print("zoom and gate tests PASS")
