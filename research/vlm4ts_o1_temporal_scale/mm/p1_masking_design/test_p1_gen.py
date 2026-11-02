"""Structural (label-free w.r.t. any real data) tests of p1_gen. Run: python3 test_p1_gen.py"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tempfile, json, numpy as np, p1_gen as G
def q_full(L): return (G.W - L) // G.S if L <= G.W else -1   # full-containment count is q or q+1 (grid alignment)
def run():
    d = tempfile.mkdtemp(); des, man = G.gen(d); ok = 0
    d2 = tempfile.mkdtemp(); _, man2 = G.gen(d2)
    assert [m["sha256"] for m in man] == [m["sha256"] for m in man2]; ok += 1          # deterministic
    assert des["n_series"] == 3 * 5 * (1 + 2 * (len(G.H1_CELLS) + len(G.H2_CELLS)) + 2); ok += 1
    n = (G.T - G.W) // G.S + 1
    for m in man:
        x = np.load(os.path.join(d, m["name"] + ".npy")); assert x.shape == (G.T,) and np.isfinite(x).all(); ok += 1
        ev = m["events"]; assert len(ev) == m["R"]; ok += 1
        for a, b in ev:
            assert a >= G.EDGE and b <= G.T - G.EDGE - 1 and b - a + 1 == m["L"]; ok += 1
            full = [j for j in range(n) if G.S * j <= a and G.S * j + G.W - 1 >= b]
            assert (len(full) in (q_full(m["L"]), q_full(m["L"]) + 1)) if m["L"] <= G.W else len(full) == 0; ok += 1
            pc = [len([j for j in range(n) if G.S * j <= p and G.S * j + G.W - 1 >= p + 15]) for p in range(a, b - 14, 16)] or [0]
            assert all(v in (3, 4) for v in pc) or m["L"] < 16; ok += 1   # every 16-pt sub-patch of an occurrence lies in 3-4 windows, for any L
        for (a1, b1), (a2, b2) in zip(ev, ev[1:]):
            assert a2 - b1 - 1 >= G.GAP; ok += 1
            touch = lambda a, b: {j for j in range(n) if G.S * j <= b and G.S * j + G.W - 1 >= a}
            assert not (touch(a1, b1) & touch(a2, b2)); ok += 1                        # no window holds two occurrences
            assert min(abs(i - j) for i in touch(a1, b1) for j in touch(a2, b2)) > G.OVL; ok += 1  # other occurrences stay eligible under OEWK
        if m["rare"]:
            r0, r1 = m["rare"]; a, b = ev[0]; assert r0 > b + G.GAP or a > r1 + G.GAP; ok += 1
    print("P1_GEN_TESTS_PASS", ok, "series", des["n_series"], "encodes", des["encodes_total"])
run()
