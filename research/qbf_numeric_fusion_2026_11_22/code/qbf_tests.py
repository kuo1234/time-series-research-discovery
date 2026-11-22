"""Q-BF unit tests (label-free, synthetic only). Run: python qbf_tests.py  -> prints QBF_TESTS_PASS n"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import qbf_common as qc

n = 0
def ok(c, msg):
    global n
    assert c, msg; n += 1

rng = np.random.default_rng(20261122)
# 1 ties -> average rank
q = qc.Q([3.0, 1.0, 3.0, 2.0]); ok(np.allclose(q, np.array([3.5, 1, 3.5, 2]) / 5), "ties average")
# 2 constant -> all equal mid rank 0.5
ok(np.all(qc.Q(np.full(17, 2.5)) == 0.5), "constant -> 0.5")
# 3 range (0,1) and mean exactly 0.5
v = rng.normal(size=1001); q = qc.Q(v); ok(q.min() > 0 and q.max() < 1 and abs(q.mean() - 0.5) < 1e-12, "range/mean")
# 4 non-finite -> TechStop
for bad in (np.nan, np.inf, -np.inf):
    try:
        qc.Q(np.array([0.0, bad])); ok(False, "nonfinite")
    except qc.TechStop:
        ok(True, "")
# 5 strict increasing transforms -> identical Q (distinct well-separated values)
v = np.sort(rng.choice(np.arange(1, 100000), 500, replace=False)).astype(float) / 1000.0; rng.shuffle(v)
for f in (lambda x: 3 * x + 7, lambda x: x ** 3, np.log, np.exp, np.sqrt):
    ok(np.array_equal(qc.Q(v), qc.Q(f(v))), "monotone invariance")
# 6 MIX invariant to monotone transform of either input
a = rng.permutation(400).astype(float); b = rng.permutation(400).astype(float)
ok(np.array_equal(qc.mix(a, b), qc.mix(np.exp(a / 100), b ** 3)), "mix invariance")
# 7 mix(a, a) == Q(a); symmetry
ok(np.allclose(qc.mix(a, a), qc.Q(a)), "mix(a,a)"); ok(np.array_equal(qc.mix(a, b), qc.mix(b, a)), "symmetry")
# 8 length mismatch -> TechStop
try:
    qc.mix(a, b[:-1]); ok(False, "len")
except qc.TechStop:
    ok(True, "")
# 9 align_once refuses an already-aligned (length T) vector and accepts pre-align length
class EU:
    @staticmethod
    def align_anomaly_vector(v, T, W, S, n):
        out = np.full(T, v[-1]); out[:len(v)] = v[:T]; return out
T = 1000; L = qc.prealign_len(T); ok(L == 240 + (qc.nwin(T) - 1) * 60 and L <= T, "prealign len")
ok(qc.align_once(EU, np.arange(L, dtype=float), T).shape == (T,), "align ok")
try:
    qc.align_once(EU, np.arange(T, dtype=float), T) if T != L else None; ok(False, "double align")
except qc.TechStop:
    ok(True, "")
# 10 a pure rank fusion only keeps within-series order: amplitude scaling of one series leaves MIX unchanged
ok(np.array_equal(qc.mix(a * 1e6, b), qc.mix(a, b)), "amplitude dropped (disclosed limitation)")
print("QBF_TESTS_PASS", n)
