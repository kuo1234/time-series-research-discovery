"""RX_far (RXF) reference sets -- pure Python, no torch. Imported by rxf_score.py and test_rxf_sets.py.
rx_sets  : verbatim copy of MM-D mmd_score.rx_sets (seed 20261101) -- used only for the parity gate vs MM-D scores.
rxf_sets : for query i, O_i = {j != i : |i-j| <= 3} (e_i = |O_i|), F_i = {j : |i-j| > 3}. Drop e_i windows drawn uniformly
           without replacement from F_i ONLY; KEEP every overlapping window. V_i = O_i u (F_i minus drop).
           Hence |V_i^RXF| = n-1-e_i = |V_i^ovl| exactly, and V_i^RXF contains O_i (zero temporal exclusion).
           rng = default_rng([20261102, d, h(series), i]), h = int(first 8 hex of sha256(series name), 16)."""
import hashlib
import numpy as np
SEED_RX, SEED_RXF, OVL = 20261101, 20261102, 3
def _h(f): return int(hashlib.sha256(f.encode()).hexdigest()[:8], 16)
def rx_sets(n, f, d):
    h = _h(f); out = []
    for i in range(n):
        others = [j for j in range(n) if j != i]; e = sum(1 for j in others if abs(i - j) <= OVL)
        g = np.random.default_rng([SEED_RX, d, h, i]); drop = set(g.choice(others, size=e, replace=False).tolist()) if e else set()
        out.append([j for j in others if j not in drop])
    return out
def rxf_sets(n, f, d):
    h = _h(f); out = []
    for i in range(n):
        far = [j for j in range(n) if abs(i - j) > OVL]; e = sum(1 for j in range(n) if j != i and abs(i - j) <= OVL)
        assert len(far) >= e and len(far) >= 3, (n, i)      # need e_i far windows to drop; |V_i| = |far| = |V_ovl| >= 3
        g = np.random.default_rng([SEED_RXF, d, h, i]); drop = set(g.choice(far, size=e, replace=False).tolist()) if e else set()
        out.append([j for j in range(n) if j != i and j not in drop])
    return out
