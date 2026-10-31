"""MM-R deterministic contract tests for mm_common.period_estimate / phase_groups (label-free, no model).
Cases: exact integer periods, the same signals with a perturbed estimate, and genuine fractional periods.
Reports P_hat, rounded P, n_phases(int), and window-0 phase-group size under the float (MM-1/MM-2) and integer contracts."""
import sys, json, numpy as np
sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else '.'); import mm_common as mc
def sig(P, T, seed, noise=0.3):
    g = np.random.default_rng(seed); t = np.arange(T); return np.sin(2*np.pi*t/P) + noise*g.standard_normal(T)
rows = []
for P, T in [(3, 4032), (5, 4032), (6, 4032), (8, 4032), (12, 4032), (24, 1680), (23.5, 1680), (100, 4032), (288, 4032), (287.5, 4032)]:
    n = int((T-240)/60)+1
    for seed in range(3):
        Ph, h = mc.period_estimate(sig(P, T, 1000+seed)); Pi = None if Ph is None else round(Ph)
        gf = mc.phase_groups(n, 60, Ph); gi = mc.phase_groups(n, 60, None if Pi is None else float(Pi)); gt = mc.phase_groups(n, 60, float(P))
        rows.append(dict(P_true=P, seed=seed, windows=n, P_hat=None if Ph is None else round(Ph, 4), P_int=Pi, n_phases_int=mc.n_phases(Ph),
                         g0_float=None if gf is None else len(gf[0]), g0_int=None if gi is None else len(gi[0]), g0_true=len(gt[0])))
drift = []
for d in [0, 0.0005, 0.001, 0.003, 0.01, 0.03]:
    for base in (3.0, 12.0, 24.0):
        drift.append(dict(P_base=base, delta=d, g0_n64=len(mc.phase_groups(64, 60, base+d)[0]), g0_n260=len(mc.phase_groups(260, 60, base+d)[0])))
print(json.dumps({"cases": rows, "drift": drift}, indent=0))
