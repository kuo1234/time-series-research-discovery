"""AUDIT-1 d1 synthetic fixtures (no real data). Folds in the d0 fixtures, the independent review's X1-X3 and
vectorised-equivalence checks, and the new placebo / decision-table tests. Run: python test_audit1_core.py"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, torch.nn.functional as F
from audit1_core import *

rng = np.random.default_rng(20261104); res = []
def check(n, ok, d=""): print(("PASS " if ok else "FAIL ") + n, d); res.append(bool(ok))

def up_torch(m, dt=torch.float32):
    return F.interpolate(torch.as_tensor(m, dtype=dt)[None, None], size=(H, W), mode="bilinear").numpy()[0, 0]

def stitch_up(maps, ratio, pct):            # verbatim logic of upstream stitch_anomaly_maps (model_utils L293-340)
    num_maps, Hh, Ww = maps.shape; step = int(Ww / ratio); T = step * (num_maps - 1) + Ww
    wv = np.array([aggregate_anomaly_map(maps[i], pct) for i in range(num_maps)])
    fs = np.zeros(T, dtype=float); cnt = np.zeros(T, dtype=int)
    for i in range(num_maps): fs[i * step:i * step + Ww] += wv[i]; cnt[i * step:i * step + Ww] += 1
    cnt[cnt == 0] = 1; return fs / cnt

def eligible_ref(fgf, x, thr=0.0):          # d0 per-pixel reference definition
    i0, i1, a = src_index(); el = np.zeros(H, bool)
    for y in range(H):
        for (i, wi) in ((i0[y], 1 - a[y]), (i1[y], a[y])):
            for (j, wj) in ((i0[x], 1 - a[x]), (i1[x], a[x])):
                if wi * wj > 0 and fgf[i, j] > thr: el[y] = True
    return el

# T1 explicit bilinear weights == torch (float64), edges included
i0, i1, a = src_index()
def up_explicit(m):
    top = (1 - a)[:, None] * m[i0][:, i0] + a[:, None] * m[i1][:, i0]; bot = (1 - a)[:, None] * m[i0][:, i1] + a[:, None] * m[i1][:, i1]
    return (1 - a)[None, :] * top + a[None, :] * bot
d = max(np.abs(up_explicit(m) - up_torch(m, torch.float64)).max() for m in rng.normal(size=(20, G, G)))
check("T1 explicit bilinear == torch F.interpolate (float64, 20 maps)", d <= 1e-12, f"max|d|={d:.1e}")
check("T1b weights in [0,1], (1-w)+w = 1, indices in [0,14]", bool((a >= 0).all() and (a < 1).all() and i0.min() == 0 and i1.max() == 14))
# T2 X1: eligibility == nonzero support of torch impulse response (float32 + float64)
bad = tot = 0
for dt in (torch.float32, torch.float64):
    for i in range(G):
        for j in range(G):
            m = np.zeros((G, G)); m[i, j] = 1; u = up_torch(m, dt); f = np.zeros((G, G)); f[i, j] = 1
            el = eligible_mask(f); bad += int(not np.array_equal(el, u > 0)); tot += 1
check("T2 eligible_mask == support of torch bilinear impulse (225 patches x 2 dtypes)", bad == 0, f"mismatch {bad}/{tot}")
# T3 vectorised eligibility == d0 per-pixel reference (120 cases)
bad = 0
for t in range(40):
    f = rng.random((G, G)) * (rng.random((G, G)) < rng.choice([0.05, 0.2, 0.6]))
    for thr in (0.0, 1 / 255, 0.1):
        ref = np.stack([eligible_ref(f, x, thr) for x in range(W)], 1); bad += int(not np.array_equal(ref, eligible_mask(f, thr)))
check("T3 vectorised eligibility == per-pixel reference (40 maps x 3 thresholds)", bad == 0, f"mismatch {bad}/120")
# T4 X2: R_fg(all-true) bitwise == upstream aggregate on float32 torch maps
mx = max(np.abs(aggregate_anomaly_map(u, 0.25) - readout_masked(u, np.ones((H, W), bool))[0]).max()
         for u in (up_torch(rng.random((G, G))) for _ in range(10)))
check("T4 R_fg(all-true mask) == upstream aggregate (float32, bitwise)", mx == 0.0, f"max|d|={mx:.1e}")
# T5 X3: stitch_vec(window vectors) bitwise == upstream stitch of maps
maps = np.stack([up_torch(rng.random((G, G))) for _ in range(25)])
dd = np.abs(stitch_vec(np.array([aggregate_anomaly_map(maps[i], 0.25) for i in range(25)])) - stitch_up(maps, 4, 0.25)).max()
check("T5 stitch_vec == upstream stitch_anomaly_maps (n=25, bitwise; length 1680)", dd == 0.0 and len(stitch_vec(np.zeros((25, W)))) == 1680, f"max|d|={dd:.1e}")
# T6 contributor-free check of E<60 and E=0
mm = np.zeros((H, W), bool); mm[100:130] = True; r, _ = readout_masked(maps[0], mm)
check("T6 E=30: R_fg = mean of all 30 eligible rows", np.allclose(r, maps[0][100:130].mean(0), atol=1e-6))
o, fl = readout_masked(maps[0], np.zeros((H, W), bool))
check("T7 E=0: official readout and flag", bool(fl.all() and np.array_equal(o, aggregate_anomaly_map(maps[0], 0.25))))
# synthetic rendered windows for placebo tests
def window(seed):
    g = np.random.default_rng(seed); img = np.ones((3, H, W), np.float32)
    y = np.clip(120 + np.cumsum(g.normal(0, 1.5, W)) + 25 * np.sin(np.arange(W) / g.uniform(8, 30)), 5, 233).astype(int)
    for x in range(W): img[:, y[x]:y[x] + 2, x] = 0.0
    if g.random() < 0.5: img[:, y[60] - 60:y[60], 60] = 0.0                      # a tall spike in some windows
    return img
fgms = [eligible_mask(fg_frac(ink(window(s)))) for s in range(30)]
# T8 FFT overlap == brute-force roll overlap
m0 = fgms[0]; ov = shift_overlaps(m0); bf = np.array([int((m0 & np.roll(m0, s, axis=0)).sum()) for s in range(H)])
check("T8 FFT circular overlap == brute-force roll overlap (all 240 shifts)", bool(np.array_equal(ov, bf)))
# T9 placebo: E preserved, deterministic, minimal overlap, shift != 0
ok = True
for k, m in enumerate(fgms):
    p1, s1, o1 = placebo_shift(m, 3, k); p2, s2, _ = placebo_shift(m, 3, k)
    ok &= np.array_equal(p1.sum(0), m.sum(0)) and np.array_equal(p1, p2) and s1 == s2 and 1 <= s1 <= 239 and o1 == shift_overlaps(m)[1:].min()
check("T9 placebo: E per column preserved, deterministic (SeedSequence), min overlap, s in 1..239 (30 windows)", bool(ok))
ovr = np.array([placebo_shift(m, 0, k)[2] / max(1, m.sum()) for k, m in enumerate(fgms)])
check("T9b placebo overlap rate reported", True, f"median {np.median(ovr):.3f}, share>0.5 {np.mean(ovr > 0.5):.2f}")
# T10 roughness: placebo readout not rougher than 1.5x the fg readout on synthetic windows
rr = []
for k, m in enumerate(fgms):
    u = up_torch(rng.random((G, G))); rf = readout_masked(u, m)[0]; rp = readout_masked(u, placebo_shift(m, 0, k)[0])[0]
    rr.append(roughness(rp) / max(1e-12, roughness(rf)))
check("T10 roughness(R_pl)/roughness(R_fg) <= 1.5 (median over 30 synthetic windows)", float(np.median(rr)) <= 1.5, f"median ratio {np.median(rr):.3f}")
# T11 decision table: each label reachable, exclusive by construction (ordered), exhaustive (returns a label for a grid)
cases = {"C_FG_READOUT_HARM": (-0.02, [-0.03, -0.01], 0, [-1, 1]), "C_NO_MATERIAL_EFFECT": (0.0, [-0.005, 0.005], 0, [-1, 1]),
         "C_FG_READOUT_GAIN_SPECIFIC": (0.03, [0.02, 0.04], 0.02, [0.01, 0.03]),
         "C_FG_READOUT_GAIN_NOT_SPECIFIC": (0.03, [0.02, 0.04], 0.0, [-0.005, 0.005]),
         "C_GAIN_SPECIFICITY_INCONCLUSIVE": (0.03, [0.02, 0.04], 0.005, [-0.02, 0.03]), "C_INCONCLUSIVE": (0.005, [-0.02, 0.03], 0, [-1, 1])}
check("T11 each decision label reachable", all(decide(*v) == k for k, v in cases.items()))
labs = {decide(df, [df - w, df + w], ds, [ds - w2, ds + w2]) for df in np.linspace(-.05, .05, 21) for w in (0.002, 0.008, 0.03)
        for ds in np.linspace(-.05, .05, 11) for w2 in (0.002, 0.03)}
check("T11b exhaustive: a label for every grid point", labs <= set(cases), str(sorted(labs)))
check("T11c gate failure -> TECH_BLOCKED_MECHANISM", decide(0, [-0.001, 0.001], 0, [-0.001, 0.001], gate_ok=False) == "TECH_BLOCKED_MECHANISM")
# T12 bootstrap index deterministic
check("T12 boot_index deterministic (seed 20261104)", bool(np.array_equal(boot_index(100), boot_index(100))))
print("\nRESULT", "ALL_PASS" if all(res) else "FAILED", f"{sum(res)}/{len(res)}")
