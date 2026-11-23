"""E-CAUSE shared definitions (ECAUSE_PROTOCOL.md). Label-free generator, event injection and unit geometry. numpy only.
Series layout (per family x seed): one continuous clean series of REF_LEN + TEST_LEN points; the first REF_LEN points are the
anomaly-free reference bank; the test segment is scored only on its interior [PAD, TEST_LEN - PAD) (1,920 points) where every
arm has full coverage. Values are mapped with the REFERENCE range to [0.2, 0.8] (y-axis fixed at (0, 1) for every image)."""
import numpy as np
REF_LEN, TEST_LEN, PAD = 2880, 2400, 240
INT0, INT1 = PAD, TEST_LEN - PAD
FAMILIES = ("MSEAS", "ARSM", "QPER")
DEV_SEEDS = tuple(range(8101, 8111)); CONFIRM_SEEDS = tuple(range(8201, 8211))
R = 0.6                                              # reference range in image units
CLASSES = ("SPK1_LO", "SPK1_HI", "SPK4_LO", "SPK4_HI", "SPK16_LO", "SPK16_HI", "SPK64_LO", "SPK64_HI",
           "STK4", "STK16", "STK64", "REV4", "REV16", "REV64")
AMP = {"LO": 0.10 * R, "HI": 0.25 * R}
def _rng(family, seed, role): return np.random.default_rng(np.random.SeedSequence([int(seed), FAMILIES.index(family), int(role), 0xECA5]))
def base(family, seed):
    """Clean series in image units (reference range -> [0.2, 0.8]); returns (v_ref [REF_LEN], v_test [TEST_LEN], meta)."""
    g = _rng(family, seed, 0); N = REF_LEN + TEST_LEN; t = np.arange(N, dtype=np.float64)
    if family == "MSEAS":                              # three seasonalities + white noise (Yahoo-A3-like)
        a = g.uniform(0.5, 1.5, 3) * np.array([1.0, 0.6, 1.2]); ph = g.uniform(0, 2 * np.pi, 3); sd = g.uniform(0.10, 0.25)
        x = sum(a[i] * np.sin(2 * np.pi * t / p + ph[i]) for i, p in enumerate((12.0, 24.0, 168.0))) + g.normal(0, sd, N)
        meta = {"amps": a.tolist(), "noise_sd": float(sd)}
    elif family == "ARSM":                             # smooth aperiodic AR(1) noise, 5-point moving average
        phi = g.uniform(0.93, 0.98); e = g.normal(0, 1, N + 200); y = np.zeros(N + 200)
        for i in range(1, N + 200): y[i] = phi * y[i - 1] + e[i]
        x = np.convolve(y, np.ones(5) / 5, mode="same")[200:]; meta = {"phi": float(phi)}
    else:                                              # QPER: quasi-periodic profile with slow amplitude jitter + noise
        P = int(g.integers(48, 97)); h = g.uniform(0.2, 0.6, 2); ph = g.uniform(0, 2 * np.pi, 3); sd = g.uniform(0.03, 0.08)
        cyc = np.sin(2 * np.pi * t / P + ph[0]) + h[0] * np.sin(4 * np.pi * t / P + ph[1]) + h[1] * np.sin(6 * np.pi * t / P + ph[2])
        kn = np.arange(0, N + P, P); jit = 1.0 + 0.1 * np.interp(t, kn, g.normal(0, 1, len(kn)).clip(-2, 2))   # TN-1 Amendment 1: knot count = len(kn) (no-op unless N % P == 0)
        x = cyc * jit + g.normal(0, sd, N); meta = {"period": P, "noise_sd": float(sd)}
    lo, hi = x[:REF_LEN].min(), x[:REF_LEN].max(); v = 0.2 + R * (x - lo) / (hi - lo)
    meta.update(clean_test_clipped=int(((v[REF_LEN:] < 0) | (v[REF_LEN:] > 1)).sum())); v = np.clip(v, 0.0, 1.0)
    return v[:REF_LEN].copy(), v[REF_LEN:].copy(), meta
def event_starts(family, seed):
    """8 fixed event starts (one per 240-point interior block), identical for every class of this base."""
    g = _rng(family, seed, 1); u = g.integers(0, 48, 8); sg = g.permutation(np.r_[np.ones(4), -np.ones(4)])
    return [int(PAD + 240 * j + 72 + u[j]) for j in range(8)], [int(s) for s in sg]
def inject(v_test, cls, starts, signs):
    """Returns (series, labels, n_clipped). Events occupy [s, s+L)."""
    v = v_test.copy(); lab = np.zeros(TEST_LEN, dtype=np.uint8); kind = cls[:3]; L = int(cls[3:].split("_")[0])
    for s, sg in zip(starts, signs):
        if kind == "SPK":
            w = np.ones(1) if L == 1 else np.hanning(L + 2)[1:-1]; v[s:s + L] += sg * AMP[cls.split("_")[1]] * w
        elif kind == "STK": v[s:s + L] = v[s]
        elif kind == "REV": v[s:s + L] = v[s:s + L][::-1].copy()
        lab[s:s + L] = 1
    nclip = int(((v < 0) | (v > 1)).sum()); return np.clip(v, 0.0, 1.0), lab, nclip
# ---- unit geometry: (config, start, k) ; span = the points drawn in the image -------------------------------------------
# A 240 pts @1 px/pt | A2 = A offset by 30 pts | AS = A with four views per point that share ONE sub-patch phase (starts = 240j + {0,48,112,176})
# C 60 pts @1 px/pt at their place in the 240-pt frame | U 60 pts @1 px/pt magnified x4 horizontally (no new pixel information)
# B 60 pts @4 px/pt | D 240 pts @4 px/pt on a 240x960 canvas
CONFIGS = ("A", "A2", "AS", "C", "U", "B", "D")
def span(cfg, start, k): return (start + 60 * k, start + 60 * k + 60) if cfg == "C" else ((start, start + 60) if cfg in ("B", "U") else (start, start + 240))
def query_units(cfg):
    if cfg in ("A", "D"): return [(s, 0) for s in range(0, TEST_LEN - 240 + 1, 60)]
    if cfg == "A2": return [(s, 0) for s in range(30, TEST_LEN - 240 + 1, 60)]
    if cfg == "AS": return [(240 * j + o, 0) for j in range(TEST_LEN // 240) for o in (0, 48, 112, 176) if 240 * j + o + 240 <= TEST_LEN]
    if cfg == "C": return [(s, k) for s in range(0, TEST_LEN - 240 + 1, 60) for k in range(4)]
    return [(s, 0) for s in range(0, TEST_LEN - 60 + 1, 15)]                       # B
def in_v1(cfg, start): return (start % 60 == 0) if cfg in ("B", "U") else ((start - 30) % 240 == 0 if cfg == "A2" else start % 240 == 0)
def bank_units(cfg, dense=False):
    if cfg in ("A", "A2", "AS", "D"): return [(s, 0) for s in range(0, REF_LEN - 240 + 1, 60)]
    if cfg == "C": return [(s, k) for s in range(0, REF_LEN - 240 + 1, 240) for k in range(4)]
    return [(s, 0) for s in range(0, REF_LEN - 60 + 1, 15 if dense else 60)]         # B
def base_ids(seeds): return [(f, int(s)) for f in FAMILIES for s in seeds]
