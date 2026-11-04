"""Synthetic-only fixtures for audit1_readout.py (no real data). Run: python test_audit1_readout.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, torch.nn.functional as F
from audit1_readout import *

rng = np.random.default_rng(20261104); fails = []
def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name, detail); (None if ok else fails.append(name))

# 1. explicit bilinear == torch F.interpolate (float64), incl. all edge rows/cols
for t in range(20):
    m = rng.normal(size=(G, G))
    ref = F.interpolate(torch.from_numpy(m)[None, None], size=(H, W), mode="bilinear").numpy()[0, 0]
    d = np.abs(bilinear_upsample(m) - ref).max()
    if t == 0 or d > 1e-12: check(f"bilinear==F.interpolate (trial {t})", d <= 1e-12, f"max|d|={d:.2e}")
r0, r1, a = src_index()
check("edge rows y<=7 use a single patch row (weight on row 0 only)", bool(np.all(r0[:8] == 0) and np.all((a[:8] == 0) | (r1[:8] == 0))))
check("edge rows y>=232 collapse to patch row 14", bool(np.all(r0[232:] == 14) and np.all(r1[232:] == 14)))
check("i0, i1 within [0,14]", bool(r0.min() >= 0 and r1.max() <= 14))
ws = [sum(pixel_patch_weights(y, x).values()) for y in (0, 7, 8, 120, 231, 232, 239) for x in (0, 7, 8, 120, 231, 232, 239)]
check("four-corner weights sum to 1 (corners/edges/interior)", bool(np.allclose(ws, 1.0, atol=1e-15)), f"min={min(ws):.17f} max={max(ws):.17f}")

# 2. contributor reconstruction == upstream aggregate_anomaly_map on the torch-upsampled map
for t in range(5):
    m = rng.random((G, G))
    up = F.interpolate(torch.from_numpy(m)[None, None], size=(H, W), mode="bilinear").numpy()[0, 0]
    agg = aggregate_anomaly_map(up, 0.25)
    rec = np.array([sum(w * m[i, j] for (i, j), w in contributors(m, x)[0].items()) for x in range(W)])
    d = np.abs(rec - agg).max(); check(f"contributor reconstruction == upstream readout (trial {t})", d <= 1e-12, f"max|d|={d:.2e}")

# 3. ties: constant map -> readout constant; attribution deterministic and complete
mc = np.full((G, G), 0.3); acc1, t1 = contributors(mc, 100); acc2, _ = contributors(mc, 100)
check("constant map: deterministic attribution, weights sum to 1, ties = 240", acc1 == acc2 and abs(sum(acc1.values()) - 1) < 1e-12 and t1 == 240)

# 4. foreground-aware readout and placebo on a synthetic rendered window
img = np.ones((3, H, W)); yline = (120 + 30 * np.sin(np.arange(W) / 15)).astype(int)
for x in range(W): img[:, yline[x]:yline[x] + 2, x] = 0.0          # 2-px black line
m = rng.random((G, G)); up = bilinear_upsample(m)
fgm = fg_masks(img); E = fgm.sum(0)
check("every column has eligible rows on a continuous line", bool(E.min() > 0), f"E min/med/max={E.min()}/{int(np.median(E))}/{E.max()}")
rfg, fl = readout_masked(up, fgm); roff = np.array([np.mean(np.sort(up[:, x])[::-1][:K]) for x in range(W)])
check("R_fg with all-rows mask == official readout", bool(np.allclose(readout_masked(up, np.ones_like(fgm))[0], roff, atol=1e-15)))
check("E=0 column falls back to official readout and is flagged", (lambda o, f: bool(f[0] and abs(o[0] - roff[0]) < 1e-15))(*readout_masked(up, np.zeros_like(fgm))))
pm1 = placebo_masks(fgm, np.random.default_rng(7)); pm2 = placebo_masks(fgm, np.random.default_rng(7))
check("placebo: same E per column, reproducible with fixed seed", bool(np.array_equal(pm1.sum(0), E) and np.array_equal(pm1, pm2)))
blank = np.ones((3, H, W)); check("blank image -> no eligible rows (all fall back)", int(fg_masks(blank).sum()) == 0)

# 5. stitch: both readouts go through the same upstream stitching (copied verbatim)
def stitch_anomaly_vectors(vecs, ratio=4):          # == upstream stitch_anomaly_maps after per-window reduction
    n, Wd = vecs.shape; step = int(Wd / ratio); T = step * (n - 1) + Wd; s = np.zeros(T); c = np.zeros(T)
    for i in range(n): s[i * step:i * step + Wd] += vecs[i]; c[i * step:i * step + Wd] += 1
    c[c == 0] = 1; return s / c
check("stitch length for n=25 windows = 1680", len(stitch_anomaly_vectors(np.zeros((25, W)))) == 1680)

print("\nRESULT", "ALL_PASS" if not fails else f"FAILED {fails}")
