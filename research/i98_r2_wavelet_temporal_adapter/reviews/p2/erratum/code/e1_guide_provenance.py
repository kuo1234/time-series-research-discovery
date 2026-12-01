"""Erratum items 1-2 (numerical checks on SYNTHETIC series with the unchanged P1 guides.py; no CLIP, no model).
 g1  affine invariance of series_guide(): G(z) vs G(detrended y) vs G(a*y+b)   (z = scipy detrend then FULL-series min-max = pl.Own)
 g2  effect of the detrend line: G(z) vs G(raw x with trend)
 g3  scale compression by a large event?  G(z_event) vs G(z_clean) at windows far from the event
 g4  window-edge padding: per-window guide vs whole-series guide at the same points, by position inside the window
 n1  parameter count of the NUMONLY vs AD-MOR adapters (analytic, = ledger_training.json)
Writes results/guide_invariance.csv, guide_edge_padding.csv, adapter_params.csv"""
import json
import sys
import numpy as np
import pandas as pd
from scipy.signal import detrend
import common as C

sys.path.insert(0, str(C.P1_CODE))
import guides as G  # noqa: E402

T = 1440
N_SER = 20


def own(x):
    y = detrend(x)
    return (y - y.min()) / (y.max() - y.min()), y


def make(seed, slope_sd):
    r = np.random.default_rng(seed)
    t = np.arange(T)
    x = np.cumsum(r.normal(size=T)) * 0.3 + 2 * np.sin(2 * np.pi * t / r.uniform(20, 80)) + r.normal(size=T) * 0.5
    return x + slope_sd * x.std() * (t / T - 0.5) * 2


def rel(a, b):
    """max abs diff and RMS diff relative to std of the reference guide"""
    d = a.astype(float) - b.astype(float)
    return float(np.abs(d).max()), float(np.sqrt((d ** 2).mean()) / a.astype(float).std())


rows = []
for gname in G.GUIDES:
    acc = {k: [] for k in ("G(z)-G(y)", "G(z)-G(a*y+b)", "G(z)-G(x raw, slope 0.0sd)", "G(z)-G(x raw, slope 1.0sd)", "G(z)-G(x raw, slope 3.0sd)",
                           "G(z_event)-G(z_clean) [windows >=300 pts from event]")}
    for sd in range(N_SER):
        r = np.random.default_rng(1000 + sd)
        x = make(sd, 0.0)
        z, y = own(x)
        gz = G.series_guide(z, gname)
        acc["G(z)-G(y)"].append(rel(gz, G.series_guide(y, gname)))
        a, b = r.uniform(0.01, 100), r.uniform(-50, 50)
        acc["G(z)-G(a*y+b)"].append(rel(gz, G.series_guide(a * y + b, gname)))
        for slope in (0.0, 1.0, 3.0):
            xs = make(sd, slope)
            zs, _ = own(xs)
            gzs = G.series_guide(zs, gname)
            acc[f"G(z)-G(x raw, slope {slope:.1f}sd)"].append(rel(gzs, G.series_guide(xs, gname)))
        ev = int(r.integers(500, 900))
        xe = x.copy()
        xe[ev:ev + 4] += 40 * x.std()                        # an extreme spike: min-max compresses the rest of z by ~40x
        ze, _ = own(xe)
        far = [i for i, s in enumerate(G.STARTS) if s + G.WIN < ev - 300 or s > ev + 300]
        gc, ge = G.series_guide(z, gname)[far], G.series_guide(ze, gname)[far]
        acc["G(z_event)-G(z_clean) [windows >=300 pts from event]"].append(rel(gc, ge) + (float(z.std() / ze.std()),))
    for k, v in acc.items():
        v = np.array(v)
        rows.append(dict(guide=gname, comparison=k, n_series=N_SER, max_abs_diff=float(v[:, 0].max()), mean_rel_rms=float(v[:, 1].mean()),
                         max_rel_rms=float(v[:, 1].max()), mean_std_ratio_clean_over_event=float(v[:, 2].mean()) if v.shape[1] > 2 else np.nan))
I = pd.DataFrame(rows)
I.to_csv(C.OUT / "guide_invariance.csv", index=False)
print(I.round(6).to_string())

# g4: window padding vs whole-series convolution (same reference constants), by position inside the 240-pt window
er = []
for gname in ("STFT", "MORLET", "RAWD"):
    d_pos = np.zeros(G.WIN)
    scale = []
    for sd in range(N_SER):
        z, _ = own(make(sd, 0.0))
        whole = G.guide_only_features(z, gname)                         # [T, C]
        ref = G.series_reference(z, gname)
        for s in G.STARTS:
            w = G.window_features(z[s:s + G.WIN], gname, ref)           # [240, C]
            d_pos += np.abs(w - whole[s:s + G.WIN]).mean(1)
        scale.append(np.abs(whole).mean())
    d_pos /= N_SER * len(G.STARTS)
    sc = float(np.mean(scale))
    for name, sl in (("first/last 16 pts", np.r_[0:16, G.WIN - 16:G.WIN]), ("16-48 from edge", np.r_[16:48, G.WIN - 48:G.WIN - 16]),
                     ("centre 144 pts (48..192)", np.r_[48:G.WIN - 48])):
        er.append(dict(guide=gname, window_zone=name, mean_abs_diff=float(d_pos[sl].mean()), mean_abs_feature=sc, rel=float(d_pos[sl].mean() / sc)))
pd.DataFrame(er).to_csv(C.OUT / "guide_edge_padding.csv", index=False)
print(pd.DataFrame(er).round(5).to_string())

# n1: parameters (analytic; adapter.py layout) and ledger cross-check
def params(din, use_tok):
    a = 896 * 128 if use_tok else 0
    return a + 2 * din + (din * 128 + 128) + (128 * 128 + 128) + (128 * 896 + 896) + 1


led = {r["arm"]: (r["params"], r["flops_per_series_fwd"]) for r in json.loads((C.P1 / "ledger_training.json").read_text())["training"]}
pr = pd.DataFrame([dict(arm="AD-MOR/AD-STFT/AD-NONE", din=64, use_tok=True, zero_init_D=True, params_analytic=params(64, True), ledger_arm="MOR"),
                   dict(arm="AD-RAWD", din=32, use_tok=True, zero_init_D=True, params_analytic=params(32, True), ledger_arm="RAWD"),
                   dict(arm="AD-NUMONLY", din=64, use_tok=False, zero_init_D=False, params_analytic=params(64, False), ledger_arm="NUMONLY")])
pr["ledger_params"] = [led[a][0] for a in pr.ledger_arm]
pr["ledger_flops_per_series_fwd"] = [led[a][1] for a in pr.ledger_arm]
pr.to_csv(C.OUT / "adapter_params.csv", index=False)
print(pr)
