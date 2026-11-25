"""Issue #91 R6 step 1 — POST-HOC robustness checks (NOT pre-registered; decided after reading
r6_step1_diag.py outputs). They do not change any pre-stated label.

P1 concentration of exceedances across series; P2 left vs right series edge; P3 within-series (per-series
q95) version of the coverage decomposition; P4 per-generator and leave-one-generator-out; P5 PH profile
under the within-series metric per generator.
Reads the same 66 *_normal.npz files only.  Usage: python r6_step1_posthoc.py <round5_dir/> <out_dir/>
"""
from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

D = Path(sys.argv[1] if len(sys.argv) > 1 else "./")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "./out")
B, BOOT_SEED = 2000, 202611250001
SPLITS = ("FIT", "HO_G", "HO_T")
ROLE2SPLIT = {"rank_fit": "FIT", "gate_calibration": "HO_G", "test": "HO_T"}

spec = importlib.util.spec_from_file_location("r5run", D / "round5_scale_view_plugin.py")
R5 = importlib.util.module_from_spec(spec)
sys.modules["r5run"] = R5
spec.loader.exec_module(R5)
T, W, STEP = R5.T, R5.WINDOW, R5.STEP
man = json.load(open(D / "series_manifest.json"))
rows = [r for r in man["rows"] if r["condition"] == "normal" and r["role"] in ROLE2SPLIT]
rows.sort(key=lambda r: (SPLITS.index(ROLE2SPLIT[r["role"]]), int(r["base_seed"])))
X = {s: [] for s in SPLITS}
GEN = {s: [] for s in SPLITS}
SID = {s: [] for s in SPLITS}
for r in rows:
    sp = ROLE2SPLIT[r["role"]]
    X[sp].append(np.load(D / r["score_file"])["point_scores"].astype(np.float64))
    GEN[sp].append(r["generator"])
    SID[sp].append(r["series_id"])
X = {s: np.stack(v) for s, v in X.items()}
N = {s: len(X[s]) for s in SPLITS}
rng = np.random.default_rng(BOOT_SEED)            # identical draws to r6_step1_diag.py
BIDX = {s: rng.integers(0, N[s], size=(B, N[s])) for s in SPLITS}

mult = np.array([len(R5.timestamp_views(t)) for t in range(T)])
INT_T = np.arange(T)[mult == 4]
VI = np.array([R5.timestamp_views(t) for t in INT_T])
CI_ = INT_T[:, None] - STEP * VI
POST = {s: np.stack([R5.stitch_vectors(x) for x in X[s][:, :, :, 3]]) for s in SPLITS}
theta = float(np.quantile(POST["FIT"], 0.99))
theta_P = float(np.quantile(X["FIT"][:, :, :, 0], 0.99))
HO = ("HO_G", "HO_T")


def ci(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return (float(np.quantile(x, .025)), float(np.quantile(x, .975))) if len(x) else (np.nan, np.nan)


def groups(sp):
    a = X[sp][:, :, :, 3]
    L = POST[sp]
    iv = a[:, VI, CI_]
    g = {
        "edge_left (view0 j<60)": a[:, 0, :60],
        "edge_right (view8 j>=180)": a[:, 8, 180:],
        "interior_single j<60": iv[:, CI_ < 60],
        "interior_single j>=180": iv[:, CI_ >= 180],
        "interior_single 60<=j<180": iv[:, (CI_ >= 60) & (CI_ < 180)],
        "interior_single all cols": iv.reshape(len(a), -1),
        "m=4 stitched": L[:, mult == 4],
        "m=1 stitched": L[:, mult == 1],
    }
    g["edge_both"] = np.concatenate([g["edge_left (view0 j<60)"], g["edge_right (view8 j>=180)"]], 1)
    g["interior_single matched (j<60 or j>=180)"] = np.concatenate(
        [g["interior_single j<60"], g["interior_single j>=180"]], 1)
    thr_w = np.quantile(L, 0.95, axis=1)          # per-series q95 of LMP_RAW (all t)
    return g, thr_w


GR = {sp: groups(sp) for sp in HO}
NAMES = list(GR["HO_G"][0].keys())
gens_all = GEN["HO_G"] + GEN["HO_T"]


def stat(name, metric, sel=None, bG=None, bT=None):
    """metric 'e' = exceed FIT q99 pooled; 'w' = mean over series of within-series q95 exceed rate."""
    out_k, out_n, ws, wn = 0.0, 0.0, 0.0, 0
    for sp, b in (("HO_G", bG), ("HO_T", bT)):
        idx = np.arange(N[sp]) if b is None else b
        if sel is not None:
            idx = idx[SELMASK[(sp, sel)][idx]]
        if len(idx) == 0:
            continue
        out_k += PK[sp][name][idx].sum()
        out_n += PN[sp][name][idx].sum()
        ws += PW[sp][name][idx].sum()
        wn += len(idx)
    if metric == "e":
        return out_k / out_n if out_n else np.nan
    return ws / wn if wn else np.nan


# per-series precomputation (exceed counts vs FIT q99, totals, within-series q95 exceed rate)
PK = {sp: {nm: (GR[sp][0][nm] > theta).sum(1).astype(float) for nm in NAMES} for sp in HO}
PN = {sp: {nm: np.full(N[sp], GR[sp][0][nm].shape[1], dtype=float) for nm in NAMES} for sp in HO}
PW = {sp: {nm: (GR[sp][0][nm] > GR[sp][1][:, None]).mean(1) for nm in NAMES} for sp in HO}
SELMASK = {}


rows_out = []
PAIRS = [("edge_both", "interior_single matched (j<60 or j>=180)"),
         ("edge_left (view0 j<60)", "interior_single j<60"),
         ("edge_right (view8 j>=180)", "interior_single j>=180"),
         ("m=1 stitched", "m=4 stitched"),
         ("interior_single all cols", "m=4 stitched")]
SELS = {"ALL": None,
        "only regime_switch_oscillator": lambda g: g == "regime_switch_oscillator",
        "only near_resonant_ar2": lambda g: g == "near_resonant_ar2",
        "only two_frequency_chirp": lambda g: g == "two_frequency_chirp",
        "drop regime_switch_oscillator": lambda g: g != "regime_switch_oscillator"}
for sel in SELS.values():
    if sel is not None:
        for sp in HO:
            SELMASK[(sp, sel)] = np.array([bool(sel(g)) for g in GEN[sp]])
for sname, sel in SELS.items():
    for metric in ("e", "w"):
        for a, b in PAIRS:
            pe_a, pe_b = stat(a, metric, sel), stat(b, metric, sel)
            bs = []
            for i in range(B):
                xa = stat(a, metric, sel, BIDX["HO_G"][i], BIDX["HO_T"][i])
                xb = stat(b, metric, sel, BIDX["HO_G"][i], BIDX["HO_T"][i])
                bs.append(xa / xb if xb and np.isfinite(xb) and xb > 0 else np.nan)
            lo, hi = ci(bs)
            rows_out.append({"subset": sname, "metric": metric, "numerator": a, "denominator": b,
                             "num": pe_a, "den": pe_b, "ratio": pe_a / pe_b if pe_b else np.nan,
                             "ratio_ci_lo": lo, "ratio_ci_hi": hi,
                             "n_series": sum(1 for g in gens_all if sel is None or sel(g))})

# P1 concentration
conc = []
for name in NAMES:
    cnt = np.concatenate([(GR[sp][0][name] > theta).sum(1) for sp in HO])
    tot = cnt.sum()
    order = np.argsort(-cnt)
    sids = SID["HO_G"] + SID["HO_T"]
    conc.append({"group": name, "total_exceed": int(tot), "n_series_with_exceed": int((cnt > 0).sum()),
                 "top1_share": float(cnt[order[0]] / tot) if tot else np.nan,
                 "top3_share": float(cnt[order[:3]].sum() / tot) if tot else np.nan,
                 "top1_series": sids[order[0]], "top1_generator": gens_all[order[0]],
                 "exceed_by_generator": json.dumps({g: int(cnt[[i for i, gg in enumerate(gens_all) if gg == g]].sum())
                                                    for g in sorted(set(gens_all))})})
# P-scale PH concentration and within-series profile per generator
ph = np.arange(W) % 16
phrows = []
for g in ["ALL"] + sorted(set(gens_all)):
    e_lv, w_lv, nser = [], [], []
    for p in range(16):
        k = n = 0
        ws = []
        ns = 0
        for sp in HO:
            for i in range(N[sp]):
                if g != "ALL" and GEN[sp][i] != g:
                    continue
                v = X[sp][i, :, :, 0]
                k += (v[:, ph == p] > theta_P).sum()
                n += v[:, ph == p].size
                ws.append((v[:, ph == p] > np.quantile(v, 0.95)).mean())
                ns += int((v[:, ph == p] > theta_P).any())
        e_lv.append(k / n)
        w_lv.append(float(np.mean(ws)))
        nser.append(ns)
    phrows.append({"generator": g, "e_by_phase_pct": json.dumps([round(100 * x, 3) for x in e_lv]),
                   "w_by_phase_pct": json.dumps([round(100 * x, 2) for x in w_lv]),
                   "w_max_over_min": max(w_lv) / min(w_lv), "w_argmax": int(np.argmax(w_lv)),
                   "w_argmin": int(np.argmin(w_lv)), "n_series_with_exceed_by_phase": json.dumps(nser)})


def wcsv(name, rr):
    keys = list(dict.fromkeys(k for r in rr for k in r))
    with open(OUT / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rr:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})


wcsv("posthoc_edge_ratios.csv", rows_out)
wcsv("posthoc_concentration.csv", conc)
wcsv("posthoc_P_phase_by_generator.csv", phrows)
print("theta_LMP_RAW", theta, "theta_P", theta_P)
