"""Issue #91 R6 step 1: pipeline-context normal-score diagnostic (PROTOCOL.md, seal 5024abe).

Reads ONLY the 66 `*_normal.npz` raw score files of the Round 5 frozen run (roles rank_fit,
gate_calibration, test/normal). No event-bearing score file, label or event interval is read.

Usage: python r6_step1_diag.py <round5_dir/> <out_dir/>
"""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp, spearmanr

D = Path(sys.argv[1] if len(sys.argv) > 1 else "./")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "./out")
OUT.mkdir(parents=True, exist_ok=True)

RUNNER_SHA = "0955f428c96ff4175cfdc5eb9f66a0b41a8352ffac4efa1c41ccb8600a10a7da"
RANKTAB_SHA = "36aa8641ad46946b792cbc8ca0a22667a46a53d0010689b08536293f7811c8d6"
B = 2000
BOOT_SEED = 202611250001
SCALES = ("P", "M", "L", "LMP")
SPLITS = ("FIT", "HO_G", "HO_T")
ROLE2SPLIT = {"rank_fit": "FIT", "gate_calibration": "HO_G", "test": "HO_T"}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ---------------------------------------------------------------- load + guards
assert sha(D / "round5_scale_view_plugin.py") == RUNNER_SHA, "runner sha mismatch"
assert sha(D / "rank_calibration_tables.npz") == RANKTAB_SHA, "rank table sha mismatch"
spec = importlib.util.spec_from_file_location("r5run", D / "round5_scale_view_plugin.py")
R5 = importlib.util.module_from_spec(spec)
sys.modules["r5run"] = R5
spec.loader.exec_module(R5)
T, W, STEP, NV = R5.T, R5.WINDOW, R5.STEP, R5.N_VIEWS

man = json.load(open(D / "series_manifest.json"))
rows = [r for r in man["rows"] if r["condition"] == "normal" and r["role"] in ROLE2SPLIT]
assert all(r["score_file"].endswith("_normal.npz") for r in rows)
rows.sort(key=lambda r: (SPLITS.index(ROLE2SPLIT[r["role"]]), int(r["base_seed"])))

inputs = []
X = {s: [] for s in SPLITS}      # pre-stitch arrays [9,240,4]
GEN = {s: [] for s in SPLITS}
SID = {s: [] for s in SPLITS}
for r in rows:
    p = D / r["score_file"]
    z = np.load(p)
    a = z["point_scores"].astype(np.float64)
    assert a.shape == (NV, W, 4) and np.isfinite(a).all()
    vv, jj = np.meshgrid(np.arange(NV), np.arange(W), indexing="ij")
    assert np.array_equal(z["local_patch_phase"], jj % 16)
    assert np.array_equal(z["view_id"], vv)
    assert np.array_equal(z["absolute_timestamp"], STEP * vv + jj)
    assert np.array_equal(z["phase_slot"], vv % 4)
    sp = ROLE2SPLIT[r["role"]]
    X[sp].append(a)
    GEN[sp].append(r["generator"])
    SID[sp].append(r["series_id"])
    inputs.append({"split": sp, "series_id": r["series_id"], "base_seed": r["base_seed"],
                   "generator": r["generator"], "file": r["score_file"], "sha256": sha(p)})
for s in SPLITS:
    X[s] = np.stack(X[s])
N = {s: len(X[s]) for s in SPLITS}
assert N == {"FIT": 18, "HO_G": 18, "HO_T": 30}, N
with open(OUT / "INPUT_MANIFEST.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(inputs[0].keys()))
    w.writeheader()
    w.writerows(inputs)

# rank tables are exactly the FIT pre-stitch values per (scale, phase)
rt = np.load(D / "rank_calibration_tables.npz")
for si, s in enumerate(SCALES):
    for ph in range(16):
        mine = np.sort(X["FIT"][:, :, :, si][:, :, np.arange(W) % 16 == ph].ravel())
        assert np.array_equal(mine, np.sort(rt[f"{s}_local_patch_phase_{ph}"])), (s, ph)

# ---------------------------------------------------------------- geometry
vv, jj = np.meshgrid(np.arange(NV), np.arange(W), indexing="ij")
CTX_PRE = {
    "PH": jj % 16,
    "PC": jj // 16,
    "WE": np.digitize(np.minimum(jj, W - 1 - jj), [16, 60]),  # 0:[0,16) 1:[16,60) 2:[60,120)
    "VS": vv % 4,
    "AP": (STEP * vv + jj) % 16,                                # control for PH
}
mult = np.array([len(R5.timestamp_views(t)) for t in range(T)])
CTX_POST = {"CV": mult.copy(), "CS": np.where(mult == 4, np.arange(T) % 4, -1)}


def stitch_all(a):  # a: [n,9,240] -> [n,720]
    return np.stack([R5.stitch_vectors(x) for x in a])


POST = {s: {si: stitch_all(X[s][:, :, :, si]) for si in range(4)} for s in SPLITS}

# interior k-subset pseudo-coverage (t in [180,540) has exactly 4 views)
INT_T = np.arange(T)[mult == 4]
assert INT_T[0] == 180 and INT_T[-1] == 539
VIEWS_INT = np.array([R5.timestamp_views(t) for t in INT_T])          # [360,4]
COLS_INT = INT_T[:, None] - STEP * VIEWS_INT                          # [360,4]


def interior_vals(a):  # a: [n,9,240] LMP -> [n,360,4]
    return a[:, VIEWS_INT, COLS_INT]


# ---------------------------------------------------------------- bootstrap indices
rng = np.random.default_rng(BOOT_SEED)
BIDX = {s: rng.integers(0, N[s], size=(B, N[s])) for s in SPLITS}


def ci(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if not len(x):
        return (float("nan"), float("nan"))
    return (float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975)))


# ================================================================ PART A
partA = {"replay_stdout_reference": {
    "P": "0.1987..0.2202 range/IQR=0.63 KS 0.021..0.131",
    "coverage_LMP_RAW_q50_q99_HO_T": {"1": [0.0905, 0.1384], "2": [0.0913, 0.1354],
                                      "3": [0.0933, 0.1274], "4": [0.0902, 0.1238]}}}


def phase_q99_stats(a_scale):
    """a_scale: [n,9,240] -> (q99 per phase[16], pooled IQR, range/IQR, KS incl-self min/max, KS LOO min/max)"""
    ph = jj % 16
    tabs = [a_scale[:, ph == p].ravel() for p in range(16)]
    q99 = np.array([np.quantile(t, 0.99) for t in tabs])
    pooled = np.concatenate(tabs)
    iqr = float(np.subtract(*np.quantile(pooled, [0.75, 0.25])))
    return q99, iqr, float((q99.max() - q99.min()) / iqr), tabs, pooled


A_rows = []
for sp in SPLITS:
    for si, s in enumerate(SCALES):
        q99, iqr, rr, tabs, pooled = phase_q99_stats(X[sp][:, :, :, si])
        ks_self = [ks_2samp(t, pooled).statistic for t in tabs]
        ks_loo = [ks_2samp(tabs[p], np.concatenate([tabs[q] for q in range(16) if q != p])).statistic
                  for p in range(16)]
        boot = []
        for b in range(B):
            a = X[sp][BIDX[sp][b], :, :, si]
            boot.append(phase_q99_stats(a)[2])
        lo, hi = ci(boot)
        A_rows.append({"split": sp, "scale": s, "n_series": N[sp], "n_per_phase": len(tabs[0]),
                       "q99_min": q99.min(), "q99_max": q99.max(), "argmin_phase": int(q99.argmin()),
                       "argmax_phase": int(q99.argmax()), "pooled_IQR": iqr,
                       "range_over_IQR": rr, "range_over_IQR_ci_lo": lo, "range_over_IQR_ci_hi": hi,
                       "KS_incl_self_min": min(ks_self), "KS_incl_self_max": max(ks_self),
                       "KS_leave_one_phase_out_min": min(ks_loo), "KS_leave_one_phase_out_max": max(ks_loo)})

# coverage q99 per split with CI (LMP_RAW)
C_rows = []
for sp in SPLITS:
    L = POST[sp][3]
    for m in (1, 2, 3, 4):
        vals = L[:, mult == m]
        q50, q99 = np.quantile(vals, 0.5), np.quantile(vals, 0.99)
        bq = [np.quantile(vals[BIDX[sp][b]], 0.99) for b in range(B)]
        C_rows.append({"split": sp, "m": m, "n_series": N[sp], "n_timestamps_per_series": int((mult == m).sum()),
                       "q50": q50, "q99": q99, "q99_ci_lo": ci(bq)[0], "q99_ci_hi": ci(bq)[1]})
    # difference q99(m=1) - q99(m=4)
    d = [np.quantile(L[BIDX[sp][b]][:, mult == 1], 0.99) - np.quantile(L[BIDX[sp][b]][:, mult == 4], 0.99)
         for b in range(B)]
    C_rows.append({"split": sp, "m": "1_minus_4", "n_series": N[sp], "n_timestamps_per_series": "",
                   "q50": "", "q99": np.quantile(L[:, mult == 1], 0.99) - np.quantile(L[:, mult == 4], 0.99),
                   "q99_ci_lo": ci(d)[0], "q99_ci_hi": ci(d)[1]})

partA["phase_q99_by_split"] = A_rows
partA["coverage_q99_by_split"] = C_rows

# ================================================================ PART B
HO = ("HO_G", "HO_T")
theta_pre = {si: float(np.quantile(X["FIT"][:, :, :, si], 0.99)) for si in range(4)}
theta_post = {si: float(np.quantile(POST["FIT"][si], 0.99)) for si in range(4)}


def counts(vals, labels, levels, thr):
    """vals [n, ...], labels same trailing shape -> exceed counts k[n,L], totals n[n,L]"""
    k = np.zeros((vals.shape[0], len(levels)))
    n = np.zeros((vals.shape[0], len(levels)))
    ex = vals > thr
    for li, lv in enumerate(levels):
        msk = labels == lv
        k[:, li] = ex[:, msk].sum(axis=1)
        n[:, li] = msk.sum()
    return k, n


def within_counts(vals, labels, levels, q=0.95):
    thr = np.quantile(vals.reshape(vals.shape[0], -1), q, axis=1)
    ex = vals > thr.reshape((-1,) + (1,) * (vals.ndim - 1))
    w = np.zeros((vals.shape[0], len(levels)))
    for li, lv in enumerate(levels):
        w[:, li] = ex[:, labels == lv].mean(axis=1)
    return w


def het(e):
    e = np.asarray(e, dtype=float)
    return float(e.std() / e.mean()) if e.mean() > 0 else float("nan")


def maxmin(e):
    e = np.asarray(e, dtype=float)
    return float(e.max() / e.min()) if e.min() > 0 else float("inf")


strat_rows, het_rows = [], []
profiles = {}


def run_family(level_name, fam, scale_label, getvals, labels, levels, thr, gen_split=True):
    """getvals(split)->[n,...]. Returns stats; writes rows."""
    K, Nn, Wn = {}, {}, {}
    for sp in HO:
        v = getvals(sp)
        K[sp], Nn[sp] = counts(v, labels, levels, thr)
        Wn[sp] = within_counts(v, labels, levels)
    # point estimates
    e_split = {sp: K[sp].sum(0) / Nn[sp].sum(0) for sp in HO}
    e_ho = (K["HO_G"].sum(0) + K["HO_T"].sum(0)) / (Nn["HO_G"].sum(0) + Nn["HO_T"].sum(0))
    w_ho = np.concatenate([Wn["HO_G"], Wn["HO_T"]]).mean(0)
    # bootstrap (stratified by split)
    eb, hb, wb = [], [], []
    for b in range(B):
        kk = K["HO_G"][BIDX["HO_G"][b]].sum(0) + K["HO_T"][BIDX["HO_T"][b]].sum(0)
        nn = Nn["HO_G"][BIDX["HO_G"][b]].sum(0) + Nn["HO_T"][BIDX["HO_T"][b]].sum(0)
        e = kk / nn
        eb.append(e)
        hb.append(het(e))
        wb.append(np.concatenate([Wn["HO_G"][BIDX["HO_G"][b]], Wn["HO_T"][BIDX["HO_T"][b]]]).mean(0))
    eb, wb = np.array(eb), np.array(wb)
    for li, lv in enumerate(levels):
        strat_rows.append({"family": fam, "scale": scale_label, "level": lv, "split": "HO",
                           "n_obs_per_series_HO_G": int(Nn["HO_G"][0, li]),
                           "e_exceed_FITq99": e_ho[li], "e_ci_lo": ci(eb[:, li])[0], "e_ci_hi": ci(eb[:, li])[1],
                           "e_HO_G": e_split["HO_G"][li], "e_HO_T": e_split["HO_T"][li],
                           "w_within_q95": w_ho[li], "w_ci_lo": ci(wb[:, li])[0], "w_ci_hi": ci(wb[:, li])[1]})
    rho = spearmanr(e_split["HO_G"], e_split["HO_T"]).correlation if len(levels) > 2 else float("nan")
    rec = {"family": fam, "scale": scale_label, "n_levels": len(levels), "threshold": thr,
           "het_cv": het(e_ho), "het_ci_lo": ci(hb)[0], "het_ci_hi": ci(hb)[1],
           "max_over_min": maxmin(e_ho), "argmax_level": levels[int(np.argmax(e_ho))],
           "argmin_level": levels[int(np.argmin(e_ho))],
           "het_HO_G": het(e_split["HO_G"]), "het_HO_T": het(e_split["HO_T"]),
           "spearman_profile_HO_G_vs_HO_T": rho, "e_overall_HO": float(e_ho.mean())}
    het_rows.append(rec)
    profiles[(fam, scale_label)] = {"levels": list(map(int, levels)), "e": e_ho.tolist(),
                                    "lo": [ci(eb[:, i])[0] for i in range(len(levels))],
                                    "hi": [ci(eb[:, i])[1] for i in range(len(levels))],
                                    "w": w_ho.tolist()}
    # generator diagnostic (not a deployable feature)
    if gen_split:
        for g in sorted(set(GEN["HO_G"])):
            kk = sum(K[sp][[i for i, gg in enumerate(GEN[sp]) if gg == g]].sum(0) for sp in HO)
            nn = sum(Nn[sp][[i for i, gg in enumerate(GEN[sp]) if gg == g]].sum(0) for sp in HO)
            e = kk / nn
            het_rows.append({"family": fam + "|gen=" + g, "scale": scale_label, "n_levels": len(levels),
                             "threshold": thr, "het_cv": het(e), "het_ci_lo": "", "het_ci_hi": "",
                             "max_over_min": maxmin(e), "argmax_level": levels[int(np.argmax(e))],
                             "argmin_level": levels[int(np.argmin(e))], "het_HO_G": "", "het_HO_T": "",
                             "spearman_profile_HO_G_vs_HO_T": "", "e_overall_HO": float(e.mean())})
    return rec, hb


labels_out = {}
het_boot = {}
for si, s in enumerate(SCALES):
    for fam in ("PH", "AP", "PC", "WE", "VS"):
        levels = sorted(np.unique(CTX_PRE[fam]).tolist())
        rec, hb = run_family(fam, fam, s, lambda sp, si=si: X[sp][:, :, :, si], CTX_PRE[fam], levels,
                             theta_pre[si])
        het_boot[(fam, s)] = (rec, hb)
    ph, ap = het_boot[("PH", s)][0], het_boot[("AP", s)][0]
    c1 = ph["het_ci_lo"] > ap["het_cv"]
    c2 = ph["spearman_profile_HO_G_vs_HO_T"] >= 0.5
    c3 = ph["max_over_min"] >= 1.5
    labels_out[f"PH_{s}"] = {"label": "PH_PIPELINE_TAIL_SHIFT" if (c1 and c2 and c3) else "PH_NOT_DISTINGUISHABLE",
                             "cond1_het_ci_lo_gt_AP_het": [ph["het_ci_lo"], ap["het_cv"], bool(c1)],
                             "cond2_spearman_ge_0.5": [ph["spearman_profile_HO_G_vs_HO_T"], bool(c2)],
                             "cond3_maxmin_ge_1.5": [ph["max_over_min"], bool(c3)]}

# post-stitch families (LMP_RAW primary, P/M/L stitched supplementary)
for si, s in enumerate(SCALES):
    for fam in ("CV", "CS"):
        levels = sorted([x for x in np.unique(CTX_POST[fam]).tolist() if x >= 0])
        run_family(fam, fam + "_post", s + "_RAW", lambda sp, si=si: POST[sp][si], CTX_POST[fam], levels,
                   theta_post[si])

# ---------------------------------------------------------------- coverage decomposition (LMP)
dec_rows = []
thr = theta_post[3]


def group_counts(sp):
    """per series exceed counts & totals for each decomposition group"""
    a = X[sp][:, :, :, 3]
    L = POST[sp][3]
    iv = interior_vals(a)                     # [n,360,4]
    out = {}
    for m in (1, 2, 3, 4):
        v = L[:, mult == m]
        out[f"m={m} (stitched)"] = ((v > thr).sum(1), np.full(len(v), v.shape[1]), v)
    for k in (1, 2, 3, 4):
        vals = np.concatenate([iv[:, :, list(c)].mean(2) for c in itertools.combinations(range(4), k)], axis=1)
        out[f"interior k={k} subset mean"] = ((vals > thr).sum(1), np.full(len(vals), vals.shape[1]), vals)
    edgecol = (COLS_INT < 60) | (COLS_INT >= 180)                      # [360,4]
    v_match = iv[:, edgecol]
    v_center = iv[:, ~edgecol]
    out["interior k=1, window-edge cols j<60 or j>=180"] = ((v_match > thr).sum(1), np.full(len(a), v_match.shape[1]), v_match)
    out["interior k=1, window-center cols 60<=j<180"] = ((v_center > thr).sum(1), np.full(len(a), v_center.shape[1]), v_center)
    v_edge = np.concatenate([a[:, 0, :60], a[:, 8, 180:]], axis=1)   # == LMP_RAW at m=1
    out["series edge m=1 (single view, j<60 or j>=180)"] = ((v_edge > thr).sum(1), np.full(len(a), v_edge.shape[1]), v_edge)
    assert np.allclose(v_edge, L[:, mult == 1])
    return out


G = {sp: group_counts(sp) for sp in HO}
names = list(G["HO_G"].keys())


def e_of(name, bG=None, bT=None):
    kG, nG, _ = G["HO_G"][name]
    kT, nT, _ = G["HO_T"][name]
    if bG is not None:
        kG, nG, kT, nT = kG[bG], nG[bG], kT[bT], nT[bT]
    return (kG.sum() + kT.sum()) / (nG.sum() + nT.sum())


E_boot = {nm: np.array([e_of(nm, BIDX["HO_G"][b], BIDX["HO_T"][b]) for b in range(B)]) for nm in names}
for nm in names:
    allv = np.concatenate([G["HO_G"][nm][2].ravel(), G["HO_T"][nm][2].ravel()])
    dec_rows.append({"group": nm, "e_exceed_FITq99": e_of(nm), "e_ci_lo": ci(E_boot[nm])[0],
                     "e_ci_hi": ci(E_boot[nm])[1], "q99_HO_pooled": float(np.quantile(allv, 0.99)),
                     "q50_HO_pooled": float(np.quantile(allv, 0.5)), "n_values_HO": int(allv.size)})


def ratio(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        pe = e_of(a) / e_of(b)
        bb = E_boot[a] / E_boot[b]
    return pe, ci(bb)


r_m = ratio("m=1 (stitched)", "m=4 (stitched)")
r_k = ratio("interior k=1 subset mean", "interior k=4 subset mean")
r_c = ratio("series edge m=1 (single view, j<60 or j>=180)", "interior k=1, window-edge cols j<60 or j>=180")
r_b = ratio("interior k=1, window-edge cols j<60 or j>=180", "interior k=1, window-center cols 60<=j<180")
r_ek = ratio("m=1 (stitched)", "interior k=1 subset mean")
ratios = {"e(m=1)/e(m=4)": r_m, "e(k=1)/e(k=4) interior": r_k,
          "(c) series-edge / interior matched window-edge cols": r_c,
          "(b) interior window-edge cols / window-center cols": r_b,
          "e(m=1) / e(interior k=1 all cols)": r_ek}
for k_, (pe, (lo, hi)) in ratios.items():
    dec_rows.append({"group": "RATIO " + k_, "e_exceed_FITq99": pe, "e_ci_lo": lo, "e_ci_hi": hi,
                     "q99_HO_pooled": "", "q50_HO_pooled": "", "n_values_HO": ""})
overlap = not (r_m[1][1] < r_k[1][0] or r_k[1][1] < r_m[1][0])
c_incl1 = r_c[1][0] <= 1.0 <= r_c[1][1]
if overlap and c_incl1:
    cv_label = "CV_AVERAGING_EXPLAINED"
elif not c_incl1:
    cv_label = "CV_EDGE_BEYOND_AVERAGING"
else:
    cv_label = "CV_UNRESOLVED"
labels_out["CV_LMP_RAW"] = {"label": cv_label, "ratio_m1_m4": r_m, "ratio_k1_k4": r_k, "ci_overlap": overlap,
                            "ratio_c_series_edge": r_c, "c_ci_includes_1": c_incl1}
signal = any(v["label"] in ("PH_PIPELINE_TAIL_SHIFT", "CV_EDGE_BEYOND_AVERAGING") for v in labels_out.values())
labels_out["R6_STEP1"] = "R6_STEP1_SIGNAL_PRESENT" if signal else "R6_STEP1_SIGNAL_WEAK"

# ---------------------------------------------------------------- collinearity


def nmi(a, b):
    a, b = np.asarray(a).ravel(), np.asarray(b).ravel()
    ua, ia = np.unique(a, return_inverse=True)
    ub, ib = np.unique(b, return_inverse=True)
    J = np.zeros((len(ua), len(ub)))
    np.add.at(J, (ia, ib), 1)
    P = J / J.sum()
    pa, pb = P.sum(1), P.sum(0)
    nz = P > 0
    mi = (P[nz] * np.log(P[nz] / (pa[:, None] * pb[None, :])[nz])).sum()
    ha, hb_ = -(pa[pa > 0] * np.log(pa[pa > 0])).sum(), -(pb[pb > 0] * np.log(pb[pb > 0])).sum()
    return float(mi / np.sqrt(ha * hb_)) if ha > 0 and hb_ > 0 else float("nan")


def determines(a, b):  # does a determine b?
    a, b = np.asarray(a).ravel(), np.asarray(b).ravel()
    return all(len(np.unique(b[a == x])) == 1 for x in np.unique(a))


col_rows = []
pairs_pre = [("PH", "PC"), ("PH", "WE"), ("PC", "WE"), ("PH", "AP"), ("PH", "VS"), ("AP", "VS")]
for x, y in pairs_pre:
    col_rows.append({"level": "pre-stitch obs (9x240)", "a": x, "b": y, "NMI": nmi(CTX_PRE[x], CTX_PRE[y]),
                     "a_determines_b": determines(CTX_PRE[x], CTX_PRE[y]),
                     "b_determines_a": determines(CTX_PRE[y], CTX_PRE[x])})
pcph = CTX_PRE["PC"] * 16 + CTX_PRE["PH"]
col_rows.append({"level": "pre-stitch obs (9x240)", "a": "(PC,PH)", "b": "WE", "NMI": nmi(pcph, CTX_PRE["WE"]),
                 "a_determines_b": determines(pcph, CTX_PRE["WE"]), "b_determines_a": False})
phvs = CTX_PRE["PH"] * 4 + CTX_PRE["VS"]
col_rows.append({"level": "pre-stitch obs (9x240)", "a": "(PH,VS)", "b": "AP", "NMI": nmi(phvs, CTX_PRE["AP"]),
                 "a_determines_b": determines(phvs, CTX_PRE["AP"]), "b_determines_a": False})
sedge = np.minimum(np.arange(T), T - 1 - np.arange(T))
sband = np.digitize(sedge, [60, 120, 180])
col_rows.append({"level": "post-stitch t (720)", "a": "series-edge band (60-pt)", "b": "CV",
                 "NMI": nmi(sband, mult), "a_determines_b": determines(sband, mult),
                 "b_determines_a": determines(mult, sband)})
m1_cols = sorted(set(np.r_[np.arange(60), np.arange(180, 240)].tolist()))
col_rows.append({"level": "post-stitch t (720)", "a": "CV=1", "b": "window-edge cols only",
                 "NMI": "", "a_determines_b": True, "b_determines_a": False})

# ---------------------------------------------------------------- write
def wcsv(name, rows_):
    keys = list(dict.fromkeys(k for r in rows_ for k in r.keys()))
    with open(OUT / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows_:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})


wcsv("partA_phase_q99_by_split.csv", A_rows)
wcsv("partA_coverage_q99_by_split.csv", C_rows)
wcsv("stratum_tables.csv", strat_rows)
wcsv("het_summary.csv", het_rows)
wcsv("coverage_decomposition.csv", dec_rows)
wcsv("collinearity.csv", col_rows)


def js(o):
    if isinstance(o, dict):
        return {str(k): js(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [js(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    return o


summary = {"protocol_seal_commit": "5024abe3ece6145a21e6a3debd829008408fb26c",
           "script_sha256": sha(Path(__file__)), "bootstrap": {"B": B, "seed": BOOT_SEED, "unit": "series"},
           "n_series": N, "theta_pre_FIT_q99": {SCALES[i]: theta_pre[i] for i in range(4)},
           "theta_post_FIT_q99": {SCALES[i] + "_RAW": theta_post[i] for i in range(4)},
           "labels": labels_out, "profiles": {f"{k[0]}|{k[1]}": v for k, v in profiles.items()},
           "partA": partA}
json.dump(js(summary), open(OUT / "r6_step1_summary.json", "w"), indent=1)
print(json.dumps(js(labels_out), indent=1))
