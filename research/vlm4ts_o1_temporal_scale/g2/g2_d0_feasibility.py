"""G2-D0 CPU-only feasibility (#20 Reviewer 6385871268). NO model forward, NO download, NO training.

Reads EXISTING private scores on kuo (never committed): Phase R w240 scores (A) for A3 100 + NAB 11, and G1 w28 full-memory
scores (B) from the pilot/confirm/NAB runs. Labels are read ONLY for offline evaluation; every candidate rule uses scores or
raw values only. Outputs are aggregates only.

Pre-declared analyses (A3 100 and NAB 11 are EXPLORATION sets here; nothing below is a confirm):
 1) coverage-cost: w28 candidate windows (start = 7k, width 28) per series, K in KGRID disjoint windows chosen by
    R1 = greedy top window-max of coarse raw score s_A, R2 = same on coarse EWMA, RAND = random disjoint (20 seeds),
    UNIF = evenly spaced. Metrics: A3 point-hit (= event-point coverage) and event-hit; NAB event-hit (>=1 point) AND
    interval coverage (share of event points covered), reported separately. Cost: K fine scoring encodes.
 2) optimistic hybrid AUPRC upper bound: inside the selected windows replace s_A by s_B (full-memory w28 score, i.e. it
    ASSUMES memory parity that local refinement would not have), moment-matched to s_A over the selected points only
    (deployable merge rule, fixed in advance); M1 = point AUPRC, macro per dataset.
 3) per-series selector baselines: ACF find_length (TSB-AD style; choose w28 iff length < sqrt(28*240) ~ 82) and a
    label-using oracle max(M1_A, M1_B) (non-deployable upper bound); cost ratio vs 2-pass w240.
 4) exploratory Spearman between label-free per-series features (log find_length, median coarse peak width above
    mean+2std, share of time above it) and dM1(B-A).
"""
import ast, importlib.util, json, pathlib, sys
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score
from scipy.stats import spearmanr

RUN = pathlib.Path(sys.argv[1]).resolve(); OUT = pathlib.Path(sys.argv[2]).resolve(); OUT.mkdir(parents=True, exist_ok=True)
PRCO = RUN / "VLM4TS"; DATA = PRCO / "data" / "raw"
PILOT = {f"A3Benchmark-TS{k}" for k in [2, 4, 5, 13, 23, 29, 31, 39, 42, 47, 50, 53, 59, 61, 63, 66, 71, 73, 88, 89]}
KGRID = [1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 25, 30, 40]
SEEDS = 20

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
eu = load(PRCO / "src" / "evaluation" / "evaluation_utils.py", "eu")

def b_root(d, f):
    if d == "YAHOOA3":
        return RUN / ("g1_pilot" if f in PILOT else "g1_confirm") / "VLM4TS_B" / "results" / d
    return RUN / "g1_nab" / "VLM4TS_B" / "results" / d

def aligned(p, T, w, s):
    n = (T - w) // s + 1; return eu.align_anomaly_vector(np.load(p), T, w, s, n), n

def find_length(x):
    x = np.asarray(x, float)[:20000]; x = x - x.mean(); n = len(x); base = 3
    f = np.fft.rfft(x, 2 * n); ac = np.fft.irfft(f * np.conj(f))[:401]; ac = ac / ac[0] if ac[0] else ac
    a = ac[base:]; lm = np.where((a[1:-1] > a[:-2]) & (a[1:-1] > a[2:]))[0] + 1
    if len(lm) == 0: return 125
    k = lm[np.argmax(a[lm])]
    return 125 if (k < 3 or k > 300) else int(k + base)

def greedy(scores, K, order=None):
    sel = []
    idx = np.argsort(-scores, kind="stable") if order is None else order
    for i in idx:
        if all(abs(int(i) - j) >= 4 for j in sel):          # window starts are 7 apart; >=4 starts apart = disjoint (28/7)
            sel.append(int(i))
            if len(sel) == K: break
    return sel

def mask_of(sel, T):
    m = np.zeros(T, bool)
    for i in sel: m[i * 7: i * 7 + 28] = True
    return m

meta = pd.read_csv(DATA / "datasets_multivariate.csv", header=None, names=["d", "files"])
an = pd.read_csv(DATA / "anomalies.csv"); an = dict(zip(an["signal"], an["events"].apply(ast.literal_eval)))
cov_rows, hyb_rows, ser_rows = [], [], []
for _, r in meta.iterrows():
    d = r["d"].strip()
    for f in ast.literal_eval(r["files"]):
        df = pd.read_csv(DATA / f"{f}.csv"); ts = df["timestamp"].tolist(); T = len(ts)
        iv = [(int(np.searchsorted(ts, s, side="left")), int(np.searchsorted(ts, e, side="right") - 1)) for s, e in an[f]]
        lab = np.zeros(T, bool)
        for a, b in iv: lab[a:b + 1] = True
        sA, nA = aligned(PRCO / "results" / d / f / f"{f}_agg.npy", T, 240, 60)
        sB, nB = aligned(b_root(d, f) / f / f"{f}_agg.npy", T, 28, 7)
        eA = eu.compute_detection_intervals(sA, 0.1, smoothing=True)[2]
        starts = np.arange(nB) * 7
        wmax_raw = np.array([sA[s:s + 28].max() for s in starts]); wmax_ewma = np.array([eA[s:s + 28].max() for s in starts])
        M1A, M1B = average_precision_score(lab, sA), average_precision_score(lab, sB)
        thr = sA.mean() + 2 * sA.std(); above = sA > thr
        runs, cur = [], 0
        for v in above:
            if v: cur += 1
            elif cur: runs.append(cur); cur = 0
        if cur: runs.append(cur)
        fl = find_length(df["value"].to_numpy())
        ser_rows.append({"dataset": d, "series": f, "T": T, "nA": nA, "nB": nB, "M1_A": M1A, "M1_B": M1B, "find_length": fl,
                         "peak_width_med": float(np.median(runs)) if runs else 0.0, "share_above": float(above.mean())})
        for K in KGRID:
            if K * 28 > T: continue
            sels = {"R1_raw": [greedy(wmax_raw, K)], "R2_ewma": [greedy(wmax_ewma, K)],
                    "UNIF": [sorted(set(np.round(np.linspace(0, nB - 1, K)).astype(int).tolist()))]}
            rng = np.random.default_rng(20261024)
            sels["RAND"] = [greedy(None if False else np.zeros(nB), K, order=rng.permutation(nB)) for _ in range(SEEDS)]
            for rule, ss in sels.items():
                ph, eh, ic, au = [], [], [], []
                for sel in ss:
                    m = mask_of(sel, T)
                    ph.append((lab & m).sum()); eh.append(sum(1 for a, b in iv if m[a:b + 1].any()))
                    ic.append(sum(m[a:b + 1].sum() for a, b in iv))
                    h = sA.copy()
                    if m.any():
                        sb, sa = sB[m], sA[m]; sd = sb.std()
                        h[m] = (sb - sb.mean()) / sd * sa.std() + sa.mean() if sd > 0 else sa
                    au.append(average_precision_score(lab, h))
                cov_rows.append({"dataset": d, "series": f, "rule": rule, "K": K, "fine_windows": len(ss[0]), "time_share": float(mask_of(ss[0], T).mean()),
                                 "label_points": int(lab.sum()), "events": len(iv), "covered_points": float(np.mean(ph)),
                                 "events_hit": float(np.mean(eh)), "event_points_covered": float(np.mean(ic)), "M1_hybrid": float(np.mean(au))})
S = pd.DataFrame(ser_rows); C = pd.DataFrame(cov_rows)
# --- aggregate coverage / hybrid ---
agg = C.groupby(["dataset", "rule", "K"]).agg(series=("series", "nunique"), fine_windows_mean=("fine_windows", "mean"),
      time_share_mean=("time_share", "mean"), label_points=("label_points", "sum"), covered_points=("covered_points", "sum"),
      events=("events", "sum"), events_hit=("events_hit", "sum"), M1_hybrid_macro=("M1_hybrid", "mean")).reset_index()
agg["point_coverage"] = agg.covered_points / agg.label_points; agg["event_hit_rate"] = agg.events_hit / agg.events
base = S.groupby("dataset").agg(M1_A_macro=("M1_A", "mean"), M1_B_macro=("M1_B", "mean"), nA_mean=("nA", "mean"), nB_mean=("nB", "mean")).reset_index()
agg = agg.merge(base, on="dataset")
agg["share_of_B_gain_captured"] = (agg.M1_hybrid_macro - agg.M1_A_macro) / (agg.M1_B_macro - agg.M1_A_macro)
agg["coarse_2pass_encodes"] = 2 * agg.nA_mean
agg["budget_2x_total"] = 4 * agg.nA_mean
agg["fine_budget_left_if_2x"] = 2 * agg.nA_mean   # = budget_2x_total - coarse_2pass (memory m + fine scoring K must fit here)
agg.drop(columns=["covered_points", "events_hit"]).round(4).to_csv(OUT / "g2d0_coverage_cost.csv", index=False)
# --- selectors ---
S["dM1"] = S.M1_B - S.M1_A; S["acf_choose28"] = S.find_length < np.sqrt(28 * 240)
sel_rows = []
for grp, Q in [("YAHOOA3", S[S.dataset == "YAHOOA3"]), ("NAB_Art", S[S.dataset == "artificialWithAnomaly"]), ("NAB_AdEx", S[S.dataset == "realAdExchange"])]:
    base_enc = (2 * Q.nA).sum()
    for name, choose in [("fixed_w240", np.zeros(len(Q), bool)), ("fixed_w28", np.ones(len(Q), bool)),
                         ("ACF_find_length", Q.acf_choose28.to_numpy()), ("ORACLE_label_upper", (Q.M1_B > Q.M1_A).to_numpy())]:
        m1 = np.where(choose, Q.M1_B, Q.M1_A); enc = np.where(choose, 2 * Q.nB, 2 * Q.nA).sum()
        sel_rows.append({"group": grp, "selector": name, "n": len(Q), "share_choose_w28": float(choose.mean()), "M1_macro": round(float(m1.mean()), 4),
                         "encode_ratio_vs_w240": round(float(enc / base_enc), 3)})
pd.DataFrame(sel_rows).to_csv(OUT / "g2d0_selectors.csv", index=False)
fl = S.groupby("dataset").find_length.describe()[["min", "25%", "50%", "75%", "max"]]; fl.to_csv(OUT / "g2d0_find_length_summary.csv")
# --- exploratory feature correlations ---
cr = []
S["log_find_length"] = np.log(S.find_length)
for grp, Q in [("YAHOOA3", S[S.dataset == "YAHOOA3"]), ("NAB", S[S.dataset != "YAHOOA3"]), ("ALL", S)]:
    for ft in ["log_find_length", "peak_width_med", "share_above"]:
        rho, p = spearmanr(Q[ft], Q.dM1); cr.append({"group": grp, "feature": ft, "n": len(Q), "spearman_rho": round(float(rho), 3), "p": round(float(p), 4)})
pd.DataFrame(cr).to_csv(OUT / "g2d0_feature_correlation.csv", index=False)
summ = {"series": int(len(S)), "A3_M1_A": round(S[S.dataset == "YAHOOA3"].M1_A.mean(), 4), "A3_M1_B": round(S[S.dataset == "YAHOOA3"].M1_B.mean(), 4),
        "note": "exploration sets; optimistic hybrid assumes full-memory w28 scores; no confirm"}
(OUT / "g2d0_summary.json").write_text(json.dumps(summ, indent=2)); print(json.dumps(summ))
print(pd.DataFrame(sel_rows).to_string())
