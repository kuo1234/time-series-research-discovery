"""O1 re-audit fix 1 (#20 Reviewer 6392766608): EXACT threshold sweep, CPU only, no forward.

Threshold family (upstream 0be0fc5 compute_detection_intervals, global, method='mean'):
    s = EWMA(score, span=max(1, floor(0.01 T)))   [or raw score if smoothing=False]
    flags = s > mean(s) + z * std(s)  (std ddof=0),  z = norm.ppf(1 - alpha), alpha in (0,1)  =>  z ranges over all reals.
Detections are contiguous runs of flags. For one series, the detection set is piecewise constant in tau = mean + z std and changes
only at the distinct values of s; evaluating one tau inside each gap (midpoints, plus below-min and at/above-max) enumerates EVERY
detection set reachable by ANY alpha. Pooled (one alpha shared by all series): breakpoints in z-space are the union over series of
(v - mean_i)/std_i; evaluating every gap of the union enumerates every reachable pooled count vector.
Counting definitions (A3 truths do not overlap each other):
    repo  : TP = sum over detections of #truths overlapped (upstream/HEAD window_wise_metrics), FP = detections overlapping none,
            FN = truths overlapped by no detection
    paper : TP = #detections overlapping >= 1 truth (paper appendix formula), FP, FN as above
    event : TP = #truths overlapped (Orion unweighted contextual for non-overlapping truths), FP, FN as above
Validation (hard): counts at alpha in {0.1, 0.01, 0.001} must equal the upstream-function counts in A_counts_by_series_alpha.csv
(rtp/ptp/fp/fn) for every series and arm; otherwise VALIDATION_FAIL. 'event' vs Orion otp/ofp/ofn is reported as a soft check.
Scope: exact over this threshold family only. Other post-processing (other EWMA span, padding, point-adjust, sliding threshold,
median/MAD) and other evaluators are NOT covered.
Amendment 1 (2026-10-25): the unrestricted family is degenerate (tau below min(s) -> one detection covering the whole series ->
TP = #truths, FP = FN = 0 -> F1 = 1 for ANY score). Added exact sweeps restricted to alpha <= 0.5 (z >= 0) and alpha <= 0.1 (z >= z_0.1,
the paper's loosest stated threshold). Gap k is reachable within a family iff its z upper bound exceeds z_min.
Usage: python o1_reaudit_exact_sweep.py <RUN> <OUT> <A_counts_by_series_alpha.csv>
"""
import ast, importlib.util, json, pathlib, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from scipy.stats import norm
RUN, OUT, ACNT = pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2]).resolve(), pathlib.Path(sys.argv[3]).resolve()
OUT.mkdir(parents=True, exist_ok=True)
PRCO = RUN / "VLM4TS"; DATA = PRCO / "data" / "raw"
PILOT = {f"A3Benchmark-TS{k}" for k in [2, 4, 5, 13, 23, 29, 31, 39, 42, 47, 50, 53, 59, 61, 63, 66, 71, 73, 88, 89]}
ALPHAS = [0.1, 0.01, 0.001]

def load_eu():
    spec = importlib.util.spec_from_file_location("eu", PRCO / "src" / "evaluation" / "evaluation_utils.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

def counts_from_flags(flags, starts_t, ends_t, lab_cs):
    d = np.diff(np.concatenate([[0], flags.astype(np.int8), [0]]))
    ds, de = np.where(d == 1)[0], np.where(d == -1)[0] - 1
    nd = len(ds)
    if nd == 0: return dict(rtp=0, ptp=0, etp=0, fp=0, fn=len(starts_t))
    hit = (lab_cs[de + 1] - lab_cs[ds]) > 0                                   # detection overlaps >= 1 truth point
    nov = np.searchsorted(ds, ends_t, side="right") - np.searchsorted(de, starts_t, side="left")   # dets overlapping each truth
    return dict(rtp=int(nov.sum()), ptp=int(hit.sum()), etp=int((nov > 0).sum()), fp=int(nd - hit.sum()), fn=int((nov == 0).sum()))

def one(args):
    f, arm, smooth = args
    eu = load_eu()
    ts = pd.read_csv(DATA / f"{f}.csv")["timestamp"].tolist(); T = len(ts)
    an = pd.read_csv(DATA / "anomalies.csv"); an = dict(zip(an["signal"], an["events"].apply(ast.literal_eval)))
    iv = sorted((int(np.searchsorted(ts, s, side="left")), int(np.searchsorted(ts, e, side="right") - 1)) for s, e in an[f])
    lab = np.zeros(T, bool)
    for a, b in iv: lab[a:b + 1] = True
    lab_cs = np.concatenate([[0], np.cumsum(lab)])
    st, en = np.array([a for a, _ in iv]), np.array([b for _, b in iv])
    if arm == "A": raw = eu.align_anomaly_vector(np.load(PRCO / "results/YAHOOA3" / f / f"{f}_agg.npy"), T, 240, 60, (T - 240) // 60 + 1)
    else:
        root = RUN / ("g1_pilot" if f in PILOT else "g1_confirm") / "VLM4TS_B" / "results" / "YAHOOA3"
        raw = eu.align_anomaly_vector(np.load(root / f / f"{f}_agg.npy"), T, 28, 7, (T - 28) // 7 + 1)
    s = pd.Series(raw).ewm(span=max(1, int(T * 0.01))).mean().values if smooth else np.asarray(raw, float)
    mu, sd = s.mean(), s.std()
    val = {}
    if smooth:                                                               # validation at the paper's three alphas
        for a in ALPHAS:
            c = counts_from_flags(s > mu + norm.ppf(1 - a) * sd, st, en, lab_cs)
            det_up = eu.compute_detection_intervals(raw, a, smoothing=True)[0]
            val[a] = (c, len(det_up))
    v = np.unique(s)                                                         # ascending distinct values
    taus = np.concatenate([[v[0] - 1.0], (v[:-1] + v[1:]) / 2.0, [v[-1]]])    # below-min, every gap, at max (=> no detections)
    rows = [counts_from_flags(s > t, st, en, lab_cs) for t in taus]
    zb = (v - mu) / sd if sd > 0 else np.zeros_like(v)                       # z breakpoints (tau = v_k)
    zub = np.concatenate([zb, [np.inf]])                                     # z upper bound of each gap (gap k: z in (zb[k-1], zb[k]))
    for r_, u in zip(rows, zub): r_["zub"] = float(u)
    return f, arm, smooth, rows, zb, val

if __name__ == "__main__":
    meta = pd.read_csv(DATA / "datasets_multivariate.csv", header=None, names=["d", "files"])
    A3 = [f for _, r in meta.iterrows() if r["d"].strip() == "YAHOOA3" for f in ast.literal_eval(r["files"])]
    jobs = [(f, arm, sm) for f in A3 for arm in ("A", "B") for sm in (True, False)]
    with ProcessPoolExecutor(16) as ex: res = list(ex.map(one, jobs, chunksize=4))
    # ---- validation against upstream-function counts ----
    ref = pd.read_csv(ACNT); bad, soft = [], []
    for f, arm, sm, rows, zb, val in res:
        if not sm: continue
        for a, (c, ndet) in val.items():
            q = ref[(ref.series == f) & (ref.arm == arm) & (np.isclose(ref.alpha, a))].iloc[0]
            if not (c["rtp"] == q.rtp and c["ptp"] == q.ptp and c["fp"] == q.fp and c["fn"] == q.fn):
                bad.append(f"{f}/{arm}/{a}: mine {c} ref {dict(q)}")
            if not (c["etp"] == q.otp and c["fp"] == q.ofp and c["fn"] == q.ofn): soft.append(f"{f}/{arm}/{a}")
    f1 = lambda tp, fp, fn: (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
    out = {"validation": "PASS" if not bad else "VALIDATION_FAIL", "validation_mismatches": bad[:10], "n_mismatch": len(bad), "event_vs_orion_mismatch_cases": len(soft), "results": {}}
    for subset, keep in (("A3_100", lambda f: True), ("pilot20", lambda f: f in PILOT), ("confirm80", lambda f: f not in PILOT)):
        for arm in ("A", "B"):
            for sm in (True, False):
                R = [(f, rows, zb) for f, a, s_, rows, zb, _ in res if a == arm and s_ == sm and keep(f)]
                key = f"{subset}/{arm}/{'ewma' if sm else 'raw'}"; e = {"thresholds_evaluated_per_series_mean": float(np.mean([len(r) for _, r, _ in R]))}
                for fam, zmin in (("all_alpha", -np.inf), ("alpha_le_0.5", 0.0), ("alpha_le_0.1", float(norm.ppf(0.9)))):
                  for m, tpk in (("repo", "rtp"), ("paper", "ptp"), ("event", "etp")):
                    per = [max(f1(c[tpk], c["fp"], c["fn"]) for c in rows if c["zub"] > zmin) for _, rows, _ in R]   # per-series exact oracle within family
                    allz = np.unique(np.concatenate([zb for _, _, zb in R]))
                    zmid = np.concatenate([[allz[0] - 1.0], (allz[:-1] + allz[1:]) / 2.0, [allz[-1] + 1.0]])
                    if np.isfinite(zmin): zmid = np.unique(np.concatenate([zmid[zmid > zmin], [zmin]]))
                    TP = np.zeros(len(zmid)); FP = np.zeros(len(zmid)); FN = np.zeros(len(zmid))
                    for _, rows, zb in R:
                        k = np.searchsorted(zb, zmid, side="left")     # #values with z_v < z  -> taus index k (gap between v_{k-1}, v_k)
                        arr = np.array([[c[tpk], c["fp"], c["fn"]] for c in rows])
                        TP += arr[k, 0]; FP += arr[k, 1]; FN += arr[k, 2]
                    pf = 2 * TP / np.maximum(2 * TP + FP + FN, 1); j = int(np.argmax(pf))
                    e[f"{fam}/{m}"] = {"exact_macro_perseries_oracle": round(float(np.mean(per)), 4),
                            "exact_pooled_oracle": round(float(pf[j]), 4), "pooled_at": {"z": float(zmid[j]), "alpha": float(norm.sf(zmid[j])), "TP": int(TP[j]), "FP": int(FP[j]), "FN": int(FN[j])},
                            "pooled_gaps_evaluated": int(len(zmid))}
                out["results"][key] = e
    (OUT / "o1_exact_sweep_summary.json").write_text(json.dumps(out, indent=1)); print(json.dumps({"validation": out["validation"], "n_mismatch": len(bad)}))
    for k, e in out["results"].items():
        if k.startswith("A3_100"): print(k, {kk: (v["exact_pooled_oracle"], v["exact_macro_perseries_oracle"]) for kk, v in e.items() if isinstance(v, dict)})
