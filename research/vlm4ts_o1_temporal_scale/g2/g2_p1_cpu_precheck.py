"""G2-P1 CPU-only safety precheck (#20 Reviewer 6392013821). NO model forward, NO download, NO VLM, NO A4 / new NAB.

Reads EXISTING private scores on kuo (never committed): Phase R w240 scores (A) and G1 full-memory w28 scores (B) for
Yahoo A3 (100) and NAB Art (6) / AdEx (5). These are EXPLORATION sets that earlier rounds (G1, D0) have already looked at;
nothing here is a confirm. Labels are used ONLY for offline evaluation; every rule below uses scores only.

Pre-registered in G2_P1_DECISION.md section 2 (sealed BEFORE this script is run on real data):
  K = 10 disjoint w28 candidate windows (start 7k, width 28), greedy by coarse window-max of s_A (= D0 rule R1).
  Merge = replace s_A on refined points by s_B moment-matched to s_A over the union of refined points (D0/P0 rule).
  Arms:
    A          coarse only (never refine)
    B          fixed w28 full-memory (reference, 9.5x cost)
    ALWAYS     top-K, replace merge                                  (cascade baseline)
    GATE       top-K among candidates passing the width gate, replace merge   <- the one proposed rule
    GATE_DROP  ALWAYS's top-K minus gated-off windows (no refill), replace merge   (secondary)
    MAXFUSE    top-K, add-only merge h = max(s_A, matched s_B)        (fusion competitor)
    RANDK      K random disjoint windows, replace merge, 20 seeds     (random-K competitor)
  Width gate: thr = mean(s_A) + 2 std(s_A) (D0 definition, not tuned); L_c = length of the longest maximal run of
  s_A > thr that intersects candidate span [7c, 7c+28); a candidate PASSES iff L_c <= 240 (one coarse window).
  The B scores are the full-memory counterfactual; this precheck CANNOT replace a sparse-memory NAB GPU check.
Usage: python g2_p1_cpu_precheck.py <RUN> <OUT> [smoke]     (smoke = 1 series, prints shapes/counts only, no metrics)
"""
import ast, importlib.util, json, pathlib, sys
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score

RUN = pathlib.Path(sys.argv[1]).resolve(); OUT = pathlib.Path(sys.argv[2]).resolve(); OUT.mkdir(parents=True, exist_ok=True)
SMOKE = len(sys.argv) > 3 and sys.argv[3] == "smoke"
PRCO = RUN / "VLM4TS"; DATA = PRCO / "data" / "raw"
PILOT = {f"A3Benchmark-TS{k}" for k in [2, 4, 5, 13, 23, 29, 31, 39, 42, 47, 50, 53, 59, 61, 63, 66, 71, 73, 88, 89]}
K, W, S, WC, SC = 10, 28, 7, 240, 60
GATE_L = 240
SEEDS = 20
ALPHAS = [0.1, 0.01, 0.001]
DSETS = ["YAHOOA3", "artificialWithAnomaly", "realAdExchange"]

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
eu = load(PRCO / "src" / "evaluation" / "evaluation_utils.py", "eu")
sys.path.insert(0, str(RUN / "orion_eval")); from orion.evaluation import contextual as oc

def b_root(d, f):
    if d == "YAHOOA3":
        return RUN / ("g1_pilot" if f in PILOT else "g1_confirm") / "VLM4TS_B" / "results" / d
    return RUN / "g1_nab" / "VLM4TS_B" / "results" / d

def aligned(p, T, w, s):
    n = (T - w) // s + 1; return eu.align_anomaly_vector(np.load(p), T, w, s, n), n

def greedy(order, K, allowed=None):
    sel = []
    for i in order:
        i = int(i)
        if allowed is not None and not allowed[i]: continue
        if all(abs(i - j) >= 4 for j in sel):
            sel.append(i)
            if len(sel) == K: break
    return sel

def mask_of(sel, T):
    m = np.zeros(T, bool)
    for i in sel: m[i * S: i * S + W] = True
    return m

def runs_above(x, thr):
    """run id per point (-1 if not above) and run lengths."""
    above = x > thr; rid = np.full(len(x), -1); lens = []; cur = -1
    for t, v in enumerate(above):
        if v:
            if t == 0 or not above[t - 1]: lens.append(0); cur = len(lens) - 1
            rid[t] = cur; lens[cur] += 1
    return rid, np.array(lens, int)

def matched(sA, sB, m):
    sb, sa = sB[m], sA[m]; sd = sb.std()
    return (sb - sb.mean()) / sd * sa.std() + sa.mean() if sd > 0 else sa.copy()

def merge(sA, sB, sel, T, mode):
    h = sA.copy(); m = mask_of(sel, T)
    if m.any():
        v = matched(sA, sB, m); h[m] = v if mode == "replace" else np.maximum(sA[m], v)
    return h, m

def evaluate(score, lab, iv, T):
    det, thr, ew = eu.compute_detection_intervals(score, ALPHAS[0], smoothing=True)
    r = {"M1": average_precision_score(lab, score), "M2": average_precision_score(lab, ew)}
    for a in ALPHAS:
        det = eu.compute_detection_intervals(score, a, smoothing=True)[0]
        _, ofp, ofn, otp = oc.contextual_confusion_matrix(iv, [tuple(x) for x in det], start=0, end=T - 1, weighted=False)
        dm = np.zeros(T, bool)
        for p, q in det: dm[int(p):int(q) + 1] = True
        r[f"otp_{a}"], r[f"ofp_{a}"], r[f"ofn_{a}"] = int(otp), int(ofp), int(ofn)
        r[f"evhit_{a}"] = int(sum(1 for x, y in iv if dm[x:y + 1].any()))
        r[f"evpts_cov_{a}"] = int(sum(dm[x:y + 1].sum() for x, y in iv))
    return r

meta = pd.read_csv(DATA / "datasets_multivariate.csv", header=None, names=["d", "files"])
an = pd.read_csv(DATA / "anomalies.csv"); an = dict(zip(an["signal"], an["events"].apply(ast.literal_eval)))
rows, gate_rows, mech_rows = [], [], []
for _, r in meta.iterrows():
    d = r["d"].strip()
    if d not in DSETS: continue
    for f in ast.literal_eval(r["files"]):
        df = pd.read_csv(DATA / f"{f}.csv"); ts = df["timestamp"].tolist(); T = len(ts)
        iv = [(int(np.searchsorted(ts, s, side="left")), int(np.searchsorted(ts, e, side="right") - 1)) for s, e in an[f]]
        lab = np.zeros(T, bool)
        for a, b in iv: lab[a:b + 1] = True
        sA, nA = aligned(PRCO / "results" / d / f / f"{f}_agg.npy", T, WC, SC)
        sB, nB = aligned(b_root(d, f) / f / f"{f}_agg.npy", T, W, S)
        wmax = np.array([sA[k * S: k * S + W].max() for k in range(nB)])
        order = np.argsort(-wmax, kind="stable")
        thr = sA.mean() + 2 * sA.std(); rid, lens = runs_above(sA, thr)
        Lc = np.array([max([lens[i] for i in set(rid[k * S: k * S + W].tolist()) if i >= 0], default=0) for k in range(nB)])
        passes = Lc <= GATE_L
        sel = {"ALWAYS": greedy(order, K), "GATE": greedy(order, K, passes)}
        sel["GATE_DROP"] = [c for c in sel["ALWAYS"] if passes[c]]
        if SMOKE:
            print(json.dumps({"series": f, "T": T, "nA": nA, "nB": nB, "finite": bool(np.isfinite(sA).all() and np.isfinite(sB).all()),
                              "n_runs": int(len(lens)), "share_pass": round(float(passes.mean()), 3),
                              "k": {k: len(v) for k, v in sel.items()}})); sys.exit(0)
        base = {"dataset": d, "series": f, "T": T, "nA": nA, "nB": nB, "events": len(iv), "label_points": int(lab.sum())}
        arms = {"A": (sA, 0), "B": (sB, nB)}
        for name in ("ALWAYS", "GATE", "GATE_DROP"):
            h, _ = merge(sA, sB, sel[name], T, "replace"); arms[name] = (h, len(sel[name]))
        arms["MAXFUSE"] = (merge(sA, sB, sel["ALWAYS"], T, "max")[0], len(sel["ALWAYS"]))
        for name, (sc, k) in arms.items():
            rows.append({**base, "arm": name, "seed": -1, "refined_windows": k, **evaluate(sc, lab, iv, T)})
        rng = np.random.default_rng(20261024)
        for sd in range(SEEDS):
            rs = greedy(rng.permutation(nB), K); h, _ = merge(sA, sB, rs, T, "replace")
            rows.append({**base, "arm": "RANDK", "seed": sd, "refined_windows": len(rs), **evaluate(h, lab, iv, T)})
        gate_rows.append({**base, "share_windows_pass": float(passes.mean()), "always_gated_off": int(sum(not passes[c] for c in sel["ALWAYS"])),
                          "gate_refill_changed": int(len(set(sel["GATE"]) ^ set(sel["ALWAYS"])) // 2), "max_run_len": int(lens.max()) if len(lens) else 0})
        # mechanism diagnostic (labels used offline only): per ALWAYS candidate overlapping an event, mean(matched s_B - s_A) on its event points
        m = mask_of(sel["ALWAYS"], T); v = matched(sA, sB, m); delta = np.zeros(T); delta[m] = v - sA[m]
        for c in sel["ALWAYS"]:
            sp = np.arange(c * S, c * S + W); ev = lab[sp]
            if not ev.any(): continue
            pos = "inside" if ev.all() else "boundary"
            mech_rows.append({"dataset": d, "series": f, "cand": c, "position": pos, "gated_off": bool(not passes[c]), "L_c": int(Lc[c]),
                              "delta_on_event_pts": float(delta[sp][ev].mean())})
R = pd.DataFrame(rows); G = pd.DataFrame(gate_rows); M = pd.DataFrame(mech_rows)
R.round(6).to_csv(OUT / "g2p1_series_arm.csv", index=False); G.to_csv(OUT / "g2p1_gate_stats.csv", index=False); M.round(6).to_csv(OUT / "g2p1_mechanism.csv", index=False)

# ---- aggregate + pre-registered decision ----
per = R.groupby(["dataset", "series", "arm"]).mean(numeric_only=True).reset_index()   # RANDK averaged over seeds per series
summ = {"scope": "CPU-only, full-memory w28 counterfactual, exploration sets (A3 100, NAB Art 6, AdEx 5); not a confirm", "datasets": {}}
for d in DSETS:
    Q = per[per.dataset == d]; dd = {}
    for arm in ["A", "B", "ALWAYS", "GATE", "GATE_DROP", "MAXFUSE", "RANDK"]:
        X = Q[Q.arm == arm]; e = {"M1": round(float(X.M1.mean()), 4), "M2": round(float(X.M2.mean()), 4),
                                  "refined_windows_mean": round(float(X.refined_windows.mean()), 2)}
        Y = R[(R.dataset == d) & (R.arm == arm)]
        for a in ALPHAS:
            div = SEEDS if arm == "RANDK" else 1
            tp, fp, fn = Y[f"otp_{a}"].sum() / div, Y[f"ofp_{a}"].sum() / div, Y[f"ofn_{a}"].sum() / div
            p = tp / (tp + fp) if tp + fp else 0.0; rc = tp / (tp + fn) if tp + fn else 0.0
            e[f"orion_{a}"] = {"TP": round(tp, 2), "FP": round(fp, 2), "FN": round(fn, 2), "F1": round(2 * p * rc / (p + rc), 4) if p + rc else 0.0,
                               "event_hit_rate": round(float(Y[f"evhit_{a}"].sum() / Y.events.sum()), 4) if Y.events.sum() else None,
                               "interval_coverage": round(float(Y[f"evpts_cov_{a}"].sum() / Y.label_points.sum()), 4) if Y.label_points.sum() else None}
        dd[arm] = e
    for arm in ["ALWAYS", "GATE", "GATE_DROP", "MAXFUSE", "RANDK"]:
        dd[arm]["dM1_vs_A"] = round(dd[arm]["M1"] - dd["A"]["M1"], 4); dd[arm]["dM2_vs_A"] = round(dd[arm]["M2"] - dd["A"]["M2"], 4)
    summ["datasets"][d] = dd
A3, ART, ADX = (summ["datasets"][d] for d in DSETS)
def ok(arm):
    g_always = A3["ALWAYS"]["dM1_vs_A"]
    keep = g_always > 0 and A3[arm]["dM1_vs_A"] >= 0.8 * g_always
    safe = all(X[arm]["dM1_vs_A"] >= -0.02 and X[arm]["dM2_vs_A"] >= -0.02 for X in (ART, ADX))
    return {"A3_retains_0.8_of_ALWAYS": bool(keep), "NAB_noninferior_M1_M2_-0.02": bool(safe), "both": bool(keep and safe)}
crit = {arm: ok(arm) for arm in ["GATE", "GATE_DROP", "MAXFUSE", "RANDK", "ALWAYS"]}
dominated_by = [arm for arm in ["MAXFUSE", "RANDK"] if crit[arm]["both"] and A3[arm]["dM1_vs_A"] >= A3["GATE"]["dM1_vs_A"]]
summ["criteria"] = crit; summ["gate_dominated_by"] = dominated_by
summ["verdict"] = "P1C_GATE_PASS" if crit["GATE"]["both"] and not dominated_by else "P1C_GATE_FAIL"
summ["gate_stats"] = G.groupby("dataset")[["share_windows_pass", "always_gated_off", "gate_refill_changed", "max_run_len"]].mean().round(3).to_dict(orient="index")
if len(M):
    summ["mechanism"] = M.groupby(["dataset", "position"]).agg(n=("delta_on_event_pts", "size"), delta_mean=("delta_on_event_pts", "mean"),
                                                               share_negative=("delta_on_event_pts", lambda x: float((x < 0).mean())),
                                                               share_gated_off=("gated_off", "mean")).round(4).reset_index().to_dict(orient="records")
(OUT / "g2p1_summary.json").write_text(json.dumps(summ, indent=1, default=float)); print(json.dumps({"verdict": summ["verdict"], "criteria": crit, "dominated_by": dominated_by}))
