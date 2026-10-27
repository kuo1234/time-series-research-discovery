"""Exploratory CPU diagnostic (post hoc, NOT pre-registered; does not change any recorded verdict).
Question: is the w28-vs-w240 trade-off (A3 gain, NAB harm under point AUPRC) a detection difference or a
score-localization vs label-granularity effect? Uses existing Phase R (A, w240) and G1 (B, w28 full memory) scores.
1) dilation: centered moving max of width w applied to BOTH A and B; point AUPRC on original labels.
2) segment-matched event AUC: for each event of length l, share of non-event length-l segments whose max < event max.
3) NAB centre labels: label only the centre point (c=0) or centre +-14 of each NAB window.
"""
import ast, importlib.util, json, pathlib, sys
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score
RUN = pathlib.Path(sys.argv[1]).resolve(); OUT = pathlib.Path(sys.argv[2]).resolve(); OUT.mkdir(parents=True, exist_ok=True)
PRCO = RUN / "VLM4TS"; DATA = PRCO / "data" / "raw"
PILOT = {f"A3Benchmark-TS{k}" for k in [2, 4, 5, 13, 23, 29, 31, 39, 42, 47, 50, 53, 59, 61, 63, 66, 71, 73, 88, 89]}
spec = importlib.util.spec_from_file_location("eu", PRCO / "src" / "evaluation" / "evaluation_utils.py"); eu = importlib.util.module_from_spec(spec); spec.loader.exec_module(eu)
def b_root(d, f):
    if d == "YAHOOA3": return RUN / ("g1_pilot" if f in PILOT else "g1_confirm") / "VLM4TS_B" / "results" / d
    return RUN / "g1_nab" / "VLM4TS_B" / "results" / d
def aligned(p, T, w, s):
    n = (T - w) // s + 1; return eu.align_anomaly_vector(np.load(p), T, w, s, n)
def dil(x, w): return x if w == 1 else pd.Series(x).rolling(w, center=True, min_periods=1).max().to_numpy()
def event_auc(s, iv, lab):
    out = []
    for a, b in iv:
        l = b - a + 1; em = s[a:b + 1].max()
        rm = pd.Series(s).rolling(l).max().to_numpy()            # rm[p] = max s[p-l+1 .. p]
        bad = pd.Series(lab.astype(float)).rolling(l).max().to_numpy()
        ok = (~np.isnan(rm)) & (bad == 0)
        if ok.sum() == 0: continue
        seg = rm[ok]; out.append(float(((seg < em).sum() + 0.5 * (seg == em).sum()) / len(seg)))
    return out
WS = [1, 15, 29, 61, 121, 241, 481]
meta = pd.read_csv(DATA / "datasets_multivariate.csv", header=None, names=["d", "files"])
an = pd.read_csv(DATA / "anomalies.csv"); an = dict(zip(an["signal"], an["events"].apply(ast.literal_eval)))
rows, ev = [], []
for _, r in meta.iterrows():
    d = r["d"].strip()
    if d not in ("YAHOOA3", "artificialWithAnomaly", "realAdExchange"): continue
    for f in ast.literal_eval(r["files"]):
        df = pd.read_csv(DATA / f"{f}.csv"); ts = df["timestamp"].tolist(); T = len(ts)
        iv = [(int(np.searchsorted(ts, s, side="left")), int(np.searchsorted(ts, e, side="right") - 1)) for s, e in an[f]]
        lab = np.zeros(T, bool)
        for a, b in iv: lab[a:b + 1] = True
        S = {"A": aligned(PRCO / "results" / d / f / f"{f}_agg.npy", T, 240, 60), "B": aligned(b_root(d, f) / f / f"{f}_agg.npy", T, 28, 7)}
        labs = {"full": lab}
        if d != "YAHOOA3":
            for c in (0, 14):
                lc = np.zeros(T, bool)
                for a, b in iv: m = (a + b) // 2; lc[max(0, m - c): m + c + 1] = True
                labs[f"centre{c}"] = lc
        for arm, s in S.items():
            for w in WS:
                ds = dil(s, w)
                for ln, L in labs.items():
                    rows.append({"dataset": d, "series": f, "arm": arm, "w": w, "labels": ln, "AUPRC": average_precision_score(L, ds)})
            for x in event_auc(s, iv, lab): ev.append({"dataset": d, "series": f, "arm": arm, "event_auc": x})
R = pd.DataFrame(rows); E = pd.DataFrame(ev)
R.to_csv(OUT / "diag_dilation.csv", index=False); E.to_csv(OUT / "diag_event_auc.csv", index=False)
mac = R.groupby(["dataset", "labels", "w", "arm"]).AUPRC.mean().unstack("arm").round(4)
mac["B_minus_A"] = (mac.B - mac.A).round(4)
print(mac.to_string())
ea = E.groupby(["dataset", "arm"]).event_auc.agg(["count", "mean", "median"]).round(4); print(ea.to_string())
ps = E.groupby(["dataset", "series", "arm"]).event_auc.mean().unstack("arm"); ps["d"] = ps.B - ps.A
print(ps.groupby("dataset").d.agg(lambda x: f"mean {x.mean():.4f} pos {(x > 0).sum()}/{len(x)}").to_string())
E2 = E.copy(); E2["i"] = E2.groupby(["dataset", "series", "arm"]).cumcount(); pe = E2.pivot_table(index=["dataset", "series", "i"], columns="arm", values="event_auc")
print("events B>A / B<A / tie:", pe.groupby("dataset").apply(lambda q: f"{(q.B > q.A).sum()}/{(q.B < q.A).sum()}/{(q.B == q.A).sum()}").to_string())
