"""Exploratory (post hoc): A3 event AUC with tolerance. Event = [p-k, p+k]; compared with non-event segments of the same length
(segment max vs event-span max). If w28's advantage vanishes at k ~ 15-30, A3 gain is localization (peak offset/smear) only."""
import ast, importlib.util, pathlib, sys
import numpy as np, pandas as pd
RUN = pathlib.Path(sys.argv[1]).resolve(); PRCO = RUN / "VLM4TS"; DATA = PRCO / "data" / "raw"
PILOT = {f"A3Benchmark-TS{k}" for k in [2, 4, 5, 13, 23, 29, 31, 39, 42, 47, 50, 53, 59, 61, 63, 66, 71, 73, 88, 89]}
spec = importlib.util.spec_from_file_location("eu", PRCO / "src" / "evaluation" / "evaluation_utils.py"); eu = importlib.util.module_from_spec(spec); spec.loader.exec_module(eu)
an = pd.read_csv(DATA / "anomalies.csv"); an = dict(zip(an["signal"], an["events"].apply(ast.literal_eval)))
meta = pd.read_csv(DATA / "datasets_multivariate.csv", header=None, names=["d", "files"])
rows = []
for _, r in meta.iterrows():
    if r["d"].strip() != "YAHOOA3": continue
    for f in ast.literal_eval(r["files"]):
        ts = pd.read_csv(DATA / f"{f}.csv")["timestamp"].tolist(); T = len(ts)
        iv = [(int(np.searchsorted(ts, s, side="left")), int(np.searchsorted(ts, e, side="right") - 1)) for s, e in an[f]]
        root = RUN / ("g1_pilot" if f in PILOT else "g1_confirm") / "VLM4TS_B" / "results" / "YAHOOA3"
        S = {"A": eu.align_anomaly_vector(np.load(PRCO / "results/YAHOOA3" / f / f"{f}_agg.npy"), T, 240, 60, (T - 240) // 60 + 1),
             "B": eu.align_anomaly_vector(np.load(root / f / f"{f}_agg.npy"), T, 28, 7, (T - 28) // 7 + 1)}
        for k in (0, 7, 15, 30, 60):
            ex = np.zeros(T, bool)
            for a, b in iv: ex[max(0, a - k): b + k + 1] = True
            for arm, s in S.items():
                for a, b in iv:
                    lo, hi = max(0, a - k), min(T - 1, b + k); l = hi - lo + 1; em = s[lo:hi + 1].max()
                    rm = pd.Series(s).rolling(l).max().to_numpy(); bad = pd.Series(ex.astype(float)).rolling(l).max().to_numpy()
                    ok = (~np.isnan(rm)) & (bad == 0)
                    if ok.sum() < 20: continue
                    seg = rm[ok]; rows.append({"series": f, "k": k, "arm": arm, "ev": a, "auc": ((seg < em).sum() + 0.5 * (seg == em).sum()) / len(seg)})
R = pd.DataFrame(rows); P = R.pivot_table(index=["series", "k", "ev"], columns="arm", values="auc").reset_index()
out = P.groupby("k").apply(lambda q: pd.Series({"events": len(q), "A_mean": q.A.mean(), "B_mean": q.B.mean(), "B_gt_A": int((q.B > q.A).sum()), "B_lt_A": int((q.B < q.A).sum()),
                                                "A_ge_0.99": (q.A >= 0.99).mean(), "B_ge_0.99": (q.B >= 0.99).mean()})).round(4)
print(out.to_string())
