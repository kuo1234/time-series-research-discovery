"""CLP-1 metrics (CLP1_PROTOCOL.md). CPU. Opens labels ONLY for E-READ DEV series (already exposed); HOLD never opened.
Per series x arm: VUS-PR (TSB-AD generate_curve 'opt', 250, win = find_length_rank(value, 1)), point AP, and AP8 (labels dilated
by +-8 points) -- VUS/AP are the sealed E-READ/PAPER11 formulas. Arms: 11 CLP1 vectors; E-READ stored INC = FINAL|OEWK|LMP|TOP25|MEAN,
B6P = B6|OEWK|P|TOP25|MEAN, FP = FINAL|OEWK|P|TOP25|MEAN; DUAL_MAX = max(rz(B6P), rz(INC)) on aligned vectors (E-READ rule);
saved baselines DIFF / CHRONOS.
Evaluator parity (TECH_STOP): INC, B6P, FP vs E-READ DEV per-series CSV and DUAL_MAX vs E-READ DEV_DUAL CSV: max|dVUS|, max|dAP| <= 1e-9.
SMOKE: computes parity only and writes NO per-arm table.
Usage: python clp1_metrics.py <RUN> <CLP1_OUT> <EREAD_SCORES_DIR> <EREAD_METRICS_DIR> <OUT> <series_manifest.csv> <eread_split.csv> <FULL|SMOKE>"""
import json, pathlib, sys
from multiprocessing import get_context
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score
RUN, CO, ESC, EMD, OUT, MANCSV, SPLITCSV = (pathlib.Path(a).resolve() for a in sys.argv[1:8]); MODE = sys.argv[8]
HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); import p11_common as pc
sys.path.insert(0, str(RUN / "e_confirm_scripts")); import g1_pilot_metrics as gp
W, S = 240, 60; BASE = ["DIFF", "CHRONOS"]
EARMS = {"INC": "FINAL|OEWK|LMP|TOP25|MEAN", "B6P": "B6|OEWK|P|TOP25|MEAN", "FP": "FINAL|OEWK|P|TOP25|MEAN"}
def rz(v):
    med = np.median(v); mad = np.median(np.abs(v - med)); return (v - med) / (1.4826 * mad + 1e-12)
def dilate(lab, r=8):
    idx = np.flatnonzero(lab); out = np.zeros_like(lab)
    for i in idx: out[max(0, i - r): i + r + 1] = 1
    return out
def one(args):
    b, f = args
    from TSB_AD.utils.slidingWindows import find_length_rank
    from TSB_AD.evaluation.metrics import generate_curve
    eu = gp.load(RUN / "VLM4TS" / "src" / "evaluation" / "evaluation_utils.py", "eu")
    p = pc.paths(RUN, b, f); x = pd.read_csv(p["data"] / f"{f}.csv")["value"].to_numpy(float); T = len(x)
    an = pd.read_csv(p["data"] / "anomalies.csv"); an = dict(zip(an["signal"], an["events"].apply(json.loads)))
    T2, iv, lab = gp.labels(p["data"], f, an); assert T2 == T
    win = int(find_length_rank(x.reshape(-1, 1), rank=1)); n = pc.nwin(T)
    al = lambda v: eu.align_anomaly_vector(np.asarray(v, float), T, W, S, n)
    c = np.load(CO / "scores" / b / f"{f}.npz"); e = np.load(ESC / b / f"{f}.npz")
    sig = {k: al(c[k]) for k in c.files}; sig.update({k: al(e[v]) for k, v in EARMS.items()})
    sig["DUAL_MAX"] = np.maximum(rz(sig["B6P"]), rz(sig["INC"]))
    kind, G, ds = pc.BENCH[b]
    bdirs = ([RUN / "e_confirm" / "out" / d / G for d in ("baselines", "baselines_chronos")] if kind == "ec"
             else [RUN / "e_expand" / "out" / d / "P" for d in ("baselines", "baselines_chronos")])
    for d in bdirs:
        q = d / f"{f}.npz"
        if q.exists():
            zz = np.load(q); sig.update({k: zz[k] for k in zz.files if k in BASE})
    if MODE == "SMOKE": sig = {k: sig[k] for k in ("INC", "B6P", "FP", "DUAL_MAX")}
    rows = []; lab8 = dilate(lab)
    for a, v in sig.items():
        v = np.asarray(v, float); assert v.shape[0] == T and np.isfinite(v).all(), (b, f, a, v.shape)
        r = dict(benchmark=b, series=f, arm=a, T=T, labeled=bool(lab.any()), win=win)
        if lab.any():
            r.update(VUS=float(generate_curve(lab.astype(int), v, win, "opt", 250)[7]), AP=float(average_precision_score(lab, v)),
                     AP8=float(average_precision_score(lab8, v)))
        rows.append(r)
    return rows
def main():
    OUT.mkdir(parents=True, exist_ok=True); g = json.load(open(CO / "gate.json"))
    if g.get("status") != "DONE": print("CLP1_METRICS_BLOCKED score stage not DONE"); sys.exit(3)
    if MODE == "FULL" and g.get("smoke"): print("CLP1_METRICS_BLOCKED smoke scores"); sys.exit(3)
    M = pd.read_csv(MANCSV).merge(pd.read_csv(SPLITCSV), on=["benchmark", "series"]); M = M[M.split == "DEV"]
    avail = {(q.parent.name, q.stem) for q in (CO / "scores").rglob("*.npz")}
    jobs = [(r.benchmark, r.series) for r in M.itertuples() if (r.benchmark, r.series) in avail]
    with get_context("spawn").Pool(18) as p: res = p.map(one, jobs, chunksize=1)
    L = pd.DataFrame([r for rr in res for r in rr])
    ref = pd.read_csv(EMD / "eread_per_series_arm_DEV.csv"); refd = pd.read_csv(EMD / "eread_per_series_arm_DEV_DUAL.csv"); par = {}
    for mine, theirs, R in (("INC", EARMS["INC"], ref), ("B6P", EARMS["B6P"], ref), ("FP", EARMS["FP"], ref), ("DUAL_MAX", "DUAL_MAX", refd)):
        m = L[(L.arm == mine) & L.labeled].set_index(["benchmark", "series"]); r = R[(R.arm == theirs) & R.labeled].set_index(["benchmark", "series"]); j = m.index.intersection(r.index)
        par[mine] = {"n": int(len(j)), "dVUS": float(np.max(np.abs(m.loc[j, "VUS"] - r.loc[j, "VUS"]))) if len(j) else None,
                     "dAP": float(np.max(np.abs(m.loc[j, "AP"] - r.loc[j, "AP"]))) if len(j) else None}
    ok = all(v["n"] > 0 and v["dVUS"] <= 1e-9 and v["dAP"] <= 1e-9 for v in par.values())
    json.dump({"pass": ok, "mode": MODE, "detail": par}, open(OUT / f"clp1_evaluator_parity_{MODE}.json", "w"), indent=1)
    if not ok: print("TECH_STOP evaluator parity", json.dumps(par)); sys.exit(7)
    if MODE == "FULL": L.to_csv(OUT / "clp1_per_series_arm_DEV.csv", index=False)
    print("CLP1_METRICS_DONE", MODE, "series", len(jobs), json.dumps(par))
if __name__ == "__main__":
    main()
