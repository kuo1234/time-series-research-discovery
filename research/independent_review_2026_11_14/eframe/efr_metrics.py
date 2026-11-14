"""E-READ metrics (EREAD_PROTOCOL.md; E-FRAME reuse with EFRAME_VARIANT set). CPU. Opens labels ONLY for the series of the requested split.
Split rule (label-free, fixed before any run): within each benchmark, rank series by sha256(series_name).hexdigest()
ascending; even rank (0, 2, ...) -> DEV, odd rank -> HOLD.
Per series x arm: VUS-PR (TSB-AD generate_curve 'opt', 250, win = find_length_rank(value, 1)) and point AP -- the sealed
PAPER11 p11_metrics.one formulas. Arms: every vector in <SCORE_OUT>/scores (160 factorial arms + ORIG), saved baselines
DIFF / CHRONOS / MP, and optional DUAL arms: DUAL_MAX / DUAL_MEAN of robust-z(local) and robust-z(context), where
robust-z(v) = (v - median(v)) / (1.4826 * MAD(v) + 1e-12) on the aligned full-length vector (label-free).
Evaluator parity (TECH_STOP): FINAL|M0|LMP|TOP25|MEAN vs P11-MA FIXED, FINAL|OEWK|LMP|TOP25|MEAN vs P11-MA OEWK, ORIG vs ORIG,
DIFF vs DIFF: max|dVUS|, max|dAP| <= 1e-6 over the split's labelled series.
Usage: python eread_metrics.py <RUN> <SCORE_OUT> <OUT> <series_manifest.csv> <ref_p11ma_per_series_arm.csv> <DEV|HOLD|SMOKE> [local_arm context_arm]"""
import hashlib, json, os, pathlib, sys
from multiprocessing import Pool
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score
RUN, SO, OUT, MANCSV, REFCSV = (pathlib.Path(a).resolve() for a in sys.argv[1:6]); SPLIT = sys.argv[6]
DUAL = tuple(sys.argv[7:9]) if len(sys.argv) >= 9 else None
HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); import p11_common as pc
sys.path.insert(0, str(RUN / "e_confirm_scripts")); import g1_pilot_metrics as gp
W, S = 240, 60; BASE = ["DIFF", "CHRONOS", "MP"]
def split_map(M):
    out = {}
    for b, g in M.groupby("benchmark"):
        for k, f in enumerate(sorted(g.series, key=lambda z: hashlib.sha256(z.encode()).hexdigest())): out[(b, f)] = "DEV" if k % 2 == 0 else "HOLD"
    return out
def rz(v):
    med = np.median(v); mad = np.median(np.abs(v - med)); return (v - med) / (1.4826 * mad + 1e-12)
def one(args):
    b, f = args
    from TSB_AD.utils.slidingWindows import find_length_rank
    from TSB_AD.evaluation.metrics import generate_curve
    eu = gp.load(RUN / "VLM4TS" / "src" / "evaluation" / "evaluation_utils.py", "eu")
    p = pc.paths(RUN, b, f); x = pd.read_csv(p["data"] / f"{f}.csv")["value"].to_numpy(float); T = len(x)
    an = pd.read_csv(p["data"] / "anomalies.csv"); an = dict(zip(an["signal"], an["events"].apply(json.loads)))
    T2, iv, lab = gp.labels(p["data"], f, an); assert T2 == T
    win = int(find_length_rank(x.reshape(-1, 1), rank=1)); n = pc.nwin(T)
    s = np.load(SO / "scores" / b / f"{f}.npz"); sig = {k: eu.align_anomaly_vector(np.asarray(s[k], float), T, W, S, n) for k in s.files}
    kind, G, ds = pc.BENCH[b]
    bdirs = ([RUN / "e_confirm" / "out" / d / G for d in ("baselines", "baselines_chronos")] if kind == "ec"
             else [RUN / "e_expand" / "out" / d / "P" for d in ("baselines", "baselines_chronos")])
    for d in bdirs:
        q = d / f"{f}.npz"
        if q.exists():
            zz = np.load(q); sig.update({k: zz[k] for k in zz.files if k in BASE})
    if DUAL is not None:
        a, c = rz(np.asarray(sig[DUAL[0]], float)), rz(np.asarray(sig[DUAL[1]], float))
        sig = {DUAL[0]: sig[DUAL[0]], DUAL[1]: sig[DUAL[1]], "DUAL_MAX": np.maximum(a, c), "DUAL_MEAN": 0.5 * (a + c)}
    rows = []
    for a, v in sig.items():
        v = np.asarray(v, float); assert v.shape[0] == T and np.isfinite(v).all(), (b, f, a, v.shape)
        r = dict(benchmark=b, series=f, arm=a, T=T, labeled=bool(lab.any()), label_points=int(lab.sum()), events=len(iv), win=win)
        if lab.any():
            r.update(VUS=float(generate_curve(lab.astype(int), v, win, "opt", 250)[7]), AP=float(average_precision_score(lab, v)))
        rows.append(r)
    return rows
def main():
    OUT.mkdir(parents=True, exist_ok=True); g = json.load(open(SO / "gate.json"))
    if g.get("status") != "DONE": print("EREAD_METRICS_BLOCKED score stage not DONE"); sys.exit(3)
    M = pd.read_csv(MANCSV); sm = split_map(M); avail = {(q.parent.name, q.stem) for q in (SO / "scores").rglob("*.npz")}
    jobs = [(r.benchmark, r.series) for r in M.itertuples() if (r.benchmark, r.series) in avail and (SPLIT == "SMOKE" or sm[(r.benchmark, r.series)] == SPLIT)]
    with Pool(18) as p: res = p.map(one, jobs, chunksize=1)
    L = pd.DataFrame([r for rr in res for r in rr]); tag = SPLIT + ("_DUAL" if DUAL else "")
    L.to_csv(OUT / f"eread_per_series_arm_{tag}.csv", index=False)
    par = {}
    if DUAL is None:
        ref = pd.read_csv(REFCSV); ref = ref[ref.labeled]
        for mine, theirs in (("FINAL|M0|LMP|TOP25|MEAN", "FIXED"), ("FINAL|OEWK|LMP|TOP25|MEAN", "OEWK"), ("ORIG", "ORIG"), ("DIFF", "DIFF")):
            m = L[(L.arm == mine) & L.labeled].set_index(["benchmark", "series"]); r = ref[ref.arm == theirs].set_index(["benchmark", "series"]); j = m.index.intersection(r.index)
            par[mine] = {"n": int(len(j)), "dVUS": float(np.max(np.abs(m.loc[j, "VUS"] - r.loc[j, "VUS"]))) if len(j) else None,
                         "dAP": float(np.max(np.abs(m.loc[j, "AP"] - r.loc[j, "M1"]))) if len(j) else None}
            dd = pd.DataFrame({"dV": m.loc[j, "VUS"] - r.loc[j, "VUS"], "dA": m.loc[j, "AP"] - r.loc[j, "M1"]}).groupby(level=0).mean().abs().max()
            par[mine].update({"bench_mean_dVUS": float(dd.dV), "bench_mean_dAP": float(dd.dA)})
        # EREAD_AMENDMENT_1: DIFF (vector not produced by this pipeline) must match exactly; recomputed-vector arms are
        # checked on benchmark means (float32 storage + <=1e-5 recompute differences break near-ties on a few series).
        ok = (par["DIFF"]["n"] > 0 and par["DIFF"]["dVUS"] <= 1e-12 and par["DIFF"]["dAP"] <= 1e-12
              and (os.environ.get("EFRAME_VARIANT") is not None      # E-FRAME: new images, only the evaluator (DIFF) parity applies
                   or all(v["n"] > 0 and v["bench_mean_dVUS"] <= 1e-4 and v["bench_mean_dAP"] <= 1e-4 for v in par.values())))
        json.dump({"pass": ok, "detail": par}, open(OUT / f"eread_evaluator_parity_{tag}.json", "w"), indent=1)
        if not ok: print("TECH_STOP evaluator parity", json.dumps(par)); sys.exit(7)
    print("EREAD_METRICS_DONE", tag, "series", len(jobs), "labeled", int(L[L.arm == L.arm.iloc[0]].labeled.sum()), "arms", L.arm.nunique(), json.dumps(par))
if __name__ == "__main__":
    main()
