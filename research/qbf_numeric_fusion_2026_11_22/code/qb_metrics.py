"""Q-B metrics (QB_PROTOCOL.md section 4). Opens labels ONLY for E-READ DEV non-Yahoo series (already exposed); HOLD
never opened. Per series x arm: VUS-PR (TSB-AD generate_curve 'opt', 250, win = find_length_rank(value, 1)), point AP,
AP8 (labels dilated +-8), EVT (mean per-event AUC). Per event x arm: EVT-AUC_e, LOCERR_e, plus label-derived strata.
Evaluator parity (TECH_STOP, exit 7): INC / FP / FIXED vs E-READ DEV per-series CSV, DIFF / CHRONOS vs CLP-1 DEV CSV,
max|dVUS|, max|dAP| <= 1e-9.  SMOKE: parity only, no tables.
Usage: python qb_metrics.py <RUN> <QB_SCORE_OUT> <EREAD_SCORES_DIR> <EREAD_DEV_CSV> <CLP1_DEV_CSV> <OUT> <manifest> <split> <FULL|SMOKE>"""
import json, pathlib, sys
from multiprocessing import get_context
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score
RUN, QO, ESC, ECSV, CCSV, OUT, MANCSV, SPLITCSV = (pathlib.Path(a).resolve() for a in sys.argv[1:9]); MODE = sys.argv[9]
HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); import p11_common as pc, qb_common as q
sys.path.insert(0, str(RUN / "e_confirm_scripts")); import g1_pilot_metrics as gp
NY = ["NAB_Art", "NAB_AdEx", "NAB_AWS", "NAB_Traffic", "NAB_Tweets", "MSL", "SMAP"]
EARMS = {"INC": "FINAL|OEWK|LMP|TOP25|MEAN", "FP": "FINAL|OEWK|P|TOP25|MEAN", "FIXED": "FINAL|M0|LMP|TOP25|MEAN"}
BASE = ["DIFF", "MP", "SubPCA", "POLY", "CHRONOS"]
PRE_ALIGN = q.ARMS_A + ["RAW_APk3_ovl"]
LCLS = [(16, "L<=16"), (60, "L17-60"), (240, "L61-240"), (10 ** 12, "L>240")]


def dilate(lab, r=8):
    idx = np.flatnonzero(lab); out = np.zeros_like(lab)
    for i in idx: out[max(0, i - r): i + r + 1] = 1
    return out


def events(lab):
    d = np.diff(np.concatenate([[0], lab.astype(int), [0]])); s = np.flatnonzero(d == 1); e = np.flatnonzero(d == -1) - 1
    return list(zip(s, e))


def amp_index(x, lab, s, e, ctx=240):
    idx = np.r_[max(0, s - ctx):s, e + 1:min(len(x), e + 1 + ctx)]; idx = idx[lab[idx] == 0] if len(idx) else idx
    if len(idx) < 10: return np.nan
    med = np.median(x[idx]); mad = np.median(np.abs(x[idx] - med))
    return float(np.max(np.abs(x[s:e + 1] - med)) / (1.4826 * mad + 1e-12))


def one(args):
    b, f = args
    from TSB_AD.utils.slidingWindows import find_length_rank
    from TSB_AD.evaluation.metrics import generate_curve
    eu = gp.load(RUN / "VLM4TS" / "src" / "evaluation" / "evaluation_utils.py", "eu")
    p = pc.paths(RUN, b, f); x = pd.read_csv(p["data"] / f"{f}.csv")["value"].to_numpy(float); T = len(x)
    an = pd.read_csv(p["data"] / "anomalies.csv"); an = dict(zip(an["signal"], an["events"].apply(json.loads)))
    T2, iv, lab = gp.labels(p["data"], f, an); assert T2 == T
    win = int(find_length_rank(x.reshape(-1, 1), rank=1)); n = pc.nwin(T)
    al = lambda v: eu.align_anomaly_vector(np.asarray(v, float), T, q.W, q.S, n)
    e = np.load(ESC / b / f"{f}.npz"); sig = {k: al(e[v]) for k, v in EARMS.items()}
    kind, G, ds = pc.BENCH[b]
    bdirs = ([RUN / "e_confirm" / "out" / d / G for d in ("baselines", "baselines_chronos")] if kind == "ec"
             else [RUN / "e_expand" / "out" / d / "P" for d in ("baselines", "baselines_chronos")])
    for d in bdirs:
        qq = d / f"{f}.npz"
        if qq.exists():
            zz = np.load(qq); sig.update({k: np.asarray(zz[k], float) for k in zz.files if k in BASE})
    if MODE == "FULL":
        c = np.load(QO / "scores" / b / f"{f}.npz")
        for k in c.files: sig[k] = al(c[k]) if k in PRE_ALIGN else np.asarray(c[k], float)
    else:
        sig = {k: sig[k] for k in ("INC", "FP", "FIXED", "DIFF", "CHRONOS")}
    rows, erows = [], []; lab = lab.astype(int); lab8 = dilate(lab); ev = events(lab); normal = lab8 == 0
    meta = [dict(ev=k, s=int(s0), e=int(e0), L=int(e0 - s0 + 1), amp=amp_index(x, lab, s0, e0)) for k, (s0, e0) in enumerate(ev)]
    for a, v in sig.items():
        v = np.asarray(v, float); assert v.shape[0] == T and np.isfinite(v).all(), (b, f, a, v.shape)
        r = dict(benchmark=b, series=f, arm=a, T=T, labeled=bool(lab.any()), win=win, n_events=len(ev))
        if lab.any():
            sn = np.sort(v[normal]); aucs = []
            for mt in meta:
                s0, e0 = mt["s"], mt["e"]; sc = v[s0:e0 + 1].max()
                auc = (np.searchsorted(sn, sc, "left") + 0.5 * (np.searchsorted(sn, sc, "right") - np.searchsorted(sn, sc, "left"))) / max(len(sn), 1)
                lo, hi = max(0, s0 - 240), min(T, e0 + 241); t = lo + int(np.argmax(v[lo:hi]))
                loc = 0 if s0 <= t <= e0 else int(min(abs(t - s0), abs(t - e0)))
                aucs.append(auc); erows.append(dict(benchmark=b, series=f, arm=a, ev=mt["ev"], L=mt["L"], amp=mt["amp"], evt_auc=float(auc), locerr=loc))
            r.update(VUS=float(generate_curve(lab, v, win, "opt", 250)[7]), AP=float(average_precision_score(lab, v)),
                     AP8=float(average_precision_score(lab8, v)), EVT=float(np.mean(aucs)))
        rows.append(r)
    return rows, erows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if MODE == "FULL":
        g = json.load(open(QO / "gate.json"))
        if g.get("status") != "DONE" or g.get("smoke"): print("QB_METRICS_BLOCKED score stage not DONE/FULL"); sys.exit(3)
    M = pd.read_csv(MANCSV).merge(pd.read_csv(SPLITCSV), on=["benchmark", "series"]); M = M[(M.split == "DEV") & M.benchmark.isin(NY)]
    jobs = [(r.benchmark, r.series) for r in M.itertuples()]
    if MODE == "SMOKE": jobs = jobs[:6]
    with get_context("spawn").Pool(16) as p: res = p.map(one, jobs, chunksize=1)
    L = pd.DataFrame([r for rr, _ in res for r in rr]); E = pd.DataFrame([r for _, ee in res for r in ee])
    ref = pd.read_csv(ECSV); cref = pd.read_csv(CCSV); par = {}
    for mine, theirs, Rf in [(k, v, ref) for k, v in EARMS.items()] + [("DIFF", "DIFF", cref), ("CHRONOS", "CHRONOS", cref)]:
        m = L[(L.arm == mine) & L.labeled].set_index(["benchmark", "series"]); r = Rf[(Rf.arm == theirs) & Rf.labeled].set_index(["benchmark", "series"])
        j = m.index.intersection(r.index)
        par[mine] = {"n": int(len(j)), "n_expected": int(len(m)), "dVUS": float(np.max(np.abs(m.loc[j, "VUS"] - r.loc[j, "VUS"]))) if len(j) else None,
                     "dAP": float(np.max(np.abs(m.loc[j, "AP"] - r.loc[j, "AP"]))) if len(j) else None}
    ok = all(v["n"] > 0 and v["n"] == v["n_expected"] and v["dVUS"] <= 1e-9 and v["dAP"] <= 1e-9 for v in par.values())
    json.dump({"pass": ok, "mode": MODE, "detail": par}, open(OUT / f"qb_evaluator_parity_{MODE}.json", "w"), indent=1)
    if not ok: print("TECH_STOP evaluator parity", json.dumps(par)); sys.exit(7)
    if MODE == "FULL":
        L.to_csv(OUT / "qb_per_series_arm_DEV.csv", index=False); E.to_csv(OUT / "qb_per_event_arm_DEV.csv", index=False)
    print("QB_METRICS_DONE", MODE, "series", len(jobs), json.dumps(par))


if __name__ == "__main__":
    main()
