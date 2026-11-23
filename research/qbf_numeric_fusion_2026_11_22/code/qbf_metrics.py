"""Q-BF metrics (FUSION_PROTOCOL.md section 4.2). Uses the sealed Q-B evaluator qb_metrics.one UNCHANGED (vendored,
byte-identical to PR #83 seal b7396e7). Arms whose key is not in qb_metrics.PRE_ALIGN (MIX, Q16, Q240, Line B) are taken
as length-T vectors (no re-alignment).  argv[1:10] are exactly qb_metrics' own arguments (it parses them at import).
TECH_STOP (exit 7, no MIX tables written) unless ALL parities hold:
  P1 qb_metrics' own parity: INC / FP / FIXED vs E-READ DEV CSV, DIFF / CHRONOS vs CLP-1 DEV CSV (VUS, AP <= 1e-9)
  P2 every Q-B arm vs the committed Q-B per-series CSV (VUS, AP, AP8, EVT <= 1e-9) and per-event CSV (evt_auc <= 1e-9, locerr ==)
  P3 rank-invariance controls: Q16 == A16_RAW and Q240 == A240_RAW on every metric (<= 1e-9) and per-event row
  P4 (FULL) MIX present, finite, for all 65 series; MIX event rows == INC event rows
Usage: python qbf_metrics.py <RUN> <QO> <EREAD_SCORES> <EREAD_DEV_CSV> <CLP1_DEV_CSV> <OUT> <manifest> <split> FULL <QB_SERIES_CSV> <QB_EVENT_CSV> <FULL|SMOKE>"""
import json, pathlib, resource, sys, time
from multiprocessing import get_context
import numpy as np, pandas as pd
HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
assert sys.argv[9] == "FULL", "qb_metrics must load the score npz (its FULL path)"
import qb_metrics as qm
QBSER, QBEV = pathlib.Path(sys.argv[10]).resolve(), pathlib.Path(sys.argv[11]).resolve(); MODE = sys.argv[12]
TOL = 1e-9; MET = ["VUS", "AP", "AP8", "EVT"]


def maxdiff(a, b, cols, keys):
    m = a.merge(b, on=keys, suffixes=("", "_ref"), validate="one_to_one")
    out = {"n": int(len(m)), "n_left": int(len(a)), "n_right": int(len(b))}
    for c in cols:
        x, y = m[c].to_numpy(float), m[c + "_ref"].to_numpy(float); both_nan = np.isnan(x) & np.isnan(y)
        out[c] = float(np.nanmax(np.where(both_nan, 0, np.abs(x - y)))) if len(m) else None
        out[c + "_nan_mismatch"] = int((np.isnan(x) ^ np.isnan(y)).sum())
    return out


def main():
    t0 = time.time(); OUT = qm.OUT; OUT.mkdir(parents=True, exist_ok=True)
    g = json.load(open(qm.QO / "gate.json"))
    if g.get("status") != "DONE" or g.get("smoke") != (MODE == "SMOKE"): print("QBF_METRICS_BLOCKED score stage", g); sys.exit(3)
    M = pd.read_csv(qm.MANCSV).merge(pd.read_csv(qm.SPLITCSV), on=["benchmark", "series"]); M = M[(M.split == "DEV") & M.benchmark.isin(qm.NY)]
    jobs = [(r.benchmark, r.series) for r in M.itertuples()]
    if MODE == "SMOKE": jobs = [j for j in jobs if j[0] in ("NAB_Art", "NAB_AdEx")][:3]
    with get_context("spawn").Pool(16) as p: res = p.map(qm.one, jobs, chunksize=1)
    L = pd.DataFrame([r for rr, _ in res for r in rr]); E = pd.DataFrame([r for _, ee in res for r in ee])
    if MODE == "SMOKE": assert "MIX" not in set(L.arm), "MIX must not be evaluated in SMOKE"
    par = {}; K = ["benchmark", "series"]; KE = K + ["ev"]
    # P1
    ref = pd.read_csv(qm.ECSV); cref = pd.read_csv(qm.CCSV)
    for mine, theirs, Rf in [(k, v, ref) for k, v in qm.EARMS.items()] + [("DIFF", "DIFF", cref), ("CHRONOS", "CHRONOS", cref)]:
        a = L[(L.arm == mine) & L.labeled][K + ["VUS", "AP"]]; b = Rf[(Rf.arm == theirs) & Rf.labeled][K + ["VUS", "AP"]]
        b = b.merge(a[K], on=K)
        par[f"P1:{mine}"] = maxdiff(a, b, ["VUS", "AP"], K)
    # P2
    qs = pd.read_csv(QBSER); qe = pd.read_csv(QBEV); keyset = set(map(tuple, L[K].drop_duplicates().to_numpy()))
    qs = qs[[tuple(x) in keyset for x in qs[K].to_numpy()]]; qe = qe[[tuple(x) in keyset for x in qe[K].to_numpy()]]
    for arm in sorted(qs.arm.unique()):
        a = L[L.arm == arm][K + ["labeled", "n_events"] + MET]; b = qs[qs.arm == arm][K + ["labeled", "n_events"] + MET]
        par[f"P2:{arm}"] = maxdiff(a, b, MET + ["n_events"], K)
        ea = E[E.arm == arm][KE + ["evt_auc", "locerr", "L"]]; eb = qe[qe.arm == arm][KE + ["evt_auc", "locerr", "L"]]
        par[f"P2E:{arm}"] = maxdiff(ea, eb, ["evt_auc", "locerr", "L"], KE)
    # P3
    for ctl, base in (("Q16", "A16_RAW"), ("Q240", "A240_RAW")):
        a = L[L.arm == ctl][K + MET]; b = L[L.arm == base][K + MET]; par[f"P3:{ctl}"] = maxdiff(a, b, MET, K)
        ea = E[E.arm == ctl][KE + ["evt_auc", "locerr"]]; eb = E[E.arm == base][KE + ["evt_auc", "locerr"]]
        par[f"P3E:{ctl}"] = maxdiff(ea, eb, ["evt_auc", "locerr"], KE)
    ok = True; why = []
    for k, v in par.items():
        full = v["n"] == v["n_left"] == v["n_right"] and v["n"] > 0
        vals = [v[c] for c in v if c not in ("n", "n_left", "n_right") and not c.endswith("_nan_mismatch")]
        nanmm = sum(v[c] for c in v if c.endswith("_nan_mismatch"))
        if not (full and all(x is not None and x <= TOL for x in vals) and nanmm == 0): ok = False; why.append(k)
    if MODE == "FULL":
        mx = L[L.arm == "MIX"]; p4 = len(mx) == 65 and len(E[E.arm == "MIX"]) == len(E[E.arm == "INC"]) and mx[mx.labeled].VUS.notna().all()
        par["P4"] = {"mix_rows": int(len(mx)), "mix_events": int((E.arm == "MIX").sum()), "inc_events": int((E.arm == "INC").sum()), "pass": bool(p4)}
        if not p4: ok = False; why.append("P4")
    info = {"pass": ok, "failed": why, "mode": MODE, "series": len(jobs), "wall_s": round(time.time() - t0, 1),
            "children_peak_rss_mb": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024, "detail": par}
    json.dump(info, open(OUT / f"qbf_parity_{MODE}.json", "w"), indent=1, default=float)
    if not ok: print("TECH_STOP parity", why); sys.exit(7)
    if MODE == "FULL":
        L.to_csv(OUT / "qbf_per_series_arm_DEV.csv", index=False); E.to_csv(OUT / "qbf_per_event_arm_DEV.csv", index=False)
    print("QBF_METRICS_DONE", MODE, "series", len(jobs), "wall_s", info["wall_s"])


if __name__ == "__main__":
    main()
