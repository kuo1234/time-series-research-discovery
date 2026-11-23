"""Q-B Gate 0 fairness audit (label-free; opens NO labels, touches NO HOLD series).
For each E-READ DEV non-Yahoo series: T1 vision readout replica parity (stored FINAL|OEWK|P maps -> FP vector),
Line A support / reference-count / budget / non-overlap audit, Line B budget, timing on CPU.
Usage: python qb_gate0.py <RUN> <EREAD_RUN1> <OUT> <series_manifest.csv> <eread_split.csv>"""
import json, os, pathlib, sys, time
os.environ.setdefault("NUMBA_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
from multiprocessing import get_context
import numpy as np, pandas as pd
RUN, ER, OUT, MANCSV, SPLITCSV = (pathlib.Path(a).resolve() for a in sys.argv[1:6])
HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import p11_common as pc, qb_common as q
NY = ["NAB_Art", "NAB_AdEx", "NAB_AWS", "NAB_Traffic", "NAB_Tweets", "MSL", "SMAP"]


def one(args):
    b, f = args
    p = pc.paths(RUN, b, f); x = pd.read_csv(p["data"] / f"{f}.csv")["value"].to_numpy(float); T = len(x); n = q.nwin(T)
    r = dict(benchmark=b, series=f, T=T, n_win=n)
    mp = np.load(ER / "maps" / b / f"{f}.npz"); sc = np.load(ER / "scores" / b / f"{f}.npz")
    fp = np.asarray(sc["FINAL|OEWK|P|TOP25|MEAN"], float); rep = q.vision_P_readout(mp["FINAL|OEWK|P"])
    r.update(T1_len_ok=bool(rep.shape == fp.shape), T1_maxabs=float(np.max(np.abs(rep - fp))),
             T1_maxrel=float(np.max(np.abs(rep - fp)) / (np.max(np.abs(fp)) + 1e-12)), fp_len=int(fp.shape[0]))
    V = q.vsets(n); r["vision_pairs_P"] = int(sum(len(v) for v in V) * 225 * 225)
    xt = q.upstream_standardise(x); xs = q.minmax(x)
    for m in q.MS:
        t0 = time.time(); v, au = q.lineA(xt, m, "ZN"); r[f"A{m}_s"] = round(time.time() - t0, 3)
        r.update({f"A{m}_{k}": au[k] for k in ("kp", "min_refwin", "med_refwin", "pairs", "min_nonoverlap_gap")})
        r[f"A{m}_len_ok"] = bool(v.shape == fp.shape and np.isfinite(v).all())
        t0 = time.time(); u = q.lineB(xs, m, "ZN"); r[f"B{m}_s"] = round(time.time() - t0, 3)
        r[f"B{m}_pairs"] = int((T - m + 1) * (T - m + 1 - 2 * int(np.ceil(m / 4)) - 1))
        r[f"B{m}_len_ok"] = bool(u.shape == (T,) and np.isfinite(u).all())
    return r


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    M = pd.read_csv(MANCSV).merge(pd.read_csv(SPLITCSV), on=["benchmark", "series"])
    M = M[(M.split == "DEV") & M.benchmark.isin(NY)]
    jobs = [(r.benchmark, r.series) for r in M.itertuples()]
    with get_context("spawn").Pool(16) as p:
        rows = p.map(one, jobs, chunksize=1)
    D = pd.DataFrame(rows); D.to_csv(OUT / "qb_gate0_per_series.csv", index=False)
    g = {"n_series": len(D), "T1_maxabs": float(D.T1_maxabs.max()), "T1_maxrel": float(D.T1_maxrel.max()),
         "T1_len_ok": bool(D.T1_len_ok.all()),
         "lineA_nonoverlap_ok": bool(all((D[f"A{m}_min_nonoverlap_gap"] >= 0).all() for m in q.MS)),
         "len_finite_ok": bool(all(D[f"{L}{m}_len_ok"].all() for L in "AB" for m in q.MS)),
         "min_refwin": int(D.A16_min_refwin.min()),
         "budget_median": {k: float(D[k].median()) for k in ["vision_pairs_P"] + [f"A{m}_pairs" for m in q.MS] + [f"B{m}_pairs" for m in q.MS]},
         "time_total_s": {k: float(D[k].sum()) for k in [f"{L}{m}_s" for L in "AB" for m in q.MS]}}
    json.dump(g, open(OUT / "qb_gate0.json", "w"), indent=1); print("QB_GATE0_DONE", json.dumps(g))


if __name__ == "__main__":
    main()
