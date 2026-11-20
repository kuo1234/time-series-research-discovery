"""Issue #79 F0 preflight (READ-ONLY, LABEL-FREE). Never opens anomalies.csv or calls g1_pilot_metrics.labels.
Checks for each of the 492 paper-11 series: run1/scores keys present; stitched length == (n-1)*60+240; aligned length == T;
finite; T60_PONLY length == T and finite; saved DIFF baseline present / equals |x_t - x_{t-1}| (prepend x0); MAD==0 flags;
tile counts floor(T/60); split membership.  Usage: python f0_preflight.py <RUN> <EREAD_ROOT> <OUT_JSON>"""
import json, pathlib, sys, hashlib
from multiprocessing import Pool
import numpy as np, pandas as pd
RUN, ER, OUTJ = (pathlib.Path(a).resolve() for a in sys.argv[1:4])
sys.path.insert(0, str(ER / "code")); import p11_common as pc
sys.path.insert(0, str(RUN / "e_confirm_scripts")); import g1_pilot_metrics as gp
W, S, TILE = 240, 60, 60
KEYS = {"INC": "FINAL|OEWK|LMP|TOP25|MEAN", "FINP": "FINAL|OEWK|P|TOP25|MEAN", "B6P": "B6|OEWK|P|TOP25|MEAN",
        "B3P": "B3|OEWK|P|TOP25|MEAN", "B9P": "B9|OEWK|P|TOP25|MEAN"}
def mad0(v): return bool(np.median(np.abs(v - np.median(v))) == 0)
def one(a):
    b, f = a
    eu = gp.load(RUN / "VLM4TS" / "src" / "evaluation" / "evaluation_utils.py", "eu")
    p = pc.paths(RUN, b, f); x = pd.read_csv(p["data"] / f"{f}.csv")["value"].to_numpy(float); T = len(x); n = pc.nwin(T)
    r = dict(benchmark=b, series=f, T=T, n=n, tiles=T // TILE, tail=T % TILE, ok=True, err="")
    try:
        s = np.load(ER / "run1" / "scores" / b / f"{f}.npz"); L = (n - 1) * S + W
        for k, key in KEYS.items():
            v = np.asarray(s[key], float); assert v.shape[0] == L, (k, v.shape, L)
            al = eu.align_anomaly_vector(v, T, W, S, n); assert al.shape[0] == T and np.isfinite(al).all(), k
            r[f"mad0_{k}"] = mad0(al)
        t = np.asarray(np.load(ER / "pxd1_scores" / b / f"{f}.npz")["T60_PONLY"], float)
        assert t.shape[0] == T and np.isfinite(t).all(), ("T60", t.shape); r["mad0_T60"] = mad0(t)
        kind, G, ds = pc.BENCH[b]
        q = (RUN / "e_confirm" / "out" / "baselines" / G / f"{f}.npz") if kind == "ec" else (RUN / "e_expand" / "out" / "baselines" / "P" / f"{f}.npz")
        raw = np.abs(np.diff(x, prepend=x[0])); r["diff_saved"] = q.exists()
        if q.exists():
            dv = np.asarray(np.load(q)["DIFF"], float); r["diff_len_ok"] = dv.shape[0] == T
            r["diff_maxabs_vs_raw"] = float(np.max(np.abs(dv - raw))) if dv.shape[0] == T else None
            r["diff_spearman_raw"] = float(pd.Series(dv).corr(pd.Series(raw), method="spearman")) if dv.shape[0] == T else None
        r["mad0_DIFFraw"] = mad0(raw)
    except Exception as e:
        r["ok"] = False; r["err"] = repr(e)[:300]
    return r
if __name__ == "__main__":
    M = pd.read_csv(ER / "code" / "p11_series_manifest.csv"); sp = pd.read_csv(ER / "code" / "eread_split.csv")
    jobs = [(x.benchmark, x.series) for x in M.itertuples()]
    with Pool(16) as P: rows = P.map(one, jobs, chunksize=4)
    D = pd.DataFrame(rows).merge(sp, on=["benchmark", "series"], how="left")
    D.to_csv(OUTJ.with_suffix(".csv"), index=False)
    summ = dict(n=len(D), ok=int(D.ok.sum()), errors=D.loc[~D.ok, ["benchmark", "series", "err"]].values.tolist()[:10],
                split=D.split.value_counts(dropna=False).to_dict(), tiles_total=int(D.tiles.sum()),
                mad0={c: int(D[c].fillna(False).sum()) for c in D.columns if c.startswith("mad0_")},
                diff_saved=int(D.diff_saved.sum()), diff_len_ok=int(D.get("diff_len_ok", pd.Series(dtype=bool)).fillna(False).sum()),
                diff_maxabs_vs_raw_max=float(D.diff_maxabs_vs_raw.max()) if "diff_maxabs_vs_raw" in D else None,
                diff_spearman_min=float(D.diff_spearman_raw.min()) if "diff_spearman_raw" in D else None,
                per_bench=D.groupby("benchmark").agg(n=("series", "size"), tiles=("tiles", "sum"), Tmin=("T", "min"), Tmax=("T", "max")).reset_index().values.tolist())
    json.dump(summ, open(OUTJ, "w"), indent=1, default=str); print(json.dumps(summ, default=str)[:3000])
