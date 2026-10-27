"""E-EXPAND CPU baselines (E_EXPAND_PROTOCOL.md section 3). Frozen hyper-parameters, no label access.
Input: per-series MinMax-scaled value (as TSB-AD main.py), except ARIMA which follows Orion's MinMax(-1,1).
  DIFF    |x_t - x_{t-1}|, first point 0
  ROLLMAD |x - centred rolling median(w)|, w = max(8, find_length_rank(x,1))
  STL     |STL(period=find_length, robust=True).resid| if 2 <= period <= T//2, else |linear-detrended x|
  MP / POLY / SubPCA / IForest   TSB-AD 1.5 wrappers with Optimal_Uni_algo_HP_dict values
  ARIMA   Orion arima.json structure (rolling window 250, AR(1) with linear trend 't', 1-step) fitted by conditional
          least squares per window (closed form) instead of statsmodels MLE -- declared approximation; |x - x_hat|
An exception is recorded as FAILED for that method x series (no rerun, no parameter change).
Usage: python ex_baselines.py <RUN> <OUT> <group>
"""
import json, os, pathlib, sys, time, traceback
os.environ.setdefault("NUMBA_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
from multiprocessing import Pool
import numpy as np, pandas as pd

HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import ex_sets

RUN = pathlib.Path(sys.argv[1]).resolve(); OUT = pathlib.Path(sys.argv[2]).resolve(); G = sys.argv[3]
METHODS = ["DIFF", "ROLLMAD", "STL", "MP", "POLY", "SubPCA", "IForest", "ARIMA"]
ARW = 250

def arima_ols(x):
    """AR(1) + linear trend (no intercept) per rolling window of ARW values, conditional LS, 1-step forecast."""
    lo, hi = x.min(), x.max(); x = 2 * (x - lo) / (hi - lo) - 1 if hi > lo else np.zeros_like(x)
    T = len(x); j = np.arange(1, T, dtype=float); y = x[1:]; z = x[:-1]          # pair index j (absolute), y=x[j], z=x[j-1]
    def cs(a):
        return np.concatenate([[0.0], np.cumsum(a)])
    C_z, C_zz, C_y, C_zy, C_jz, C_jy = cs(z), cs(z * z), cs(y), cs(z * y), cs(j * z), cs(j * y)
    i = np.arange(ARW, T); s = i - ARW                                           # window x[s:i], pairs j = s+1..i-1
    a0, a1 = s, i - 1                                                            # pair-array rows (j-1) from s to i-2
    def win(C):
        return C[a1] - C[a0]
    Sz, Szz, Sy, Szy, Sjz, Sjy = (win(C) for C in (C_z, C_zz, C_y, C_zy, C_jz, C_jy))
    k = np.arange(1, ARW, dtype=float); Stt = float((k * k).sum())
    Stz = Sjz - s * Sz; Sty = Sjy - s * Sy
    det = Stt * Szz - Stz ** 2; det = np.where(np.abs(det) < 1e-12, np.nan, det)
    a = (Szz * Sty - Stz * Szy) / det; phi = (Stt * Szy - Stz * Sty) / det
    yhat = a * ARW + phi * x[i - 1]
    yhat = np.where(np.isfinite(yhat), yhat, x[i - 1])
    sc = np.empty(T); sc[ARW:] = np.abs(x[ARW:] - yhat); sc[:ARW] = sc[ARW]
    return sc

def run_one(args):
    ds, f = args
    from sklearn.preprocessing import MinMaxScaler
    from TSB_AD.model_wrapper import run_Unsupervise_AD
    from TSB_AD.HP_list import Optimal_Uni_algo_HP_dict as HP
    from TSB_AD.utils.slidingWindows import find_length_rank
    x = pd.read_csv(ex_sets.data_dir(RUN, G) / f"{f}.csv")["value"].to_numpy(float)
    T = len(x); xs = MinMaxScaler().fit_transform(x.reshape(-1, 1)); v = xs[:, 0]
    per = int(find_length_rank(xs, rank=1)); res, info = {}, {"series": f, "dataset": ds, "T": T, "period": per}
    for m in METHODS:
        t0 = time.time()
        try:
            if m == "DIFF":
                s = np.concatenate([[0.0], np.abs(np.diff(v))])
            elif m == "ROLLMAD":
                w = max(8, per); s = np.abs(v - pd.Series(v).rolling(w, center=True, min_periods=1).median().to_numpy())
            elif m == "STL":
                if 2 <= per <= T // 2:
                    from statsmodels.tsa.seasonal import STL
                    s = np.abs(np.asarray(STL(v, period=per, robust=True).fit().resid))
                else:
                    from scipy.signal import detrend
                    s = np.abs(detrend(v))
            elif m == "ARIMA":
                s = arima_ols(x)
            else:
                name = {"MP": "MatrixProfile", "SubPCA": "Sub_PCA", "POLY": "POLY", "IForest": "IForest"}[m]
                s = run_Unsupervise_AD(name, xs, **HP[name])
                if isinstance(s, str):
                    raise RuntimeError(s)
                s = np.asarray(s, float).ravel()
            if s.shape[0] != T or not np.all(np.isfinite(s)):
                raise RuntimeError(f"bad output shape {s.shape} finite {np.isfinite(s).mean()}")
            res[m] = s; info[m] = {"status": "OK", "s": round(time.time() - t0, 2)}
        except Exception as e:
            info[m] = {"status": "FAILED", "error": repr(e)[:300], "tb": traceback.format_exc()[-600:]}
    np.savez(OUT / "baselines" / G / f"{f}.npz", **res)
    return info

if __name__ == "__main__":
    (OUT / "baselines" / G).mkdir(parents=True, exist_ok=True)
    mem = sorted(ex_sets.members(RUN, G), key=lambda m: -len(open(ex_sets.data_dir(RUN, G) / f"{m[1]}.csv").readlines()))
    t0 = time.time()
    with Pool(16) as p:
        infos = p.map(run_one, mem, chunksize=1)
    fails = {m: [i["series"] for i in infos if i[m]["status"] != "OK"] for m in METHODS}
    summ = {"group": G, "n": len(mem), "wall_s": round(time.time() - t0, 1), "failed": fails, "series": infos}
    (OUT / f"baselines_{G}.json").write_text(json.dumps(summ, indent=1))
    print("BASELINES", G, json.dumps({"n": len(mem), "wall_s": summ["wall_s"], "failed": {m: len(v) for m, v in fails.items()}}))
