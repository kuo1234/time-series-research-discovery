"""E-CONFIRM CPU baselines (E_CONFIRM_PROTOCOL.md section 3): DIFF, MP, SubPCA, POLY on per-series MinMax-scaled
values, TSB-AD 1.5 wrappers with Optimal_Uni_algo_HP_dict values. No tuning. An exception is recorded as FAILED.
Usage: python ec_baselines.py <RUN> <OUT> <group>   -> OUT/baselines/<group>/<f>.npz + OUT/baselines_<group>.json
"""
import json, pathlib, sys, time, traceback
from multiprocessing import Pool
import numpy as np, pandas as pd

HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import ec_sets

RUN = pathlib.Path(sys.argv[1]).resolve(); OUT = pathlib.Path(sys.argv[2]).resolve(); G = sys.argv[3]
METHODS = ["DIFF", "MP", "SubPCA", "POLY"]

def run_one(args):
    ds, f = args
    from sklearn.preprocessing import MinMaxScaler
    from TSB_AD.model_wrapper import run_Unsupervise_AD
    from TSB_AD.HP_list import Optimal_Uni_algo_HP_dict as HP
    x = pd.read_csv(ec_sets.data_dir(RUN, G) / f"{f}.csv")["value"].to_numpy(float)
    T = len(x); xs = MinMaxScaler().fit_transform(x.reshape(-1, 1))
    res, info = {}, {"series": f, "dataset": ds, "T": T}
    for m in METHODS:
        t0 = time.time()
        try:
            if m == "DIFF":
                s = np.concatenate([[0.0], np.abs(np.diff(xs[:, 0]))])
            else:
                name = {"MP": "MatrixProfile", "SubPCA": "Sub_PCA", "POLY": "POLY"}[m]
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
    mem = ec_sets.members(RUN, G); t0 = time.time()
    with Pool(16) as p:
        infos = p.map(run_one, mem, chunksize=1)
    fails = {m: [i["series"] for i in infos if i[m]["status"] != "OK"] for m in METHODS}
    summ = {"group": G, "n": len(mem), "wall_s": round(time.time() - t0, 1), "failed": fails, "series": infos}
    (OUT / f"baselines_{G}.json").write_text(json.dumps(summ, indent=1))
    print("BASELINES", G, json.dumps({"n": len(mem), "wall_s": summ["wall_s"], "failed": {m: len(v) for m, v in fails.items()}}))
