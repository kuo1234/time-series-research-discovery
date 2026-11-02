"""P3 numeric comparators (label-free, CPU), identical recipe to e_expand/ex_baselines.py: per-series MinMax, TSB-AD 1.5
wrappers with Optimal_Uni_algo_HP_dict. DIFF, MP (MatrixProfile; pre-declared strongest for UCR), POLY (strongest for WSD).
A failure is recorded (no rerun, no parameter change). Usage: python p3_baselines.py <E> <OUT>"""
import os, sys, json, time, pathlib, hashlib, traceback
os.environ.setdefault("NUMBA_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
from multiprocessing import Pool
import numpy as np, pandas as pd
E = pathlib.Path(sys.argv[1]); OUT = pathlib.Path(sys.argv[2])

def one(job):
    ds, f = job
    from sklearn.preprocessing import MinMaxScaler
    from TSB_AD.model_wrapper import run_Unsupervise_AD
    from TSB_AD.HP_list import Optimal_Uni_algo_HP_dict as HP
    x = pd.read_csv(E / "data" / "raw" / f"{f}.csv")["value"].to_numpy(float); T = len(x)
    xs = MinMaxScaler().fit_transform(x.reshape(-1, 1)); v = xs[:, 0]
    res, info = {}, {"series": f, "T": T}
    for m in ("DIFF", "MP", "POLY"):
        t0 = time.time()
        try:
            if m == "DIFF":
                s = np.concatenate([[0.0], np.abs(np.diff(v))])
            else:
                name = {"MP": "MatrixProfile", "POLY": "POLY"}[m]; s = run_Unsupervise_AD(name, xs, **HP[name])
                if isinstance(s, str):
                    raise RuntimeError(s)
                s = np.asarray(s, float).ravel()
            if s.shape[0] != T or not np.all(np.isfinite(s)):
                raise RuntimeError(f"bad output {s.shape}")
            res[m] = s; info[m] = {"status": "OK", "s": round(time.time() - t0, 2)}
        except Exception as e:
            info[m] = {"status": "FAILED", "error": repr(e)[:300], "tb": traceback.format_exc()[-400:]}
    (OUT / "baselines" / ds).mkdir(parents=True, exist_ok=True); p = OUT / "baselines" / ds / f"{f}.npz"; np.savez(p, **res)
    info["sha256"] = hashlib.sha256(p.read_bytes()).hexdigest(); return info

if __name__ == "__main__":
    jobs = sorted(json.loads((E / "jobs.json").read_text()), key=lambda j: -os.path.getsize(E / "data" / "raw" / f"{j[1]}.csv"))
    t0 = time.time()
    with Pool(16) as p:
        infos = p.map(one, jobs, chunksize=1)
    fails = {m: [i["series"] for i in infos if i[m]["status"] != "OK"] for m in ("DIFF", "MP", "POLY")}
    (OUT / "baselines.json").write_text(json.dumps({"n": len(jobs), "wall_s": round(time.time() - t0, 1), "failed": fails, "series": infos}, indent=1))
    print("BASELINES", len(jobs), {m: len(v) for m, v in fails.items()})
