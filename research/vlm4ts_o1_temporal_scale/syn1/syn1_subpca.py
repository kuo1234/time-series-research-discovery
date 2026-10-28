"""SYN-1 SubPCA (CPU): TSB-AD 1.5 Sub_PCA with Optimal_Uni_algo_HP_dict, MinMax-scaled input -- same call as
e_enc/ex_baselines.py. Run on every test series and every CLEAN background. Usage: python syn1_subpca.py <SYN_ROOT> <OUT>"""
import ast, json, os, pathlib, sys, time
os.environ.setdefault("NUMBA_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
from multiprocessing import Pool
import numpy as np, pandas as pd
SYN = pathlib.Path(sys.argv[1]).resolve(); OUT = pathlib.Path(sys.argv[2]).resolve(); RAW = SYN / "data" / "raw"

def one(f):
    from sklearn.preprocessing import MinMaxScaler
    from TSB_AD.model_wrapper import run_Unsupervise_AD
    from TSB_AD.HP_list import Optimal_Uni_algo_HP_dict as HP
    x = pd.read_csv(RAW / f"{f}.csv")["value"].to_numpy(float); xs = MinMaxScaler().fit_transform(x.reshape(-1, 1))
    s = np.asarray(run_Unsupervise_AD("Sub_PCA", xs, **HP["Sub_PCA"]), float).ravel()
    ok = s.shape[0] == len(x) and np.all(np.isfinite(s))
    if ok: np.save(OUT / "subpca" / f"{f}.npy", s)
    return f, bool(ok)

if __name__ == "__main__":
    (OUT / "subpca").mkdir(parents=True, exist_ok=True); t0 = time.time()
    m = pd.read_csv(RAW / "datasets_multivariate.csv", header=None, names=["d", "files"])
    fs = [f for r in m.itertuples() for f in ast.literal_eval(r.files) if not f.endswith("_MEM")]
    with Pool(16) as p: res = p.map(one, fs, chunksize=4)
    bad = [f for f, ok in res if not ok]
    (OUT / "subpca_SYN.json").write_text(json.dumps({"n": len(fs), "failed": bad, "wall_s": round(time.time() - t0, 1)}, indent=1))
    print("SUBPCA", len(fs), "failed", len(bad)); sys.exit(0 if not bad else 7)
