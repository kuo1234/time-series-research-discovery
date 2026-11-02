"""P1 raw-value comparators (label-free, CPU): MP_k1 / MP_k3 = STUMPY stump (m=60, default exclusion zone, k=3) 1st / 3rd
nearest-neighbour z-normalised distance, centred padding to length T; DIFF = |first difference| (first point 0).
Usage: python p1_raw.py <E> <OUT>"""
import sys, json, pathlib, hashlib, numpy as np, pandas as pd
from multiprocessing import Pool
E = pathlib.Path(sys.argv[1]); OUT = pathlib.Path(sys.argv[2]); M = 60
def one(job):
    ds, f = job
    import stumpy
    x = pd.read_csv(E / "data" / "raw" / f"{f}.csv")["value"].to_numpy(float); T = len(x)
    mp = stumpy.stump(x, M, k=3); d = np.asarray(mp[:, :3], float)
    pad = lambda s: np.concatenate([np.full((M - 1) // 2, s[0]), s, np.full(T - len(s) - (M - 1) // 2, s[-1])])
    r = {"MP_k1": pad(d[:, 0]), "MP_k3": pad(d[:, 2]), "DIFF": np.concatenate([[0.0], np.abs(np.diff(x))])}
    assert all(len(v) == T and np.all(np.isfinite(v)) for v in r.values())
    (OUT / "raw" / ds).mkdir(parents=True, exist_ok=True); p = OUT / "raw" / ds / f"{f}.npz"; np.savez(p, **r)
    return str(p.relative_to(OUT)), hashlib.sha256(p.read_bytes()).hexdigest()
if __name__ == "__main__":
    jobs = json.loads((E / "jobs.json").read_text())
    with Pool(16) as p: man = dict(p.map(one, jobs, chunksize=4))
    (OUT / "raw_manifest.json").write_text(json.dumps(man, indent=0)); print("RAW_DONE", len(man))
