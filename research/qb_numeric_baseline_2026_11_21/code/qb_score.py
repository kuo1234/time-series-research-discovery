"""Q-B score stage (label-free; opens NO labels; touches NO HOLD series; 0 CLIP).
Writes OUT/scores/<bench>/<series>.npz with Line A arms (stitched, pre-align, length 240+(n-1)*60), RAW_APk3_ovl
(stitched, pre-align) and Line B arms (length T), plus OUT/score_timing.csv and OUT/gate.json.
Usage: python qb_score.py <RUN> <OUT> <series_manifest.csv> <eread_split.csv> <FULL|SMOKE>"""
import json, os, pathlib, sys, time
os.environ.setdefault("NUMBA_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
from multiprocessing import get_context
import numpy as np, pandas as pd
RUN, OUT, MANCSV, SPLITCSV = (pathlib.Path(a).resolve() for a in sys.argv[1:5]); MODE = sys.argv[5]
HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import p11_common as pc, qb_common as q
NY = ["NAB_Art", "NAB_AdEx", "NAB_AWS", "NAB_Traffic", "NAB_Tweets", "MSL", "SMAP"]


def one(args):
    b, f = args
    import torch; torch.set_num_threads(1)
    x = pd.read_csv(pc.paths(RUN, b, f)["data"] / f"{f}.csv")["value"].to_numpy(float); T = len(x); n = q.nwin(T)
    xt = q.upstream_standardise(x); xs = q.minmax(x); vec, tm = {}, dict(benchmark=b, series=f, T=T, n_win=n)
    for m in q.MS:
        for z in q.NORMS:
            t0 = time.time(); v, au = q.lineA(xt, m, z); tm[f"A{m}_{z}"] = time.time() - t0
            assert au["min_nonoverlap_gap"] >= 0 and v.shape == (q.W + (n - 1) * q.S,) and np.isfinite(v).all(), (b, f, m, z)
            vec[f"A{m}_{z}"] = v
            t0 = time.time(); u = q.lineB(xs, m, z); tm[f"B{m}_{z}"] = time.time() - t0
            assert u.shape == (T,) and np.isfinite(u).all(), (b, f, m, z); vec[f"B{m}_{z}"] = u
    t0 = time.time(); v = q.raw_apk3_ovl(xt); tm["RAW_APk3_ovl"] = time.time() - t0
    assert v.shape == (q.W + (n - 1) * q.S,) and np.isfinite(v).all(); vec["RAW_APk3_ovl"] = v
    (OUT / "scores" / b).mkdir(parents=True, exist_ok=True); np.savez(OUT / "scores" / b / f"{f}.npz", **vec)
    return tm


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    M = pd.read_csv(MANCSV).merge(pd.read_csv(SPLITCSV), on=["benchmark", "series"])
    M = M[(M.split == "DEV") & M.benchmark.isin(NY)]
    jobs = [(r.benchmark, r.series) for r in M.itertuples()]
    if MODE == "SMOKE":
        jobs = [j for j in jobs if j[0] in ("NAB_Art", "NAB_AdEx")][:3]
    t0 = time.time()
    with get_context("spawn").Pool(16) as p:
        tms = p.map(one, jobs, chunksize=1)
    pd.DataFrame(tms).to_csv(OUT / "score_timing.csv", index=False)
    g = {"status": "DONE", "smoke": MODE == "SMOKE", "series": len(jobs), "wall_s": round(time.time() - t0, 1),
         "qb_common_sha256": pc.sha(HERE / "qb_common.py"), "runner_sha256": pc.sha(__file__)}
    json.dump(g, open(OUT / "gate.json", "w"), indent=1); print("QB_SCORE_DONE", json.dumps(g))


if __name__ == "__main__":
    main()
