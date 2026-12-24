"""U350 official-metric worker for vlm_parallel_v1: one claimed (key, setting) at a time.

Adapted copy of the CLIP line's tsb_worker_ctx.py (the original is untouched): settings are the rows of
bundles/U350/settings.csv ((method, direction) of the released continuous arms: N0, R, R_down, R_up, R_vit,
R_perm, or N0 only when only P is released); scorer = tsb_score_vlm.
Run locally with --procs N [--tasks R|P|R,P]. The process pool owns each part once.
Output: OUT/parts/<key>__<idx>.csv.gz with the 33 rows of tsb_score_vlm.score_series (rank + oracle =
get_metrics(H, y, slidingWindow=w, pred=None, version="opt", thre=250); fixed = get_metrics_pred on each
sealed alpha mask). Errors go to OUT/parts/<key>__<idx>.err.
"""
import argparse
import json
import os
import platform
import sys
import time
import traceback
import warnings

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import multiprocessing as mp
from pathlib import Path

import numpy as np
import pandas as pd

ALPHAS = ("0.1", "0.01", "0.001")
ASTR = {float(a): a for a in ALPHAS}
COLS = ["scope", "key", "method", "direction", "w", "mode", "alpha", "metric", "value", "status",
        "constant_curve", "n_predicted", "empty_alarm", "host", "warnings", "seconds"]


def settings(bdir):
    s = pd.read_csv(bdir / "settings.csv", dtype=str, keep_default_na=False)
    return [(r.method, r.direction) for r in s.itertuples()]


def score_one(bdir, key, idx, host):
    from tsb_score_vlm import SPEC, score_series
    method, d = settings(bdir)[idx]
    tag = f"{method}__{d}"
    t0 = time.time()
    err = None
    with np.load(bdir / f"{key}.npz", allow_pickle=False) as z:
        y = z["y"]
        w = int(z["w"])
        T = len(y)
        H = np.asarray(z[f"H__{tag}"], dtype=np.float64)
        masks, npred = {}, {}
        for a in ALPHAS:
            m = np.zeros(T, dtype=np.int64)
            for s0, s1, _ in z[f"S__{tag}__{a}"]:
                m[s0:s1] = 1
            masks[float(a)] = m
            npred[a] = int(m.sum())
    const = str(bool((H == H[0]).all()))
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out = score_series(method, y, w, H, masks)
    except Exception:
        err = f"{tag}\n{traceback.format_exc()}"
        out = [dict(mode=mo, metric=me, alpha=al, value=None, status="ERROR")
               for mo, alphas in (("rank", (None,)), ("oracle", (None,)), ("fixed", tuple(float(a) for a in ALPHAS)))
               for al in alphas for me in SPEC[mo]]
    if len(out) != 33:
        raise ValueError(f"{key} {tag}: expected 33 rows, got {len(out)}")
    sec = round(time.time() - t0, 3)
    rows = []
    for r in out:
        a = "" if r["alpha"] is None else ASTR[r["alpha"]]
        rows.append(["U350", key, method, d, w, r["mode"], a, r["metric"],
                     "" if r["value"] is None else repr(float(r["value"])), r["status"], const,
                     npred[a] if a else "", str(npred[a] == 0) if a else "", host, "|".join(sorted({w.category.__name__ for w in caught})), sec])
    return rows, err, sec


def run_one(a, key, idx):
    rows, err, sec = score_one(Path(a.bundles), key, idx, a.host)
    od = Path(a.out) / "parts"
    od.mkdir(parents=True, exist_ok=True)
    name = f"{key}__{idx:02d}"
    tmp = od / f".{name}.{os.getpid()}.tmp"
    pd.DataFrame(rows, columns=COLS).to_csv(tmp, index=False, compression="gzip")
    final = od / f"{name}.csv.gz"
    os.replace(tmp, final)
    if err:
        (od / f"{name}.err").write_text(err)
    return dict(key=key, idx=idx, seconds=sec, error=bool(err))


def score_job(job):
    import veval_u as eu
    paths = eu.paths()
    return run_one(argparse.Namespace(bundles=paths["B"],out=paths["S"],host="orig"), *job)


def main():
    if not __debug__:
        raise RuntimeError("run without -O")
    import veval_u as eu
    import claim_vlm
    import scipy, sklearn
    ap=argparse.ArgumentParser()
    ap.add_argument("--tasks",choices=("R","P","R,P"))
    ap.add_argument("--procs",type=int,default=8)
    a=ap.parse_args()
    os.umask(0o077)
    eu.ev.stage_tasks("U",a.tasks)
    p=eu.verify_ready()
    out=p["S"]
    out.mkdir(parents=True,exist_ok=True)
    if (out/"DONE").exists():
        raise ValueError("scores already merged")
    env=dict(host="orig",machine=platform.machine(),python=sys.version.split()[0],numpy=np.__version__,
             pandas=pd.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,procs=a.procs,
             start_utc=eu.ev.utc())
    eu.ev.dump_json(env,out/"env_orig.json")
    jobs=list(claim_vlm.pending(p))
    with (out/"worker_orig.jsonl").open("a") as log, mp.get_context("fork").Pool(a.procs) as pool:
        for rec in pool.imap_unordered(score_job,jobs):
            print(json.dumps(dict(rec,utc=eu.ev.utc())),file=log,flush=True)
    print("LOCAL_PARTS",len(jobs),eu.ev.utc(),flush=True)


if __name__ == "__main__":
    main()
