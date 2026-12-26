"""U350 official-metric worker for clip_context_v1: one claimed (key, setting) at a time.

Adapted copy of the previous round's tsb_worker_u.py (the original is untouched): settings are
(method, direction) for N0, ctx_center, ctx_flank, ctx_swap (all with curves); scorer = tsb_score_ctx.
Claim loop: tsb_worker_ctx.py --host H --procs N --bundles DIR --out DIR --claim "CMD" [--push "SSH:DIR"]
Direct:     tsb_worker_ctx.py --host H --bundles DIR --out DIR --tasks KEY:IDX [...]
Output: OUT/parts/<key>__<idx>.csv.gz with the 33 rows of tsb_score_ctx.score_series (rank + oracle =
get_metrics(H, y, slidingWindow=w, pred=None, version="opt", thre=250); fixed = get_metrics_pred on each
sealed alpha mask). Errors go to OUT/parts/<key>__<idx>.err.
"""
import argparse
import json
import os
import platform
import shlex
import subprocess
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
        "constant_curve", "n_predicted", "empty_alarm", "host", "seconds"]


def settings(bdir):
    s = pd.read_csv(bdir / "settings.csv", dtype=str, keep_default_na=False)
    return [(r.method, r.direction) for r in s.itertuples()]


def score_one(bdir, key, idx, host):
    from tsb_score_ctx import SPEC, score_series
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
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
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
                     npred[a] if a else "", str(npred[a] == 0) if a else "", host, sec])
    return rows, err, sec


def ssh_cmd(target):
    return ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", target]


def run_one(a, key, idx):
    rows, err, sec = score_one(Path(a.bundles), key, idx, a.host)
    od = Path(a.out) / "parts"
    od.mkdir(parents=True, exist_ok=True)
    name = f"{key}__{idx:02d}"
    tmp = od / f".{name}.{os.getpid()}.tmp"
    pd.DataFrame(rows, columns=COLS).to_csv(tmp, index=False, compression="gzip")
    final = od / f"{name}.csv.gz"
    os.replace(tmp, final)
    files = [final]
    if err:
        (od / f"{name}.err").write_text(err)
        files.append(od / f"{name}.err")
    if a.push:
        target, rdir = a.push.split(":", 1)
        for f in files:
            remote = f"{rdir}/parts"
            cmd = (f"mkdir -p {shlex.quote(remote)} && cat > {shlex.quote(remote)}/.{f.name}.tmp && "
                   f"mv {shlex.quote(remote)}/.{f.name}.tmp {shlex.quote(remote)}/{shlex.quote(f.name)}")
            for attempt in range(6):
                with f.open("rb") as fh:
                    if subprocess.run(ssh_cmd(target) + [cmd], stdin=fh).returncode == 0:
                        break
                time.sleep(10 * (attempt + 1))
            else:
                raise RuntimeError(f"push failed for {f.name}")
    return dict(key=key, idx=idx, seconds=sec, error=bool(err))


def loop(a, i):
    log = Path(a.out) / f"worker_{a.host}.jsonl"
    claim = shlex.split(a.claim) + [a.host]
    while True:
        r = subprocess.run(claim, capture_output=True, text=True)
        tok = r.stdout.split()
        if r.returncode != 0 or not tok:
            time.sleep(15)
            continue
        if tok == ["END"]:
            return
        if tok == ["WAIT"]:
            time.sleep(30)
            continue
        _, key, idx = tok
        try:
            rec = run_one(a, key, int(idx))
        except Exception:
            rec = dict(key=key, idx=int(idx), fatal=traceback.format_exc()[-2000:])
        rec.update(proc=i, utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        with log.open("a") as f:
            f.write(json.dumps(rec) + "\n")


def main():
    if not __debug__:
        raise RuntimeError("run without -O")
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", required=True)
    ap.add_argument("--bundles", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--claim")
    ap.add_argument("--push")
    ap.add_argument("--tasks", nargs="*")
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    import scipy
    import sklearn
    env = dict(host=a.host, machine=platform.machine(), python=sys.version.split()[0], numpy=np.__version__,
               pandas=pd.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__, procs=a.procs,
               start_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    (Path(a.out) / f"env_{a.host}.json").write_text(json.dumps(env, indent=1))
    if a.tasks:
        for t in a.tasks:
            k, i = t.split(":")
            print(json.dumps(run_one(a, k, int(i))), flush=True)
        return
    procs = [mp.get_context("fork").Process(target=loop, args=(a, i)) for i in range(a.procs)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    print("ALL_DONE", a.host, time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), flush=True)


if __name__ == "__main__":
    main()
