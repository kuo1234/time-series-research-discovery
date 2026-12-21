"""Blind predictions for one registered batch from frozen weights (RUN.md G2).

python nf_predict.py BATCH [--workers 16]
Reads $NF_WORK/pred/<batch>/{manifest.csv, local/, layers/} written by nf_layers.py
(--mode formal), the frozen registry and NF_QUIET calibration. Writes
fusion/<model>/<seed>/<key>.npz and predictions/{alarms,quiet}.csv.gz, plus the frozen
tri-v2 FULL intermediates predictions/v2_<file>.csv.gz (arms V2, V2_PICK, V2_QUIET95).
CPU, FP32, batch 1, single thread, eval mode. Never constructs truth.
"""
import argparse
import json
import os
from multiprocessing import Pool
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = "1"

import numpy as np
import pandas as pd

import data
import infer
import legacy
import nf
import nf_v2
import registry

NAN = float("nan")

_M = None


def _init(reg_rows):
    global _M
    infer.setup()
    _M = {}
    for r in reg_rows:
        static = json.loads(r["static"]) if r["static"] else None
        _M[r["model"], int(r["seed"])] = (infer.load(r["model"], registry.weights_path(r), static),
                                         r["weights_sha256"])


def strength(H, segs):
    if not segs:
        return float("-inf")
    z = nf.Z(H)
    return float(max(z[a:b].max() for a, b, _ in segs))


def v2_rows(batch, key, T, pts29):
    """Frozen tri-v2 FULL / PICK / QUIET95_FULL alarm rows, the V2 NF_QUIET strength and
    the FULL-related intermediates. Used by prediction and by the sealed-batch verifier."""
    if any(x.shape != (T,) for x in pts29.values()):
        raise ValueError("length")
    res, v2 = nf_v2.run(pts29, T)
    rows, quiet = [], []
    for direction in nf.DIRECTIONS:
        for arm, meth in nf_v2.ARMS.items():
            for alpha in nf.ALPHAS:
                for i, (a, b, p, _, _) in enumerate(v2.get((meth, direction, alpha), [])):
                    rows.append((batch, key, arm, "NA", "NA", direction, alpha, i, a, b, p, NAN))
        for i, (a, b, p, _, _) in enumerate(v2.get(("QUIET95_FULL", direction, 0.1), [])):
            rows.append((batch, key, nf_v2.QUIET_ARM, "NA", "NA", direction, 0.1, i, a, b, p, NAN))
        segs = v2.get(("FULL", direction, 0.1), [])
        quiet.append((batch, key, "V2", "NA", direction, nf_v2.nf_strength(pts29, direction, segs), len(segs)))
    return rows, quiet, nf_v2.detail(res, batch, key)


def predict_one(args):
    batch, key, T, root, reg_keys, cal = args
    root = Path(root)
    pts29 = nf_v2.points29(root / "local" / f"{key}.npz")
    pts = {k: pts29[k] for k in nf.CHANNELS}
    blocks = None
    if (root / "layers" / f"{key}.npz").exists():
        with np.load(root / "layers" / f"{key}.npz", allow_pickle=False) as f:
            blocks = {b: f[b] for b in f.files}
    rows, quiet, fus = [], [], []
    for direction in nf.DIRECTIONS:
        for arm, (H, loc) in nf.free_scores(pts, direction).items():
            res = nf.alarms_from(H, loc)
            for alpha, (thr, segs) in res.items():
                for i, (a, b, p) in enumerate(segs):
                    rows.append((batch, key, arm, "NA", "NA", direction, alpha, i, a, b, p, thr))
            if arm in ("N0", "N1"):
                segs = res[0.1][1]
                quiet.append((batch, key, arm, "NA", direction, strength(H, segs), len(segs)))
    vr, vq, vd = v2_rows(batch, key, T, pts29)
    rows += vr
    quiet += vq
    for model, seed in reg_keys:
        m, wsha = _M[model, seed]
        if model.startswith("N7"):
            if blocks is None or set(blocks) != set(nf.BLOCKS):
                fus.append((model, seed, "MISSING_LAYERS"))
                continue
            x = data.model_input(model, blocks=blocks)
        else:
            x = data.model_input("N4" if model == "N4_static" else model, core=pts)
        d, p, extra = infer.run(m, x)
        out = root / "fusion" / model / str(seed)
        out.mkdir(parents=True, exist_ok=True)
        np.savez(out / f"{key}.npz", d=d, p=p, **extra)
        fus.append((model, seed, nf.digest(out / f"{key}.npz")))
        for direction in nf.DIRECTIONS:
            res = nf.learned_alarms(d, p, direction)
            for alpha, (thr, segs) in res.items():
                for i, (a, b, pk) in enumerate(segs):
                    rows.append((batch, key, model, seed, wsha, direction, alpha, i, a, b, pk, thr))
            H = nf.smooth(np.asarray(d, dtype=np.float64), direction)
            segs = res[0.1][1]
            quiet.append((batch, key, model, seed, direction, strength(H, segs), len(segs)))
    return rows, quiet, (key, fus), vd


ALARM_COLS = ["batch", "key", "method", "model_seed", "weights_sha256", "direction", "alpha", "mask_id",
              "start", "end", "peak", "threshold"]
QUIET_COLS = ["batch", "key", "method", "model_seed", "direction", "strength", "segments"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("batch")
    ap.add_argument("--root", type=Path)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    root = a.root or legacy.work() / "pred" / a.batch
    if (root / "seal.json").exists():
        raise FileExistsError("sealed")
    if a.batch in nf.TEST and not (legacy.work() / "registration" / "registration.json").exists():
        raise PermissionError("formal TEST batch before registration (RUN.md G1)")
    reg = registry.load()
    man = pd.read_csv(root / "manifest.csv", dtype={"key": str, "pair": str, "group": str}, keep_default_na=False)
    keys = [(r["model"], int(r["seed"])) for r in reg]
    jobs = [(a.batch, k, int(T), str(root), keys, None) for k, T in zip(man.key, man["T"])]
    rows, quiet, fus = [], [], []
    v2d = {name: [] for name in nf_v2.DETAIL}
    t0 = nf.utc()
    with Pool(a.workers, initializer=_init, initargs=(reg,)) as pool:
        for r, q, f, vd in pool.imap(predict_one, jobs, chunksize=2):
            rows += r
            quiet += q
            fus.append(f)
            for name, v in vd.items():
                v2d[name] += v
    (root / "predictions").mkdir(exist_ok=True)
    for name, v in v2d.items():
        nf.write_csv(pd.DataFrame(v, columns=nf_v2.detail_columns(name)), root / "predictions" / f"v2_{name}.csv.gz")
    al = pd.DataFrame(rows, columns=ALARM_COLS)
    qd = pd.DataFrame(quiet, columns=QUIET_COLS)
    # NF_QUIET: keep the alpha=0.1 output iff strength > frozen c (rho=0.05 primary)
    cal = registry.calibration()
    qd["model_seed"] = qd.model_seed.astype(str)
    qd = qd.merge(cal, on=["method", "model_seed", "direction"], how="left", validate="many_to_many")
    qd["retain"] = np.where(qd.c.isna(), "NA", (qd.strength > qd.c).astype(int).astype(str))
    nf.write_csv(al, root / "predictions" / "alarms.csv.gz")
    nf.write_csv(qd, root / "predictions" / "quiet.csv.gz")
    fz = pd.DataFrame([(k, m, s, h) for k, f in fus for m, s, h in f],
                      columns=["key", "model", "model_seed", "npz_sha256"])
    nf.write_csv(fz, root / "predictions" / "fusion_index.csv.gz")
    missing = int((fz.npz_sha256 == "MISSING_LAYERS").sum())
    info = dict(batch=a.batch, start_utc=t0, end_utc=nf.utc(), series=len(man), models=len(keys),
                alarms=len(al), missing_layers=missing, registry_sha256=registry.sha(),
                calibration_sha256=registry.calibration_sha(), v2_impl_sha=nf_v2.V2_SHA, v2_files=nf_v2.files())
    nf.atomic(root / "predictions" / "predict.json", json.dumps(info, indent=1, sort_keys=True).encode())
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    main()
