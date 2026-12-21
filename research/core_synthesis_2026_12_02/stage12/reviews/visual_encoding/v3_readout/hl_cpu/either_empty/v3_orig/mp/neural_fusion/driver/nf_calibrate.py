"""NF_QUIET calibration on S6 normal side only, after all checkpoints are frozen
(RUN.md C3 and the quiet section). CAL never sends gradients or selection signals.

python nf_calibrate.py [MODEL ...]   # default: every registered model + N0, N1, V2
V2 is the frozen tri-v2 FULL (nf_v2); its NF_QUIET strength is the maximum over the
final positive positions of max(Z(H_A), Z(H_X), Z(H_Y)) (RUN.md quiet 1).
"""
import argparse
import json
import os
from multiprocessing import Pool

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = "1"

import numpy as np
import pandas as pd

import data
import infer
import nf
import nf_v2
import registry

RHOS = (0.05, 0.01, 0.10)
_REG = None


def _init(rows):
    global _REG
    infer.setup()
    _REG = {}
    for r in rows:
        static = json.loads(r["static"]) if r["static"] else None
        _REG[r["model"], str(r["seed"])] = (infer.load(r["model"], registry.weights_path(r), static), r)


def strength(H, segs):
    if not segs:
        return float("-inf")
    z = nf.Z(H)
    return float(max(z[a:b].max() for a, b, _ in segs))


def one(args):
    key, pts, blocks = args
    core = {k: pts[k] for k in nf.CHANNELS}
    out = []
    _, v2 = nf_v2.run(pts, len(pts["A"]))
    for direction in nf.DIRECTIONS:
        sc = nf.free_scores(core, direction)
        for arm in ("N0", "N1"):
            H, loc = sc[arm]
            segs = nf.alarms_from(H, loc, (0.1,))[0.1][1]
            out.append((key, arm, "NA", direction, strength(H, segs)))
        out.append((key, "V2", "NA", direction, nf_v2.nf_strength(pts, direction, v2.get(("FULL", direction, 0.1), []))))
    for (model, seed), (m, r) in _REG.items():
        if model.startswith("N7"):
            if blocks is None:
                continue
            x = data.model_input(model, blocks=blocks)
        else:
            x = data.model_input("N4" if model == "N4_static" else model, core=core)
        d, p, _ = infer.run(m, x)
        for direction in nf.DIRECTIONS:
            H = nf.smooth(np.asarray(d, dtype=np.float64), direction)
            segs = nf.alarms_from(H, np.asarray(p, dtype=np.float64), (0.1,))[0.1][1]
            out.append((key, model, seed, direction, strength(H, segs)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    acc = data.Access("cal")
    rows = acc.keys(nf.ROLES["CAL"])
    keys = rows.key.tolist()
    assert len(keys) == 288 and (rows.side == "normal").all()
    pts = acc.points("S6", keys, names=nf_v2.detect().POINTS)
    reg = registry.load(a.models or None)
    need_layers = any(r["model"].startswith("N7") for r in reg)
    lay = acc.points("S6", keys, layers=True) if need_layers else {}
    jobs = [(k, pts[k], lay.get(k)) for k in keys]
    res = []
    with Pool(a.workers, initializer=_init, initargs=(reg,)) as pool:
        for r in pool.imap(one, jobs, chunksize=4):
            res += r
    st = pd.DataFrame(res, columns=["key", "method", "model_seed", "direction", "strength"])
    data_sha = nf.sha("\n".join(sorted(keys)).encode())
    wsha = {(r["model"], str(r["seed"])): r["weights_sha256"] for r in reg}
    cal = []
    for (method, seed, direction), g in st.groupby(["method", "model_seed", "direction"]):
        v = np.sort(g.strength.to_numpy())
        n = len(v)
        for rho in RHOS:
            k = nf.ceil_rank(n, rho)
            c = v[k - 1] if 1 <= k <= n else float("nan")
            ok = 1 <= k <= n and np.isfinite(c)
            cal.append(dict(rho=rho, method=method, model_seed=seed, direction=direction, n=n, k=k,
                            c=repr(float(c)) if ok else "NA", status="OK" if ok else "INSUFFICIENT",
                            no_alarm=int(np.isinf(v).sum()), cal_source="S6 normal side",
                            cal_keys_sha256=data_sha, split_sha256=acc.split_sha,
                            weights_sha256=wsha.get((method, seed), "NA")))
    cal = pd.DataFrame(cal)
    out = a.out or registry.cal_path()
    nf.write_csv(cal, out)
    nf.write_csv(st, str(out).replace(".csv", "_strengths.csv.gz"))
    nf.atomic(str(out).replace(".csv", "_access.json"),
              json.dumps(dict(access=acc.log, layers=need_layers, models=sorted({f"{r['model']}/{r['seed']}" for r in reg}),
                              utc=nf.utc()), indent=1, sort_keys=True).encode())
    print(cal.groupby("status").size().to_dict(), flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    main()
