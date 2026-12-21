"""Training-stage report for nf_v1_train.zip / nf_v1_n7.zip (RUN.md C, RETURN.md 1).

python nf_trainreport.py MODEL... [--workers 4]
For every registered (model, seed) of the given models, in a VAL-only process:
- replays every VAL output from the frozen registry weights and compares d, p and the
  gate / attention extras bitwise with the selection-time run/val/<key>.npz;
- recomputes the selection criterion of the frozen checkpoint (must equal selected.json);
- N4_static (no own run): VAL Ldet only;
- gate (N4) / attention (N7) distributions over all VAL points.
Diagnostics only: nothing here feeds back into any weight, selection or calibration.
Writes $NF_WORK/train/report/{validation_replay_<tag>.csv, gates_<tag>.csv.gz, ablations_<tag>.csv}.
"""
import argparse
import json
import os
from multiprocessing import Pool

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = "1"

import numpy as np
import pandas as pd
import torch

import data
import infer
import models
import nf
import registry

GATE_NAMES = {"gates": list(nf.CHANNELS), "attention": list(nf.BLOCKS)}


def job(row):
    infer.setup()
    model, seed = row["model"], row["seed"]
    src = "N4" if model == "N4_static" else model
    rd = registry.root() / "runs" / src / seed
    static = json.loads(row["static"]) if row["static"] else None
    m = infer.load(model, registry.weights_path(row), static)
    acc = data.Access("val")
    rows = acc.keys(nf.ROLES["VAL"])
    layers = model.startswith("N7")
    per = {b: [] for b in nf.ROLES["VAL"]}
    same = bad = 0
    extras = {}
    for batch in nf.ROLES["VAL"]:
        keys = rows[rows.batch == batch].key.tolist()
        lab = acc.labels(batch, keys)
        pts = acc.points(batch, keys, layers=layers)
        for k in keys:
            x = data.model_input(model, core=None if layers else pts[k], blocks=pts[k] if layers else None)
            y = np.zeros(x.shape[0], bool)
            for s, e in lab[k]["events"]:
                y[s:e] = True
            with torch.inference_mode():
                d_t, _ = m(torch.from_numpy(x)[None])
                ldet, _ = models.det_loss(d_t[0], [tuple(e) for e in lab[k]["events"]], torch.from_numpy(~y), hard=True)
            per[batch].append(float(ldet))
            d, p, extra = infer.run(m, x)
            for name, arr in extra.items():
                extras.setdefault(name, []).append(np.asarray(arr, dtype=np.float64).reshape(len(d), -1))
            if model == "N4_static":
                continue
            with np.load(rd / "val" / f"{k}.npz", allow_pickle=False) as f:
                ok = (np.array_equal(f["d"], d) and np.array_equal(f["p"], p) and f["d"].dtype == d.dtype
                      and all(np.array_equal(f[n], a) for n, a in extra.items()))
            same += ok
            bad += not ok
    crit = float(np.mean([np.mean(per[b]) for b in nf.ROLES["VAL"]]))
    rep = dict(model=model, seed=seed, weights_sha256=row["weights_sha256"], val_series=sum(map(len, per.values())),
               identical=same, mismatched=bad, criterion_recomputed=crit,
               **{f"Ldet_{b}": float(np.mean(per[b])) for b in nf.ROLES["VAL"]})
    if model != "N4_static":
        sel = json.loads((rd / "selected.json").read_text())
        rep.update(criterion_selected=sel["criterion"], selected_epoch=sel["epoch"],
                   criterion_equal=bool(sel["criterion"] == crit))
    gates = []
    for name, chunks in extras.items():
        a = np.concatenate(chunks, 0)
        for j in range(a.shape[1]):
            v = a[:, j]
            label = GATE_NAMES.get(name, [])[j] if j < len(GATE_NAMES.get(name, [])) else str(j)
            gates.append(dict(model=model, seed=seed, kind=name, component=label, points=len(v), mean=v.mean(),
                              std=v.std(), p01=np.quantile(v, .01), p05=np.quantile(v, .05), p50=np.quantile(v, .5),
                              p95=np.quantile(v, .95), p99=np.quantile(v, .99), min=v.min(), max=v.max()))
    if static is not None:
        for j, w in enumerate(static):
            gates.append(dict(model=model, seed=seed, kind="static_train_mean", component=nf.CHANNELS[j], mean=w))
    return rep, gates, acc.log


def ablations(rep):
    r = rep.set_index(["model", "seed"])
    out = []

    def add(ref, ctl, kind):
        if ref in r.index and ctl in r.index:
            a, b = r.loc[ref], r.loc[ctl]
            out.append(dict(kind=kind, reference="/".join(ref), control="/".join(ctl),
                            criterion_ref=a.criterion_recomputed, criterion_ctl=b.criterion_recomputed,
                            diff_ctl_minus_ref=b.criterion_recomputed - a.criterion_recomputed,
                            **{f"Ldet_{x}_diff": b[f"Ldet_{x}"] - a[f"Ldet_{x}"] for x in nf.ROLES["VAL"]}))

    base = str(nf.PRIMARY_SEED)
    for ctl in nf.SINGLE_SEED:
        add(("N6", base), (ctl, base), "N6_ablation")
    for ctl in nf.N7_SINGLE:
        add(("N7", base), (ctl, base), "N7_ablation")
    for s in map(str, nf.SEEDS):
        add(("N4", s), ("N4_static", s), "N4_vs_static")
        add(("N7", s), ("N7_copy", s), "N7_vs_copy")
        add(("N7", s), ("N7_mean", s), "N7_vs_mean")
        add(("N6", s), ("N7", s), "N6_vs_N7")
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tag", default="core")
    a = ap.parse_args()
    reg = registry.load(a.models)
    reps, gates, access = [], [], []
    with Pool(a.workers) as pool:
        for rep, g, log in pool.imap(job, reg):
            reps.append(rep)
            gates += g
            access += [dict(model=rep["model"], seed=rep["seed"], process="trainreport", **x) for x in log]
            print(json.dumps(rep), flush=True)
    out = registry.root() / "report"
    out.mkdir(exist_ok=True)
    rep = pd.DataFrame(reps)
    nf.write_csv(rep, out / f"validation_replay_{a.tag}.csv")
    nf.write_csv(pd.DataFrame(gates), out / f"gates_{a.tag}.csv.gz")
    both = rep
    core = out / "validation_replay_core.csv"
    if a.tag != "core" and core.exists():  # N6 vs N7 needs the frozen core rows
        both = pd.concat([pd.read_csv(core, dtype={"seed": str}), rep], ignore_index=True)
    nf.write_csv(ablations(both), out / f"ablations_{a.tag}.csv")
    nf.write_csv(pd.DataFrame(access), out / f"access_{a.tag}.csv")
    ok = int(rep.mismatched.sum()) == 0 and rep.get("criterion_equal", pd.Series([True])).fillna(True).all()
    print("TRAINREPORT", "PASS" if ok else "FAIL", int(rep.identical.sum()), int(rep.mismatched.sum()), flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    main()
