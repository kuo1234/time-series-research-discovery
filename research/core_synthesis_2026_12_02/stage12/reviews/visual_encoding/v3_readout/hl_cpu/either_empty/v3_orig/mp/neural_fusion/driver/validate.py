"""VAL-only checkpoint selection (MODELS.md section 5) in its own process.

python validate.py MODEL SEED RUN_DIR
Criterion: per epoch, mean per-series Ldet on S5 and on Q2, then the two batch means
averaged; minimum wins, exact ties -> earliest epoch. Writes RUN_DIR/val_history.csv,
RUN_DIR/selected.json and VAL outputs of the selected checkpoint under RUN_DIR/val/.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import data
import infer
import models
import nf

EPOCHS = nf.PLAN["fit"]["epochs"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("seed", type=int)
    ap.add_argument("run", type=Path)
    a = ap.parse_args()
    infer.setup()
    t0 = time.time()
    acc = data.Access("val")
    rows = acc.keys(nf.ROLES["VAL"])
    layers = a.model.startswith("N7")
    S = {}
    for batch in nf.ROLES["VAL"]:
        keys = rows[rows.batch == batch].key.tolist()
        lab = acc.labels(batch, keys)
        pts = acc.points(batch, keys, layers=layers)
        for k in keys:
            x = data.model_input(a.model, core=None if layers else pts[k], blocks=pts[k] if layers else None)
            y = np.zeros(x.shape[0], bool)
            for s, e in lab[k]["events"]:
                y[s:e] = True
            S[k] = (batch, x, [tuple(e) for e in lab[k]["events"]], torch.from_numpy(~y))
    hist = []
    for epoch in range(1, EPOCHS + 1):
        ck = a.run / f"epoch_{epoch:02d}.safetensors"
        if not ck.exists():
            break
        m = infer.load(a.model, ck)
        per = {b: [] for b in nf.ROLES["VAL"]}
        with torch.inference_mode():
            for k, (batch, x, ev, norm) in S.items():
                d, _ = m(torch.from_numpy(x)[None])
                ldet, _ = models.det_loss(d[0], ev, norm, hard=True)
                per[batch].append(float(ldet))
        row = dict(epoch=epoch, checkpoint_sha256=nf.digest(ck))
        for b in nf.ROLES["VAL"]:
            row[f"Ldet_{b}"] = float(np.mean(per[b]))
            row[f"n_{b}"] = len(per[b])
        row["criterion"] = float(np.mean([row[f"Ldet_{b}"] for b in nf.ROLES["VAL"]]))
        row["finite"] = bool(np.isfinite(row["criterion"]))
        hist.append(row)
        print(json.dumps(row), flush=True)
    h = pd.DataFrame(hist)
    nf.write_csv(h, a.run / "val_history.csv")
    ok = h[h.finite]
    best = ok.criterion.min()
    ties = ok[ok.criterion == best].epoch.tolist()
    epoch = int(min(ties))
    sel = dict(model=a.model, seed=a.seed, epoch=epoch, criterion=float(best), ties=ties,
               epochs_evaluated=len(h), checkpoint_sha256=h.set_index("epoch").at[epoch, "checkpoint_sha256"],
               rule=nf.PLAN["fit"]["selection"], data_access=acc.log, utc=nf.utc(),
               seconds=time.time() - t0)
    # VAL outputs of the selected checkpoint (diagnostic only, never fed back)
    m = infer.load(a.model, a.run / f"epoch_{epoch:02d}.safetensors")
    vdir = a.run / "val"
    vdir.mkdir(exist_ok=True)
    alarms = []
    for k, (batch, x, ev, norm) in S.items():
        d, p, extra = infer.run(m, x)
        np.savez(vdir / f"{k}.npz", d=d, p=p, **extra)
        for direction in nf.DIRECTIONS:
            for alpha, (thr, segs) in nf.learned_alarms(d, p, direction).items():
                for i, (s, e, pk) in enumerate(segs):
                    alarms.append(dict(batch=batch, key=k, direction=direction, alpha=alpha, mask_id=i,
                                       start=s, end=e, peak=pk, threshold=thr))
    nf.write_csv(pd.DataFrame(alarms), vdir.parent / "val_alarms.csv.gz")
    sel["val_outputs"] = len(S)
    nf.atomic(a.run / "selected.json", json.dumps(sel, indent=1, sort_keys=True).encode())
    print("SELECTED", a.model, a.seed, epoch, best, flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    main()
