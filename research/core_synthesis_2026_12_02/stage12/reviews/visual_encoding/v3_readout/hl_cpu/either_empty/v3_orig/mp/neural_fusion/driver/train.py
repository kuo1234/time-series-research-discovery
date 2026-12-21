"""Train one (model, seed) on TRAIN only (MODELS.md section 5).

python train.py MODEL SEED OUT
Writes OUT/epoch_XX.safetensors, OUT/history.csv, OUT/run.json, OUT/order.csv and
resumable state (OUT/state/). Never opens VAL, CAL, TEST or any real data.
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = "1"

import numpy as np
import pandas as pd
import torch
from safetensors.torch import save_file

import data
import models
import nf

EPOCHS = nf.PLAN["fit"]["epochs"]
BATCH = nf.PLAN["fit"]["batch_size"]


def setup(seed):
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    assert torch.get_default_dtype() == torch.float32


def state_sha(model):
    return nf.sha(b"".join(k.encode() + v.detach().cpu().contiguous().numpy().tobytes()
                           for k, v in sorted(model.state_dict().items())))


def epoch_batches(keys_by_T, seed, epoch):
    rng = np.random.Generator(np.random.PCG64(seed + epoch))
    batches = []
    for T in sorted(keys_by_T):
        ks = sorted(keys_by_T[T])
        perm = rng.permutation(len(ks))
        ks = [ks[i] for i in perm]
        batches += [ks[i:i + BATCH] for i in range(0, len(ks), BATCH)]
    order = rng.permutation(len(batches))
    return [batches[i] for i in order]


def load_train(model_name):
    acc = data.Access("train")
    rows = acc.keys(nf.ROLES["TRAIN"])
    X, EV, NORM, T_of = {}, {}, {}, {}
    layers = model_name.startswith("N7")
    for batch in nf.ROLES["TRAIN"]:
        keys = rows[rows.batch == batch].key.tolist()
        lab = acc.labels(batch, keys)
        pts = acc.points(batch, keys, layers=layers)
        for k in keys:
            if layers:
                x = data.model_input(model_name, blocks=pts[k])
            else:
                x = data.model_input(model_name, core=pts[k])
            T = x.shape[0]
            assert lab[k]["T"] == T
            y = np.zeros(T, bool)
            for a, b in lab[k]["events"]:
                y[a:b] = True
            X[k] = torch.from_numpy(x)
            EV[k] = [tuple(e) for e in lab[k]["events"]]
            NORM[k] = torch.from_numpy(~y)
            T_of[k] = T
    return X, EV, NORM, T_of, acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("seed", type=int)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    name, seed, out = a.model, a.seed, a.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "state").mkdir(exist_ok=True)
    t0 = time.time()
    X, EV, NORM, T_of, acc = load_train(name)
    keys_by_T = {}
    for k, T in T_of.items():
        keys_by_T.setdefault(T, []).append(k)
    setup(seed)
    model = models.build(name)
    init_sha = state_sha(model)
    fit = nf.PLAN["fit"]
    opt = torch.optim.AdamW(model.parameters(), lr=fit["lr"], betas=tuple(fit["betas"]),
                            eps=fit["eps"], weight_decay=fit["weight_decay"])
    start = 1
    hist_path = out / "history.csv"
    history = []
    st = out / "state" / "last.pt"
    if st.exists():  # resume from the last completed epoch (same version only)
        s = torch.load(st, weights_only=False)
        assert s["model"] == name and s["seed"] == seed and s["init_sha"] == init_sha
        model.load_state_dict(s["state"])
        opt.load_state_dict(s["opt"])
        torch.set_rng_state(s["torch_rng"])
        start = s["epoch"] + 1
        history = pd.read_csv(hist_path).to_dict("records")[:s["epoch"]]
    run = dict(model=name, seed=seed, init_sha256=init_sha, params=models.n_params(model),
               plan_sha=nf.PLAN_SHA, env=nf.env_info(), threads=torch.get_num_threads(),
               deterministic=torch.are_deterministic_algorithms_enabled(), tf32=False, amp=False,
               train_series=len(X), train_points=int(sum(T_of.values())),
               data_access=acc.log, start_utc=nf.utc(), resumed_from=start - 1)
    orders = []
    status = "ok"
    for epoch in range(start, EPOCHS + 1):
        te = time.time()
        model.train()
        batches = epoch_batches(keys_by_T, seed, epoch)
        orders.append(dict(epoch=epoch, steps=len(batches),
                           order_sha256=nf.sha("\n".join(",".join(b) for b in batches).encode())))
        sums = dict(loss=0.0, ldet=0.0, pos=0.0, neg=0.0, hard=0.0, lloc=0.0)
        gmax, gsum, nseries, empty_normal = 0.0, 0.0, 0, 0
        for b in batches:
            xb = torch.stack([X[k] for k in b])
            d, p = model(xb)
            losses = []
            for i, k in enumerate(b):
                total, ldet, parts, lloc = models.series_loss(name, d[i], p[i], EV[k], NORM[k], T_of[k])
                losses.append(total)
                sums["ldet"] += float(ldet)
                sums["pos"] += float(parts["pos"])
                sums["neg"] += float(parts["neg"])
                sums["hard"] += float(parts["hard"])
                sums["lloc"] += float(lloc) if lloc is not None else 0.0
                empty_normal += parts["empty_normal"]
            loss = torch.stack(losses).mean()
            if not torch.isfinite(loss):
                status = f"nonfinite_loss_epoch{epoch}"
                break
            opt.zero_grad(set_to_none=True)
            loss.backward()
            g = float(torch.nn.utils.clip_grad_norm_(model.parameters(), fit["grad_norm_clip"]))
            if not np.isfinite(g):
                status = f"nonfinite_grad_epoch{epoch}"
                break
            gmax, gsum = max(gmax, g), gsum + g
            opt.step()
            sums["loss"] += float(loss) * len(b)
            nseries += len(b)
        if status != "ok":
            break
        w = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
        ck = out / f"epoch_{epoch:02d}.safetensors"
        save_file(w, str(ck), metadata=dict(model=name, seed=str(seed), epoch=str(epoch)))
        history.append(dict(epoch=epoch, **{k: v / nseries for k, v in sums.items()},
                            grad_norm_max=gmax, grad_norm_mean=gsum / len(batches), steps=len(batches),
                            empty_normal_series=empty_normal, seconds=time.time() - te,
                            checkpoint_sha256=nf.digest(ck), state_sha256=state_sha(model)))
        nf.write_csv(pd.DataFrame(history), hist_path)
        torch.save(dict(model=name, seed=seed, init_sha=init_sha, epoch=epoch, state=model.state_dict(),
                        opt=opt.state_dict(), torch_rng=torch.get_rng_state()), st.with_suffix(".tmp"))
        st.with_suffix(".tmp").replace(st)
        with open(out / "order.csv", "a") as f:
            o = orders[-1]
            f.write(f"{o['epoch']},{o['steps']},{o['order_sha256']}\n")
        print(json.dumps(history[-1]), flush=True)
    run.update(status=status, end_utc=nf.utc(), seconds=time.time() - t0, epochs_done=len(history))
    nf.atomic(out / "run.json", json.dumps(run, indent=1, sort_keys=True, default=str).encode())
    if status != "ok":
        sys.exit(f"{name} {seed}: {status}")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    main()
