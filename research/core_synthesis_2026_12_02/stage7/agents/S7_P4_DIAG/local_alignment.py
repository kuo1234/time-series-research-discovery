"""P4-A7.1 on kuo: run --synthetic first, then without arguments."""
import argparse
from contextlib import contextmanager
import csv
import os
from pathlib import Path
import socket
import sys
import time

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
import torch

BASE = Path.home() / "core2612/S7_P4_RUN_20261213"
OUT = BASE.with_name("S7_P4_DIAG_20261215")
sys.path.insert(0, str(BASE / "code_a4/stage7/agents/S7_P4"))
import run_p4_unattended as run
from run_p4_unattended import route, resources, require, p2, pipe, read, save

SEED = 202712142355
SHIFTS = ("SHIFT-half", "SHIFT-rand")
REF = {"ROUTE": "P4-ROUTE", "M": "ROUTE-mean-gate"}


@contextmanager
def reserve(dry):
    if dry:
        yield lambda: None
        return
    ledger = run.LEDGER
    resources.W2R_AGENT = "S7_P4_DIAG"
    rid = f"A7_{os.getpid()}"
    lock = None
    while lock is None:
        resources.wait_for_launch_memory(minimum_gib=6)
        with resources.gpu_fraction_guard(ledger):
            snap = resources.gpu_resource_snapshot(ledger)
            if len(snap["active_pids"]) < 10 and snap["total_fraction"] + .05 <= .95:
                for slot in reversed(range(10)):
                    path = ledger.parent / f"gpu_slot{slot}.lock"
                    try:
                        path.mkdir()
                    except FileExistsError:
                        continue
                    save(path / "owner.json", dict(agent="S7_P4_DIAG", pid=os.getpid(),
                         host=socket.gethostname(), slot=slot, run_id=rid, memory_fraction=.05))
                    lock = path
                    break
        if lock is None:
            time.sleep(15)
    last = 0

    def guard():
        nonlocal last
        if time.monotonic() - last >= 5:
            resources.wait_for_launch_memory(minimum_gib=6)
            require(read(lock / "owner.json")["run_id"] == rid, "lost reservation")
            resources.pause_if_gpu_budget_exceeded(ledger)
            last = time.monotonic()

    try:
        guard()
        print("reservation", lock, snap["total_fraction"], "+ 0.05")
        torch.cuda.set_per_process_memory_fraction(.05, device=0)
        yield guard
    finally:
        resources.release_shared_gpu_slot(lock, run_id=rid)


def offsets(counts):
    rng = np.random.default_rng(SEED)
    return {s: (n//2, int(rng.integers(4, n-3))) if n >= 8 else (0, 0)
            for s, n in sorted(counts.items())}


def predict(w, x, item):
    logits = (w * x).sum(-1)
    windows = logits.repeat_interleave(16, dim=1).sigmoid().cpu().numpy()
    return p2.stitch_window_probabilities(windows, item.starts, item.length)


@torch.no_grad()
def capture(model, item, ctx, device):
    item.hidden_mean = p2._model_hidden_mean(model, item.tokens, device)
    # Capture exactly the tensors used in the original batched ROUTE forward.
    chunks = []
    hook = model.register_forward_hook(lambda m, args, out: chunks.append(out[1:]))
    try:
        original, _ = p2._predict_one(model, "P2", item, ctx, device)
    finally:
        hook.remove()
    w, x = (torch.cat(parts) for parts in zip(*chunks))
    require(w.shape == x.shape == (len(item.starts), 15, 7), "bad shape")
    replay = predict(w, x, item)
    require(np.array_equal(original, replay), "ROUTE recombination mismatch")
    mean = predict(w.double().mean((0, 1)).float(), x, item)
    return (w.cpu(), x.cpu()), {"ROUTE": replay, "M": mean}


def check(a, b, name, errors):
    require(a.shape == b.shape, name)
    err = float(np.abs(a.astype(float) - b).max())
    require(err < 1e-9, f"STOP {name} max error {err}")
    errors[name] = max(errors.get(name, 0.), err)


def moments(k, sid, seed, w):
    a = w.numpy().astype(float)
    n = len(a)
    sums = a.sum((0, 1))
    squares = (a**2).sum((0, 1))
    window_sq = (a.mean(1)**2).sum(0)
    between = window_sq/n - (sums/(15*n))**2
    within = squares/(15*n) - window_sq/n
    for j, expert in enumerate(route.EXPERTS):
        yield dict(fold=k, id=sid, seed=seed, expert=expert, count=15*n,
                   sum=sums[j], sum_sq=squares[j], window_mean_sum_sq=window_sq[j],
                   between=between[j], within=within[j], total=between[j]+within[j])


@contextmanager
def verified_cache(src, rows, items, dry):
    """Yield OOF tensors only after both seed and ensemble point checks."""
    identity = read(src / "input_identity.json")
    folds = route.s7.make_outer_folds(rows)
    require(identity["seeds"] == list(pipe.SEEDS) and
            identity["experts"] == list(route.EXPERTS), "identity")
    device = torch.device("cpu" if dry else "cuda")
    cache, errors = {}, {}
    with reserve(dry) as guard:
        for split in identity["folds"]:
            k = split["fold"]
            folder = src / f"fold_{k}"
            held = split["test_ids"]
            require(sorted(folds[k]) == held, "OOF mismatch")
            ctx, scaler = route.scale(set(items)-set(held), items)
            pred = {a: {} for a in REF}
            for seed in pipe.SEEDS:
                print("verify", k, seed)
                guard()
                p2._set_seed(seed, device)
                ck = torch.load(folder / f"route_{seed}.pt", map_location="cpu", weights_only=True)
                require(ck["seed"] == seed and ck["split"] == folder.name and
                        ck["arm"] == route.ARM and ck["scaler"] == scaler and
                        tuple(ck["experts"]) == route.EXPERTS, "wrong checkpoint")
                model = route.Route().to(device).eval()
                model.load_state_dict(ck["state_dict"])
                for a in REF:
                    pred[a][seed] = {}
                for sid in held:
                    guard()
                    cache[k, sid, seed], preds = capture(model, items[sid], ctx[sid], device)
                    for a in REF:
                        pred[a][seed][sid] = preds[a]
                for a, stem in (("ROUTE", "oof"), ("M", REF["M"])):
                    with np.load(folder / f"{stem}_{seed}.npz") as z:
                        for s in held:
                            check(pred[a][seed][s], z[s], a+"_seed", errors)
            for a in REF:
                with np.load(src / f"{REF[a]}.npz") as z:
                    require(set(z.files) == set(items), "cohort mismatch")
                    for s, v in p2.mean_seed_probabilities(pred[a]).items():
                        check(v, z[s], a, errors)
        require(len(cache) == len(items)*len(pipe.SEEDS), "coverage")
        print("verified", errors)
        yield cache, device, guard, errors


def replay(src, dest, rows, items, dry):
    counts = {s: len(v.starts) for s, v in items.items()}
    shifts = offsets(counts)
    with verified_cache(src, rows, items, dry) as (cache, device, guard, errors):
        scores = {a: {seed: {} for seed in pipe.SEEDS} for a in SHIFTS}
        with (dest / "weight_moments.csv").open("w", newline="") as f:
            writer = None
            for (k, sid, seed), (w, x) in cache.items():
                guard()
                for row in moments(k, sid, seed, w):
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                w, x = w.to(device), x.to(device)
                for a, d in zip(SHIFTS, shifts[sid]):
                    scores[a][seed][sid] = predict(w.roll(d, 0), x, items[sid])
        for a in SHIFTS:
            pipe._save_score(dest / f"{a}.npz", p2.mean_seed_probabilities(scores[a]))
    save(dest / "verification.json", dict(max_abs_error=errors, counts=counts, shifts=shifts,
         seeds=list(pipe.SEEDS), records=rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic", action="store_true")
    dry = parser.parse_args().synthetic
    if dry:
        import p4_synthetic
        src, dest = BASE / "synthetic_par", OUT / "synthetic"
        dest.mkdir(exist_ok=True)
        rows, tokens, _, _, scores, _ = p4_synthetic.fixture()
        items = {s: route.series(t, scores[s]) for s, t in tokens.items()}
        shifts = offsets({"c": 17, "b": 8, "a": 7})
        assert shifts["a"] == (0, 0) and shifts["b"] == (4, 4)
        assert 4 <= shifts["c"][1] <= 13
        w = torch.rand(17, 15, 7).softmax(-1)
        for d in shifts["c"]:
            assert torch.equal(w.roll(d, 0), w[(torch.arange(17)-d) % 17])
        for j, row in enumerate(moments(1, "c", 1, w)):
            assert np.isclose(row["total"], w[:, :, j].double().var(unbiased=False).item())
    else:
        src, dest = BASE, OUT
        require((OUT / "synthetic/verification.json").exists(), "run --synthetic first")
        rows, items, *_ = run.load_formal(read(run.P2_STATUS))
    replay(src, dest, rows, items, dry)
