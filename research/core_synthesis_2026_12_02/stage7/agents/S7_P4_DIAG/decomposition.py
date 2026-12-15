"""A8.1: verified OOF replay and logit decomposition. Run with -B on kuo."""
import argparse
from local_alignment import (BASE, OUT, REF, verified_cache, run, pipe, p2, route,
                             require, read, save, torch, np, check)

DEST = OUT / "decomp"
ARMS = ("T1", "T12", "T13", "FULL")


def terms(w, x):
    # Promote the actual seven unrounded input pairs before *both* reductions.
    w, x = w.double(), x.double()
    wm, xm = w.mean((0, 1)), x.mean((0, 1))
    t1 = (wm*x).sum(-1)
    t2 = ((w-wm)*xm).sum(-1)
    t3 = ((w-wm)*(x-xm)).sum(-1)
    direct = (w*x).sum(-1)
    err = (direct - (t1+t2+t3)).abs().max().item()
    require(err < 1e-9, f"STOP reconstruction max absolute error {err}")
    return wm, t1, t2, t3, err


def points(logits, item):
    windows = logits.float().repeat_interleave(16, dim=1).sigmoid().cpu().numpy()
    return p2.stitch_window_probabilities(windows, item.starts, item.length)


@torch.no_grad()
def replay(src, dest, rows, items, dry):
    scores = {a: {seed: {} for seed in pipe.SEEDS} for a in ARMS}
    by_id = {}
    with verified_cache(src, rows, items, dry) as (cache, device, guard, errors):
        # Fail closed across all folds before scoring any partial model.
        for (k, sid, seed), (w, x) in cache.items():
            guard()
            err = terms(w.to(device), x.to(device))[-1]
            by_id.setdefault(sid, {})[str(seed)] = err
        maximum = max(max(r.values()) for r in by_id.values())
        print("logit reconstruction", maximum, len(cache))
        for (k, sid, seed), (w, x) in cache.items():
            guard()
            w, x = w.to(device), x.to(device)
            wm, t1, t2, t3, _ = terms(w, x)
            # Use the exact native P4 reductions for the two known endpoints.
            logits = ((wm.float()*x).sum(-1), t1+t2, t1+t3, (w*x).sum(-1))
            for arm, z in zip(ARMS, logits):
                scores[arm][seed][sid] = points(z, items[sid])
        for arm in ARMS:
            mean = p2.mean_seed_probabilities(scores[arm])
            if arm in ("T1", "FULL"):
                stem = REF["M" if arm == "T1" else "ROUTE"]
                with np.load(src / f"{stem}.npz") as z:
                    for s, y in mean.items():
                        check(y, z[s], arm, errors)
            pipe._save_score(dest / f"{arm}.npz", mean)
    save(dest / "verification.json", dict(records=rows, point_errors=errors,
         logit_error=maximum, by_id=by_id, seeds=list(pipe.SEEDS), n_replays=len(cache)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic", action="store_true")
    dry = parser.parse_args().synthetic
    if dry:
        import p4_synthetic
        src, dest = BASE / "synthetic_par", DEST / "synthetic"
        dest.mkdir(exist_ok=True)
        rows, tokens, _, _, scores, _ = p4_synthetic.fixture()
        items = {s: route.series(t, scores[s]) for s, t in tokens.items()}
        torch.manual_seed(7)
        w, x = torch.rand(9, 15, 7).softmax(-1), torch.randn(9, 15, 7)
        assert terms(w, x[:1, :1].expand_as(x))[3].abs().max() == 0
        assert all(t.abs().max() == 0 for t in terms(w[:1, :1].expand_as(w), x)[2:4])
    else:
        src, dest = BASE, DEST
        require((dest / "synthetic/verification.json").exists(), "run synthetic first")
        rows, items, *_ = run.load_formal(read(run.P2_STATUS))
    replay(src, dest, rows, items, dry)
