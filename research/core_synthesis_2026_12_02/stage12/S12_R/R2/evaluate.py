"""Evaluate completed point files. One independent held-out series at a time."""
import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import eval_part_v as ev
from redraw import cohort, indexed, cpu, short, L, v, V

rows = cohort()
aliases = indexed(Path("reviews/pr123_review6_aliases.csv"))
cost = indexed(V/"results/cost.csv")
with (V/"results/series.csv").open() as f:
    ledger = {r["id"]: r for r in csv.DictReader(f) if r["system"] == "B0"}


def ties(signal, grid, early, cut, events):
    means = np.array([signal[s:s+240].mean(dtype=np.float64) for s in grid])
    valid = np.isfinite(means)
    distinct, counts = np.unique(means[valid], return_counts=True)
    repeated = distinct[counts > 1]
    late, fixed = [], []
    for i in np.lexsort((-grid, -means)):
        if not valid[i]:
            continue
        s = int(grid[i])
        if all(abs(s-t) >= 120 for t in late):
            late.append(s)
            if len(late) == len(early):
                break
    # All choices strictly above the highest tie are mandatory in any tie order.
    fixed = [s for s in early if not len(repeated) or signal[s:s+240].mean(dtype=np.float64) > repeated[-1]]
    assert len(late) == len(early)
    return len(repeated), v.window_event_hits(late, cut, events), v.window_event_hits(fixed, cut, events), len(fixed)


def one(sid):
    r = rows[sid]
    key, cut, T = L.key(sid), r["cut"], r["T"]
    x, y = L.load(sid)
    sha = ev.digest(x.tobytes())
    assert len(x) == len(y) == T
    if r["E"]:
        assert sha == aliases[sid]["input_sha256"]
        base = cpu.load_array(Path("base"), sid)
        folder = Path("points")
    else:
        file = Path("scores")/(key+".npz")
        assert sha == json.loads(file.with_suffix(".json").read_text())["x_sha256"]
        assert L.sha_file(file) == cost[sid]["npz_sha256"]
        base = v.load_score_file(file, sid)["L12_B0"]
        folder = Path("full/points")
    assert len(base) == T and np.isfinite(base).all()
    signals, extra, fallback = {"B0": base}, {"B0": 0}, {"B0": False}
    digests = {"B0": ev.digest(base.tobytes())}
    for arm, w, stride in short.FAMILIES:
        pts, m = cpu.gpu_branch(folder, sid, key, arm, T)
        starts = np.union1d(*L.grid(T, w, stride))
        assert m["weights_sha256"] == short.WEIGHTS and m["starts_sha256"] == ev.digest(starts.tobytes())
        assert len(starts) == m["n_views"]
        pair, ok = cpu.fuse_pair(base, pts, cut, arm, {"": .5})
        for name, signal in pair.items():
            fallback[name] = not (ok and m["usable_ref"])
            signals[name] = base if fallback[name] else signal
            extra[name] = len(starts)
            digests[name] = m["points_sha256"]
    grid = ev.grid(T, cut)
    y = y[cut:]
    events = cpu.s4_metrics.events_from_label(y)
    lengths = np.array([b-a for a, b in events])
    item = SimpleNamespace(id=sid, dataset=sid.split("::")[0], family=r["stratum"], train_end=0)
    official = cpu.s4_metrics.evaluate_one(item, y, x[cut:], {k: a[cut:] for k,a in signals.items()}) if events else []
    metrics = {(m["method"], m["metric"]): float(m["value"]) for m in official
               if m["scope"] == "whole_series" and m["metric"] in ev.RANK}
    results = []
    for name, signal in signals.items():
        chosen, bad = ev.select(signal, grid, "mean")
        assert len(chosen) == (len(grid)+99)//100
        hit = v.window_event_hits(chosen, cut, events)
        nties, late, fixed, nf = ties(signal, grid, chosen, cut, events)
        burden = ev.burden(signal, cut, y)
        out = dict(id=sid, **r, sha=sha, system=name, points_sha=digests[name],
                   views=(T-240)//60+1+extra[name], extra=extra[name], fallback=int(fallback[name]),
                   candidates=len(grid), invalid=bad, K=len(chosen), starts=chosen, events=len(events),
                   hits=int(hit.sum()), ties=nties, late=int(late.sum()), lower=int(fixed.sum()),
                   upper=int(hit.sum()) if nf == len(chosen) else len(events),
                   normal_windows=sum(not y[s-cut:s-cut+240].any() for s in chosen),
                   normal=burden["normal_points"], false=burden["p99_false_points"],
                   segments=burden["p99_false_segments"])
        for label, mask in [("short", lengths<=60), ("medium", (lengths>60)&(lengths<=120)), ("long", lengths>120)]:
            out[label] = int(mask.sum())
            out[label+"_hits"] = int(hit[mask].sum())
        for metric in ev.RANK:
            out[metric] = metrics[name, metric] if events else None
            assert not events or np.isfinite(out[metric])
        if name == "B0" and not r["E"]:
            ref = ledger[sid]
            assert chosen == json.loads(ref["starts"])
            for field, col in [("K","K"), ("hits","event_hits"), ("events","events"), ("false","p99_false_points")]:
                assert out[field] == int(ref[col])
            for metric in ev.RANK:
                assert not events or abs(out[metric]-float(ref[metric])) < 1e-6
        results.append(out)
    return results


if __name__ == "__main__":
    import multiprocessing as mp
    selected = [s for s,r in rows.items() if r["E"] or (Path("full/points")/L.key(s)/"G60.npz").exists()]
    if "test" in sys.argv:
        print(one(min(selected, key=lambda s: rows[s]["T"]))[0])
    else:
        assert len(selected) == 559
        with mp.Pool(5) as pool, open("series.csv", "w") as f:
            for i, batch in enumerate(pool.imap(one, sorted(selected))):
                if not i:
                    writer = csv.DictWriter(f, fieldnames=batch[0])
                    writer.writeheader()
                writer.writerows(batch)
                print(i+1, batch[0]["id"])
