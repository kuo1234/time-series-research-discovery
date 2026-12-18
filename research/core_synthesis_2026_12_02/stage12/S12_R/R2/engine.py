"""Evaluate completed point files. One independent held-out series at a time."""
import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import eval_part_v as ev
from redraw import cohort, indexed, cpu, short, L, v, V
from identity import setup, expected_z, checked, fused, fingerprint, require

e1, preprocess = setup()
code = {Path(p).name: L.sha_file(p) for p in
        [__file__, "identity.py", "preprocessing_id.py", "redraw.py", short.__file__,
         cpu.__file__, L.__file__, ev.__file__, v.__file__, cpu.s4_metrics.__file__]}
code_sha = ev.digest(json.dumps(code,sort_keys=True).encode())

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
    return len(repeated), v.window_event_hits(late, cut, events), v.window_event_hits(fixed, cut, events), len(fixed), means


def diagnose(signal, grid, means, chosen, cut, events, hit):
    valid = np.isfinite(means)
    order = np.lexsort((grid, -means))
    ranks = np.zeros(len(grid), int)
    ranks[order[valid[order]]] = np.arange(1,valid.sum()+1)
    rank = dict(zip(grid, ranks))
    sorted_points = np.sort(signal[cut:][np.isfinite(signal[cut:])])
    for i, (a,b) in enumerate(events):
        if b-a > 60:
            continue
        candidates = np.arange(np.searchsorted(grid,cut+a-240,side="right"),np.searchsorted(grid,cut+b))
        eligible = candidates[valid[candidates]]
        best = int(grid[eligible[np.argmin(ranks[eligible])]]) if len(eligible) else None
        selected = best in chosen
        blocked = None
        status = "masked" if len(candidates) else "uncovered"
        if best is not None:
            if selected:
                status = "selected"
            elif rank[best] > rank[chosen[-1]]:
                status = "budget"
            else:
                blocked = next(s for s in chosen if rank[s] < rank[best] and abs(s-best)<120)
                status = "nms"
        points = signal[cut+a:cut+b]
        points = points[np.isfinite(points)]
        point_rank = len(sorted_points)-np.searchsorted(sorted_points,points.max(),side="right")+1 if len(points) else None
        yield dict(event=i,a=a,b=b,point_rank=point_rank,overlaps=len(candidates),valid=len(eligible),
                   first=best,rank=rank.get(best),blocked_by=blocked,status=status,
                   selected=int(selected),hit=int(hit[i]))


def one(sid):
    try:
        return evaluate(sid)
    except Exception as exc:
        Path("failures").mkdir(exist_ok=True)
        (Path("failures")/(L.key(sid)+".json")).write_text(json.dumps(dict(id=sid,error=repr(exc),code=code_sha)))
        raise


def evaluate(sid):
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
    z_sha = expected_z(sid,r,x,e1,preprocess)
    signals, extra = {"B0": base}, {"B0": 0}
    digests = {"B0": fingerprint(base,base,"","")}
    sidecars = {}
    for arm, w, stride in short.FAMILIES:
        pts, m = checked(folder,sid,key,T,cut,z_sha,arm,w,stride)
        sidecars[arm] = dict(m, train_end=cut, x_sha256=sha, code_sha=code_sha,
                             npz_sha256=L.sha_file(folder/key/f"{arm}.npz"))
        for name, signal, reason in fused(base,pts,cut,arm,m):
            signals[name] = signal
            extra[name] = m["n_views"]
            digests[name] = fingerprint(signal,base,m["points_sha256"],reason)
            digests[name]["local_missing"] = int((~np.isfinite(pts)).sum())
    if not r["E"]:
        for arm,m in sidecars.items():
            (folder/key/f"{arm}.json").write_text(json.dumps(m,sort_keys=True,indent=2)+"\n")
    grid = ev.grid(T, cut)
    y = y[cut:]
    events = cpu.s4_metrics.events_from_label(y)
    lengths = np.array([b-a for a, b in events])
    item = SimpleNamespace(id=sid, dataset=sid.split("::")[0], family=r["stratum"], train_end=0)
    official = cpu.s4_metrics.evaluate_one(item, y, x[cut:], {k: a[cut:] for k,a in signals.items()}) if events else []
    metrics = {(m["method"], m["metric"]): float(m["value"]) for m in official
               if m["scope"] == "whole_series" and m["metric"] in ev.RANK}
    results, diagnostics = [], []
    for name, signal in signals.items():
        chosen, bad = ev.select(signal, grid, "mean")
        assert len(chosen) == (len(grid)+99)//100
        hit = v.window_event_hits(chosen, cut, events)
        nties, late, fixed, nf, means = ties(signal, grid, chosen, cut, events)
        burden = ev.burden(signal, cut, y)
        fields = {"local_missing": 0, **digests[name]}
        out = dict(id=sid, **r, sha=sha, system=name, z_sha=z_sha, code_sha=code_sha, **fields,
                   window_mask=np.packbits(np.isfinite(means)).tobytes().hex() if bad else "all",
                   views=(T-240)//60+1+extra[name], extra=extra[name],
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
        diagnostics.extend(dict(key=key,system=name,K=len(chosen),views=out["views"],**d)
                           for d in diagnose(signal,grid,means,chosen,cut,events,hit))
    return results, diagnostics


if __name__ == "__main__":
    import multiprocessing as mp
    selected = [s for s,r in rows.items() if r["E"] or (Path("full/points")/L.key(s)/"G60.npz").exists()]
    if "test" in sys.argv:
        print(one(min(selected, key=lambda s: rows[s]["T"]))[0])
    else:
        assert len(selected) == 559
        Path("code.json").write_text(json.dumps(code,sort_keys=True)+"\n")
        dw = None
        with mp.Pool(5) as pool, open("series.csv", "w") as f, open("short.csv","w") as df:
            for i, (batch, diagnostics) in enumerate(pool.imap(one, sorted(selected))):
                if not i:
                    writer = csv.DictWriter(f, fieldnames=batch[0])
                    writer.writeheader()
                writer.writerows(batch)
                if diagnostics and dw is None:
                    dw = csv.DictWriter(df, fieldnames=diagnostics[0])
                    dw.writeheader()
                if diagnostics:
                    dw.writerows(diagnostics)
                print(i+1, batch[0]["id"])
