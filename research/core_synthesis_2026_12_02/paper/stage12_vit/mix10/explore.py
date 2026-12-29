"""Explicitly POST-opening analyses. Never writes the predeclared arm tables."""
import argparse
import json
import gzip
import random
from itertools import combinations
from pathlib import Path
from collections import Counter
import numpy as np
from rules import Pool, Matched, rank, flank
from proxy import scene, perturb
from score import ROOT, PIN, digest, Events, write
from geometry import require, safe, validate


def swaps(pool):
    """Only the View and hyperparameters are available here."""
    u = pool
    h, f, l = (rank(v) for v in u.visual)
    cfg = json.loads((ROOT/"config.json").read_bytes())
    p = Pool(u, cfg)
    cov = p.path_rule("ONE")
    # Cost of losing the old peak even if one view is shifted. Local maxima
    # are taken within each channel BEFORE pooling across channels.
    z = np.array([v-flank(v) for v in (h, f, l)])
    robust = np.array([np.median(z[:, max(0, i-2):i+3].max(axis=1)) for i in range(p.n)])
    # Risk measured in short intervals not protected by the universal long guarantee.
    # Count *all* potentially lost intervals of lengths 1..60 given the actual new point.
    gate = [x for x in sorted(p.q) if p.m[x] >= .99]
    offers = []
    for v in sorted(p.d-p.p):
        for t in gate:
            x = p.d-{v} | {t}
            if not safe(p.n, p.d, x):
                continue
            a = max([-1]+[r for r in x if r < v])
            b = min([p.n]+[r for r in x if r > v])
            # All such intervals are inside (a,b); no double counting for a single move.
            risk = (v-a)*(b-v)
            base = (p.g[t]+.4*p.sharp[t]-.5) - (.5*p.g[v]+.45*p.sharp[v])
            offers.append((base, risk, v, t))
    out = {"ONE": cov}
    # Shorter universal protection is a geometric ablation, not a learned threshold.
    for k in (31, 45, 55):
        out["L"+str(k)] = cov if safe(p.n, p.d, cov, k) else p.d
    for name in ("COST", "HALO", "HALO_PAIR", "PARETO", "PATCH_ONLY", "PEAK_ONLY"):
        winner, value = p.d, 0.
        for base, risk, v, t in offers:
            x = p.d-{v} | {t}
            if name in ("HALO", "HALO_PAIR") and robust[v] >= .25:
                continue
            if name == "HALO_PAIR" and robust[t] < .25:
                continue
            if name == "PARETO" and (robust[t] <= robust[v] or p.g[t] <= p.g[v]):
                continue
            if name == "PATCH_ONLY" and safe(p.n, p.d, p.d-{v}):
                continue
            if name == "PEAK_ONLY" and x != cov:
                continue
            val = base - (.40*risk/930 if name == "COST" else 0)
            if name == "PEAK_ONLY" and (robust[v] >= .25 or robust[t] < .25):
                continue
            if val > value:
                winner, value = x, val
        out[name] = winner
    # Post-opening alternative mechanism: keep the old point unless it
    # shares a sustained high-rank band with a locked anchor. Penalize broad
    # incoming peaks, and abstain if the only evidence is a flat block.
    band = set()
    for v in sorted(p.d-p.p):
        for anchor in p.p:
            if 0 < abs(anchor-v) <= 60:
                a, b = sorted((anchor, v))
                if np.mean(p.m[a:b+1] >= .70) >= .80:
                    band.add(v)
    for key in ("BAND", "BAND_EDGE", "BAND_PEAK"):
        best, value = p.d, 0.
        for base, _, v, t in offers:
            if v not in band:
                continue
            if key != "BAND" and robust[t] < .25:
                continue
            if key == "BAND_PEAK" and (p.m[t-1] >= p.m[t] or p.m[t+1] >= p.m[t]):
                continue
            if base > value:
                best, value = p.d-{v} | {t}, base
        out[key] = best
    # Mechanism check: eligibility of a donor and cross-view alignment are
    # orthogonal. Keep the original legal peak pool even after registration.
    # A patch is a change that NEEDS the incoming point for long safety.
    for registered in (False, True):
        w = p
        if registered:
            maps = u.visual.copy()
            for j in (1, 2):
                vj = rank(u.visual[j])
                lags = [0, -1, 1, -2, 2]
                delta = min(lags, key=lambda k: np.mean((h[2:-2]-vj[2+k:p.n-2+k])**2))
                maps[j] = maps[j, np.clip(np.arange(p.n)+delta, 0, p.n-1)]
            w = Pool(type(u)(maps, u.old, u.locks, u.boxes), cfg)
        possible = []
        for v in sorted(p.d-p.p):
            needs = not safe(p.n, p.d, p.d-{v})
            if not needs and v not in band:
                continue
            for t in sorted(p.q):
                if w.m[t] < .99 or not safe(p.n, p.d, p.d-{v} | {t}):
                    continue
                gain = (w.g[t]+.4*w.sharp[t]-.5) - (.5*w.g[v]+.45*w.sharp[v])
                if gain > 0:
                    possible.append((gain, v, t))
        for cost in ("single", "pair"):
            # pair requires one paid patch and one old-band exchange.
            selected = p.d
            best = 0
            for val, v, t in possible:
                if val > best:
                    selected, best = p.d-{v} | {t}, val
                if cost == "pair" and not safe(p.n, p.d, p.d-{v}):
                    for value, old, new in possible:
                        if old == v or t//60 == new//60 or old not in band or not safe(p.n, p.d, p.d-{old}):
                            continue
                        if p.ridge.get(t, -1) == p.ridge.get(new, -2):
                            continue
                        x = p.d-{old, v} | {t, new}
                        if val+value > best and safe(p.n, p.d, x):
                            selected, best = x, val+value
            key = ("ALIGN" if registered else "UNION") + ("2" if cost == "pair" else "1")
            out[key] = selected
    # Reject uncertain moves without substituting another candidate.
    # Both shifted versions must leave the same ONE decision unchanged.
    checks = []
    for shift in (-1, 1):
        v = u.visual.copy()
        v[1], v[2] = np.roll(v[1], shift), np.roll(v[2], -shift)
        checks.append(Pool(type(u)(v, u.old, u.locks, u.boxes), cfg).path_rule("ONE"))
    out["STABLE"] = cov if all(x == cov for x in checks) else p.d
    return out


def decompose(e, x):
    """Fix incoming locations, optimize removal over the eligible old points with truth."""
    u, x = e.u, set(x)
    new = x-u.d
    lost = e.old-e.hits(x)
    require(not lost & e.long, "old long")
    outside_reachable = e.hits(u.q)
    possible = []
    for drop in combinations(sorted(u.d-u.p), len(new)):
        y = (u.d-set(drop)) | new
        if safe(u.n, u.d, y):
            possible.append(e.score(y))
    best = min(possible, key=lambda z: (z["lost_s"], z["normal"]))
    normal, repeated, unique_s, unique_l = 0, 0, 0, 0
    for j in u.d-x:
        if e.seg[j] < 0:
            normal += 1
        elif e.seg[j] in e.hits(u.d-{j}):
            repeated += 1
        elif e.seg[j] in e.short:
            unique_s += 1
        else:
            unique_l += 1
    return dict(removed_normal=normal, removed_shared=repeated, removed_only_s=unique_s,
                removed_only_l=unique_l, lost=len(lost), impossible_fixed_drop=len(lost-outside_reachable),
                min_loss_fixed_in=best["lost_s"], normal_at_min_loss=best["normal"],
                no_clean_option=int(bool(best["lost_s"]) or best["normal"] > e.old_norm),
                feasible_donors=len(possible), incoming_normal=e.normal(new),
                incoming_duplicate=len(new)-e.normal(new)-len(e.hits(new)-e.old))


def explore(work, out):
    cfg = json.loads((ROOT/"config.json").read_bytes())
    seal = (work/"sealed.json").read_bytes()
    require(digest(seal) == PIN, "pre-registered receipt")
    files, ids, mechanisms = [], [], []
    sums = {}
    for cond in cfg["stress"]:
        for i, case in enumerate(cfg["cases"]):
            v, truth = scene(cfg, i)
            v = perturb(v, cond)
            base = cond+"_"+str(i+1).zfill(2)
            raw = gzip.decompress((work/(base+".json.gz")).read_bytes())
            require(digest(raw) == json.loads(seal)["outputs"][base], "pre-registered output")
            stored = json.loads(raw)["out"]
            p = Pool(v, cfg)
            proposals = swaps(v)
            require(sorted(proposals["ONE"]) == stored["ONE"], "ONE drift")
            e = Events(p, truth)
            for arm in ("RAW", "GAIN", "TWO", "COVER", "ONE", "NO_PATCH"):
                mechanisms.append(dict(condition=cond, case=case, arm=arm, **decompose(e, stored[arm])))
            cache = {}
            if cond == "base":
                for j, (a, b) in enumerate(truth):
                    ids.append(dict(case=case, event=j+1, length=b-a,
                                    **{arm: int(j in e.hits(x)) for arm, x in proposals.items()}))
            for arm, x in proposals.items():
                validate(p.n, p.d, p.p, p.q, x, 2 if arm in ("ALIGN2", "UNION2") else 1)
                row = e.score(x)
                removed = tuple(sorted(p.d-x))
                if removed not in cache:
                    m = Matched(p, x)
                    rng = random.Random(cfg["seed"]*100+i)
                    rand = [e.score(m.draw(rng))["net"] for _ in range(cfg["repeat"])]
                    cache[removed] = e.score(m.raw)["net"], np.asarray(rand)
                raw_score, dist = cache[removed]
                files.append(dict(condition=cond, case=case, arm=arm, **row, paired_raw=raw_score,
                                  random_net=dist.mean()))
                key = cond, arm
                if key not in sums:
                    sums[key] = Counter(), np.zeros(cfg["repeat"], int)
                a, draws = sums[key]
                a.update(row)
                a["paired_raw"] += raw_score
                draws += dist
    summary = [dict(condition=c, arm=name, **r, random_net=draws.mean(), rand_ge=sum(draws >= r["net"]))
               for (c, name), (r, draws) in sums.items()]
    write(out, "posthoc_summary.csv", summary)
    write(out, "posthoc_files.csv", files)
    write(out, "posthoc_events.csv", ids)
    write(out, "donors.csv", mechanisms)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("work", type=Path)
    cli.add_argument("--out", type=Path, default=ROOT/"results")
    o = cli.parse_args()
    explore(o.work, o.out)
