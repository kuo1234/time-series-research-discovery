"""CPU-only P5 selection. No label paths or annotated reports in this pass."""
import json
import sys
from pathlib import Path
from time import process_time

import numpy as np
import pandas as pd
from scipy.signal import correlate, find_peaks
from scipy.stats import rankdata

ROOT = Path.home() / "geo_pilot"
sys.path.insert(0, str(ROOT / "s8_vlm_g0prime_work"))
from g0_prime_full_pool import _load_metadata_pool, _read_h0_x30, _read_signal
from g0_ledger import _window_starts, select_fixed_candidates

SEEDS = range(20)
MODES = ("mix", "num", "vit")


def features(x, vit):
    # Adjacent 60-point supports at boundary t, edge padding.
    n = len(x)
    roll = pd.Series(np.pad(x, (60, 59), mode="edge")).rolling(60)
    def contrast(a):
        v = a.to_numpy()[59:]
        return abs(v[60:] - v[:-60])
    diff = abs(np.diff(x, prepend=x[0]))
    var = contrast(roll.var(ddof=0))
    median = contrast(roll.median())
    sources = [diff**2, var, contrast(roll.mean())]
    z = x - x.mean()
    ac = correlate(z, z, mode="full", method="fft")[n-1:]
    peaks = find_peaks(ac[:n//4+1])[0]
    lag = None
    if len(peaks) and ac[0] > 0:
        p = int(peaks[ac[peaks].argmax()])
        if ac[p] >= .5 * ac[0] and ac[2*p] >= .3 * ac[0]:
            lag = p
            sources.append(np.r_[np.zeros(p), abs(x[p:] - x[:-p])])
    v, d, b, m = [rankdata(a) / n for a in (vit, diff, var, median)]
    return np.array([(v+d+b+m)/4, (d+b+m)/3, v]), sources, lag


def fill(prefix, orders, size):
    result = prefix.copy()
    for cycle in range(size):
        for order in orders:
            if len(result) == size:
                return result
            for s in order:
                if all(abs(s-j) >= 120 for j in result):
                    result.append(s)
                    break
    assert len(result) == size
    return result


def width(starts):
    a = sorted(starts)
    return 240 + sum(min(240, y-x) for x, y in zip(a, a[1:]))


def swaps(pool, k, evidence, idx, detailed):
    old = pool[:k]
    if k == len(pool):
        pairs = []
    else:
        # Only endpoints can change membership. ID preference is iteration order.
        edges = np.unique([t for s in pool for t in (s, s+240)])
        weights = np.diff(np.c_[np.zeros(3), evidence.cumsum(axis=1)][:, edges])
        mask = (np.array(pool)[:, None] <= edges[:-1]) & (edges[:-1] < np.array(pool)[:, None]+240)
        count = mask[:k].sum(axis=0)
        pairs = [(i, j) for j in range(k, len(pool)) for i in reversed(range(k))]
        i, j = np.array(pairs).T
        p = mask[j] & (count == 0)
        q = mask[i] & (count == 1) & ~mask[j]
        delta = (p.astype(int)-q) @ np.diff(edges)
        score = np.round((p.astype(float)-q) @ weights.T, 9)
    out = {}
    def plan(key, pos):
        a = old.copy()
        if pos is not None:
            i, j = pairs[pos]
            a[i] = pool[j]
        out[key] = a
    for key in ("safe", "free", "cap"):
        if not detailed and key != "free":
            continue
        for col, mode in enumerate(MODES if detailed else MODES[:1]):
            best = None
            if pairs:
                ok = {"safe": ~q.any(axis=1), "free": np.ones(len(delta), bool), "cap": delta <= 0}[key]
                a = np.where(ok, score[:, col], 0)
                if a.max() > 0:
                    best = a.argmax()
            plan(key+"."+mode, best)
    if detailed:
        for name in ("A1", "A2"):
            ties = []
            if pairs:
                allowed = [i for i in range(len(pairs)) if delta[i] > 0 and
                           (name == "A2" or not (mask[pairs[i][0]] & (count == 1)).any())]
                if allowed:
                    top = max(delta[allowed])
                    ties = [i for i in allowed if delta[i] == top]
            plan(name+".id", ties[0] if ties else None)
            for col, mode in enumerate(MODES):
                plan(name+"."+mode, max(ties, key=lambda i: score[i, col]) if ties else None)
            for seed in SEEDS:
                rng = np.random.default_rng([seed, idx, int(name[-1])])
                plan(f"{name}.rand:{seed}", rng.choice(ties) if ties else None)
            assert len({(width(a), a != old) for key, a in out.items() if key.startswith(name+".")}) == 1
    return out


def select(row, idx):
    name, n = row["series"], int(row["T"])
    vit = _read_h0_x30(ROOT/"headroom_a1_full/scores", name, n)
    x = _read_signal(ROOT/"core2612/S4_MAIN/lab_remote/sp/data/tsbadu/TSB-AD-U", name, n, row["crop"])
    def ranked(f, distance=120):
        return [c.start for c in select_fixed_candidates(vit, fraction_percent=f, nms_distance=distance)]
    h, original = ranked(1), ranked(5)
    k, size = len(h), len(original)
    assert original[:k] == h
    greedy = []
    for _ in range(k):
        greedy.append(max((s for s in original if s not in greedy), key=lambda s: width(greedy+[s])))
    choices = {"H0": h, "NMS240": ranked(1, 240), "greedy": greedy}
    evidence, sources, lag = features(x, vit)
    grid = _window_starts(n, 240, 60).tolist()
    orders = [sorted(grid, key=lambda s: -a[s:s+240].mean()) for a in sources]
    pools = {"A": original, "C": fill(h, list(map(iter, orders)), size),
             "D": fill([], list(map(iter, orders)), size)}
    # Equal-bin midpoints; nearest still admissible start, then earlier start.
    u = h.copy()
    for t in (np.arange(size-k)+.5)*(n-240)/max(1, size-k):
        u.append(min((s for s in grid if all(abs(s-j) >= 120 for j in u)), key=lambda s: abs(s-t)))
    pools["U"] = u
    for seed in SEEDS:
        rng = np.random.default_rng([seed, idx, 4])
        pools[f"R:{seed}"] = fill(h, [iter(rng.permutation(grid).tolist())], size)
    choices["D.base"] = pools["D"][:k]
    for key, pool in pools.items():
        assert len(pool) == size and (size == 1 or min(np.diff(sorted(pool))) >= 120)
        for method, starts in swaps(pool, k, evidence, idx, key == "A").items():
            source, sep, seed = key.partition(":")
            prefix = "" if source == "A" else source+"."
            choices[prefix+method+sep+seed] = starts
    assert all(len(set(a)) == len(a) == k for a in choices.values())
    return dict(row, pools=pools, choices=choices, lag=lag)


if __name__ == "__main__":
    t = process_time()
    meta = _load_metadata_pool(ROOT/"research/core_synthesis_2026_12_02/stage6/agents/S6_HEADROOM")
    rows = [select(r, i) for i, r in enumerate(sorted(meta, key=lambda r: r["series"]))]
    Path("plans.json").write_text(json.dumps(rows, separators=(",", ":")))
    Path("selection_cpu.txt").write_text(str(process_time()-t))
    print("Saved", len(rows), process_time()-t)
