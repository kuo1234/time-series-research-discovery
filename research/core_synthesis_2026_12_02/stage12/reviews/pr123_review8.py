"""Rebuild the review from an unpacked Stage 12 release. No raw signal is used to score.
python3 -B pr123_review8.py PACK [--check] [--ledger /tmp/windows.csv]
"""

import argparse
import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from itertools import combinations, pairwise
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import find_peaks, peak_prominences
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
SEED = 202712161000
NAMES = [
    "B0",
    "W6",
    "B0_max",
    "B0+W6_mean",
    "B0+W6_max",
    "B0+L12OM_mean",
    "B0+L6B0_mean",
]
R1 = ["B0"] + [
    f"r{ratio}.{name}" for ratio in (25, 50) for name in ("W6", "L6", "OM", "max")
]


def read(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def digest(b):
    return hashlib.sha256(b).hexdigest()


def verify(root):
    paths = set()
    for line in (root / "SHA256SUMS").read_text().splitlines():
        h, filename = line.split(None, 1)
        path = (root / filename.strip()).resolve()
        assert path.is_relative_to(root.resolve()) and path not in paths
        assert digest(path.read_bytes()) == h, path
        paths.add(path)
    return len(paths)


def zscale(x, cut):
    x = np.asarray(x, dtype=float)
    ref = x[:cut]
    ref = ref[np.isfinite(ref)]
    assert len(ref) and np.ptp(ref) > 0
    a, b, c = np.quantile(ref, [0.25, 0.5, 0.75])
    return (x - b) / ((c - a) or ref.std() or 1.0)


def order(y):
    return np.argsort(-y, kind="stable")


def pick(rank, budget, gap=2):
    n = len(rank)
    chosen = []
    for distance in [gap, 2] if gap != 2 else [gap]:
        blocked = np.zeros(n, bool)
        for j in chosen:
            blocked[max(0, j - distance + 1) : j + distance] = True
        for j in rank:
            if not blocked[j]:
                chosen.append(int(j))
                blocked[max(0, j - distance + 1) : j + distance] = True
                if len(chosen) == budget:
                    return chosen
    raise ValueError("unfilled budget")


def alternate(a, b, k, ratio=50, reverse=False, gap=2):
    its = [iter(a), iter(b)]
    blocked = np.zeros(len(a), bool)
    ans = []
    for j in range(1, k + 1):
        want = int(j * ratio // 100 > (j - 1) * ratio // 100) ^ reverse
        for which in (want, 1 - want):
            i = next((u for u in its[which] if not blocked[u]), None)
            if i is not None:
                ans.append(int(i))
                blocked[max(0, i - gap + 1) : i + gap] = True
                break
        else:
            raise ValueError("unfilled alternating budget")
    return ans


def coverage(left, right, size):
    """Maximum distinct events with at most size selections, NMS gap two.
    Candidate i intersects events [left_i,right_i). Paths ending >=4 steps
    earlier can share at most one event with i because the windows are disjoint.
    Compare the prefix with no shared event, the whole distant prefix minus one,
    and the two overlapping predecessors at i-3 and i-2 explicitly.
    """
    w = right - left
    n = len(w)
    if not w.any():
        return 0
    ii = np.arange(n)
    safe = np.minimum(ii - 1, np.searchsorted(right, left, side="right"))
    far = np.maximum(0, ii - 3)
    last = w.copy()
    for _ in range(1, size):
        best = np.r_[0, np.maximum.accumulate(last)]
        nxt = w + np.maximum(best[np.maximum(0, safe)], best[far] - 1)
        for j in (2, 3):
            nxt[j:] = np.maximum(
                nxt[j:], last[:-j] + right[j:] - np.maximum(left[j:], right[:-j])
            )
        if np.array_equal(last, nxt):
            break
        last = nxt
    return int(last.max())


def without_nms(left, right, size, n):
    """Independent relaxation. Either skip event i or take the latest
    candidate hitting it. Earlier events no longer matter. Later events hit
    form a contiguous block, so the latest such candidate weakly dominates.
    """
    i = np.arange(n)
    j = np.searchsorted(left, i, side="right") - 1
    end = np.maximum(i, np.where(j >= 0, right[j], i))
    dp = np.zeros(n + 1, int)
    for _ in range(size):
        best = end - i + dp[end]
        dp[:-1] = np.maximum.accumulate(best[::-1])[::-1]
    return int(dp[0])


def burden(systems, x, c, label, starts, info):
    def alarm(y):
        ref = y[:c]
        return (label == 0) & (y > np.quantile(ref[np.isfinite(ref)], 0.99))

    masks = {
        m: alarm(x[key])
        for m, key in [("B0", "L12_B0"), ("W6", "L6_OM-PERM"), ("OM", "L12_OM-PERM")]
    }
    for name in [
        "B0",
        "gap240",
        "gap480",
        "r50.OM",
        "r50.W6",
        "gap480.OM",
        "gap480.W6",
        "cap480.OM",
        "floor.gap480.OM",
        "floor.gap480",
    ]:
        ix = (
            systems[name]
            if not name.startswith("floor.")
            else systems[name[6:]][: cells(systems["B0"]) // 4]
        )
        union = np.zeros(len(label), bool)
        alarmed = np.zeros(len(label), bool)
        for j, i in enumerate(ix):
            arm = (
                name.split(".")[-1] if j % 2 and name.endswith((".OM", ".W6")) else "B0"
            )
            s = starts[i]
            union[s : s + 240] = True
            alarmed[s : s + 240] |= masks[arm][s : s + 240]
        info["normal." + name] = int((union & (label == 0)).sum())
        info["p99." + name] = int(alarmed.sum())
        info["segments." + name] = int((alarmed & ~np.r_[False, alarmed[:-1]]).sum())
        info["runs." + name] = int((union & ~np.r_[False, union[:-1]]).sum())


def bounds(starts, ev):
    return np.searchsorted(ev[:, 1], starts, side="right"), np.searchsorted(
        ev[:, 0], starts + 240, side="left"
    )


def check_dp():
    rng = np.random.default_rng(701)
    for _ in range(250):
        n = int(rng.integers(4, 15))
        start = np.arange(n) * 60
        ab = np.sort(
            rng.choice(n * 60 + 200, size=2 * rng.integers(1, 15), replace=False)
        ).reshape(-1, 2)
        l, r = bounds(start, ab)
        for k in (1, 2, 3, 4):
            optimum = max(
                len({e for j in ix for e in range(l[j], r[j])})
                for nk in range(1, k + 1)
                for ix in combinations(range(n), nk)
                if all(j - i >= 2 for i, j in pairwise(ix))
            )
            assert coverage(l, r, k) == optimum
            relaxed = max(
                len({e for j in ix for e in range(l[j], r[j])})
                for ix in combinations(range(n), k)
            )
            assert without_nms(l, r, k, len(ab)) == relaxed


def marginal(q, k):
    # Contributions of 60-point cells above the prefix median. A point pays once.
    bins = np.maximum(q, 0).reshape(-1, 60).sum(1)
    n = len(bins) - 3
    blocked = np.zeros(n, bool)
    ans = []
    for _ in range(k):
        v = bins[:-3] + bins[1:-2] + bins[2:-1] + bins[3:]
        v[blocked] = -np.inf
        i = int(v.argmax())
        ans.append(i)
        bins[i : i + 4] = 0
        blocked[max(0, i - 1) : i + 2] = True
    return ans


def center_order(v, point):
    # Among ties, bring a maximum near the centre, then prefer the earlier start.
    distance = np.abs(point.argmax(axis=1) - (point.shape[1] - 1) / 2)
    return np.lexsort((np.arange(len(v)), distance, -v))


def window(q):
    return np.lib.stride_tricks.sliding_window_view(q, 240)[::60]


def variants(x, cut, starts, k):
    stop = starts[-1] + 240

    def sl(v):
        return v[cut:stop]

    def win(v):
        return window(sl(v))

    def avg(v):
        return win(v).mean(1, dtype=np.float64)

    b, w, l, o = [x[m] for m in ("L12_B0", "L6_OM-PERM", "L6_B0", "L12_OM-PERM")]
    z, u, d, e = [zscale(y, cut) for y in (b, w, l, o)]
    b0 = avg(b)
    ww = avg(u)
    assert all(np.isfinite(sl(v)).all() for v in (b, w, l, o))
    table = dict(
        zip(
            NAMES,
            [
                b0,
                ww,
                win(b).max(1),
                avg((z + u) / 2),
                avg(np.maximum(z, u)),
                avg((z + e) / 2),
                avg((z + d) / 2),
            ],
            strict=True,
        )
    )
    ranks = {m: order(y) for m, y in table.items()}
    out = {m: pick(v, k) for m, v in ranks.items()}

    def add(name, signal):
        out[name] = pick(order(signal), k)

    a = ranks["B0"]
    second = {
        "W6": ranks["W6"],
        "L6": order(avg(d)),
        "OM": order(avg(e)),
        "max": ranks["B0_max"],
    }
    for rate in (25, 50):
        for m, branch in second.items():
            out[f"r{rate}.{m}"] = alternate(a, branch, k, rate)
    for m, branch in second.items():
        out[f"first.{m}"] = alternate(a, branch, k, reverse=True)
    for gap in (4, 8, 16, 40):
        out[f"gap{gap * 60}"] = pick(a, k, gap)
        out[f"gap{gap * 60}.W6"] = alternate(a, second["W6"], k, gap=gap)
    out["marginal"] = marginal(sl(z), k)
    peaks = find_peaks(b0)[0]
    prominence = np.zeros(len(a))
    if len(peaks):
        prominence[peaks] = peak_prominences(b0, peaks)[0]
    out["peak"] = pick(np.lexsort((-b0, -prominence)), k)
    out["peakRR"] = alternate(a, np.lexsort((-b0, -prominence)), k)
    for r in (4, 16):
        bg = uniform_filter1d(b0, 2 * r + 1, mode="nearest")
        local = b0 - bg
        add(f"local{r}", local)
        out[f"localRR{r}"] = alternate(a, order(local), k)
        y = np.pad(b0, r, mode="edge")
        add(f"wings{r}", b0 - (y[: -2 * r] + y[2 * r :]) / 2)
    for each in (1, 15, 60):
        grid = win(b)
        if each == 1:
            y = grid
        else:
            cum = np.r_[0.0, np.cumsum(sl(b), dtype=np.float64)]
            y = np.lib.stride_tricks.sliding_window_view(
                (cum[each:] - cum[:-each]) / each, 241 - each
            )[::60]
            add(f"pool{each}", y.max(1))
        out[f"center{each}"] = pick(center_order(y.max(1), y), k)
    add("tail10", np.partition(win(b), 216, axis=1)[:, 216:].mean(1, dtype=np.float64))
    trailing = maximum_filter1d(b, 60, origin=29, mode="nearest")
    add("C10max", avg(np.maximum(z, zscale(trailing, cut))))
    add("twoTail", np.abs(avg(z)))
    add("reverse", -b0)
    rr = np.array([rankdata(v) / len(a) for v in (b0, ww, avg(d), avg(e))])
    for n in (2, 4):
        q = rr[:n]
        add(f"rankMean{n}", q.mean(0))
        add(f"rankMax{n}", q.max(0))
        add(f"rankMin{n}", q.min(0))
        add(f"spread{n}", np.ptp(q, axis=0))
        add(f"rankTail{n}", (-np.log(1 + 1 / len(a) - q)).mean(0))
    add("residual", np.abs(avg(z) - ww))
    for j in (1, 2, 3):
        out[f"shift{j}"] = alternate(a, order(np.roll(ww, len(a) * j // 4)), k)
    out["even"] = np.floor((0.5 + np.arange(k)) * len(a) / k).astype(int).tolist()
    return out


def cells(ix):
    return int(4 + np.minimum(4, np.diff(sorted(ix))).sum())


def relocate(base, a, b, split_at=4):
    # Preserve cluster shapes, including original position of each cluster's best window.
    groups = np.split(
        np.sort(base), np.flatnonzero(np.diff(np.sort(base)) >= split_at) + 1
    )
    priority = np.empty(len(a), int)
    priority[a] = np.arange(len(a))
    groups.sort(key=lambda g: priority[g].min())
    busy = np.zeros(len(a), bool)
    new = []
    for t, group in enumerate(groups):
        offset = group - group[priority[group].argmin()]
        for j in b if t % 2 else a:
            lo, hi = int(j + offset[0]), int(j + offset[-1])
            if lo >= 0 and hi < len(a) and not busy[lo : hi + 1].any():
                new.extend((j + offset).tolist())
                busy[max(0, lo - 7) : hi + 8] = True
                break
        else:
            return base, 1
    assert cells(new) == cells(base)
    return new, 0


def affordable(a, b, k, limit, base, space):
    """Spend at most the B0 union. Reserve two 60-point cells per future seat.
    If the dispersion target can't fit, take the best feasible candidate at gap 2.
    """
    n = len(a)
    used = np.zeros(n + 3, dtype=bool)
    blocked = np.zeros(n, dtype=bool)
    distant = np.zeros(n, dtype=bool)
    out = []
    budget = limit
    for j in range(k):
        rank = b if j % 2 else a
        feasible = ~blocked
        slack = budget - 2 * (k - j - 1)
        if slack < 4:
            cost = 4 - (used[:-3].astype(int) + used[1:-2] + used[2:-1] + used[3:])
            feasible = feasible & (cost <= slack)
        if not feasible.any():
            return base, 1
        far = feasible & ~distant
        choice = far if far.any() else feasible
        i = int(rank[np.argmax(choice[rank])])
        out.append(i)
        budget -= 4 - int(used[i : i + 4].sum())
        used[i : i + 4] = True
        blocked[max(0, i - 1) : i + 2] = True
        distant[max(0, i - space + 1) : i + space] = True
    assert 0 <= budget == limit - cells(out)
    return out, 0


def extra_probes(systems, info, x, starts, ev, k):
    def wavg(q):
        return window(q[starts[0] : starts[-1] + 240]).mean(1, dtype=float)

    a = order(wavg(x["L12_B0"]))
    z, u, l, o = [
        zscale(x[m], starts[0])
        for m in ("L12_B0", "L6_OM-PERM", "L6_B0", "L12_OM-PERM")
    ]
    w = order(wavg(u))
    assert systems["B0"] == pick(a, k)
    for gap in (4, 8, 16):
        for name, rnk in [("OM", order(wavg(o))), ("L6", order(wavg(l)))]:
            systems[f"gap{gap * 60}." + name] = alternate(a, rnk, k, gap=gap)
        systems[f"gap{gap * 60}.avg"] = pick(order(wavg((z + u) / 2)), k, gap)
    base = systems["B0"]
    maxcells = cells(base)
    for name, b in [("B0", a), ("W6", w)]:
        systems["blocks." + name], info["fallback." + name] = relocate(base, a, b)
    for name in ["gap240", "gap480", "gap960", "gap480.W6", "gap480.OM", "gap480.L6"]:
        ix = systems[name]
        assert cells(ix) == 4 * k
        chosen = starts[ix]
        # Fewer full windows under the original reading cap, or same K with
        # length distributed evenly in multiples of 60, centered in each window.
        for mode in ("floor", "center"):
            if mode == "floor":
                sizes = np.full(maxcells // 4, 240)
            else:
                sizes = 60 * ((maxcells // k) + (np.arange(k) < maxcells % k))
            start = chosen[: len(sizes)] + (240 - sizes) // 2
            assert sizes.sum() <= maxcells * 60
            hit = (ev[:, 0, None] < start + sizes) & (ev[:, 1, None] > start)
            info[mode + "." + name] = int(hit.any(1).sum())
            info[mode + "." + name + ".fp"] = int((~hit.any(0)).sum())
    om = order(wavg(o))
    systems["blocks.OM"], info["fallback.OM"] = relocate(base, a, om)
    for label, branch in [("B0", a), ("W6", w), ("OM", om)]:
        for gap in (2, 8):
            name = f"cap{gap * 60}." + label
            systems[name], info[name + ".fallback"] = affordable(
                a, branch, k, maxcells, base, gap
            )
    for j in (1, 2, 3):
        systems[f"gap480.OMshift{j}"] = alternate(
            a, (om + j * len(a) // 4) % len(a), k, gap=8
        )
    # Exhaustive circular displacement of W6 is unnecessary; use fixed shifts.
    for shift in (1, 2, 3):
        systems[f"gap480.shift{shift}"] = alternate(
            a, (w + shift * len(a) // 4) % len(a), k, gap=8
        )


def evaluate_one(root, row, ref, events):
    sid = row["id"]
    p = root / row["file"]
    key = p.stem
    score_dir = root / ("e0_scores" if row["pool"] == "E0" else "e1_scores")
    npz = score_dir / (key + ".npz")
    side = json.loads(npz.with_suffix(".json").read_text())
    assert side["id"] == sid and digest(npz.read_bytes()) == side["scores_npz_sha256"]
    assert side["x_sha256"] == row["input_sha256"]
    with np.load(p, allow_pickle=False) as f:
        assert (
            f["id"].item() == sid
            and digest(f["x"].astype("<f8").tobytes()) == row["input_sha256"]
        )
        label = f["label"].ravel()
    with np.load(npz, allow_pickle=False) as f:
        assert f["id"].item() == sid
        x = {m: f[m] for m in f if m != "id"}
    T = int(row["T"])
    c = int(side["train_end"])
    assert len(label) == T and all(len(v) == T for v in x.values())
    starts = np.arange(c, T // 60 * 60 - 239, 60)
    k = (len(starts) + 99) // 100
    ev = np.flatnonzero(np.diff(np.r_[0, label[c:], 0].astype(int))).reshape(-1, 2) + c
    left, right = bounds(starts, ev)
    coverable = np.zeros(len(ev), bool)
    for j in np.flatnonzero(right > left):
        coverable[left[j] : right[j]] = True
    cap = coverage(left, right, k)
    # Any solution with fewer than k picks can be extended. Each pick
    # rules out at most three indices including itself.
    assert len(starts) > 3 * (k - 1)
    relaxed = without_nms(left, right, k, len(ev))
    assert cap <= relaxed <= coverable.sum()
    if row["pool"] == "E0":
        assert [
            (int(r["start"]) + c, int(r["end"]) + c, int(r["coverable"]))
            for r in events[sid]
        ] == [(a, b, int(t)) for (a, b), t in zip(ev, coverable, strict=True)]
    assert side["T"] == T and all(
        v.dtype == np.float32 and digest(v.tobytes()) == side["score_sha256"][m]
        for m, v in x.items()
    )
    systems = variants(x, c, starts, k)
    info = {
        "id": sid,
        "group": row["group"],
        "stratum": row["stratum"]
        or ("UCR" if sid.startswith("UCR2021") else "TSB-SINGLE"),
        "family": sid.split("::")[1].split("_")[1],
        "pool": row["pool"],
        "sha": row["input_sha256"],
        "n": len(ev),
        "k": k,
        "cut": c,
        "T": T,
        "windows": len(starts),
        "cover": int(coverable.sum()),
        "cap": cap,
    }
    extra_probes(systems, info, x, starts, ev, k)
    info["relaxed"] = relaxed
    burden(systems, x, c, label, starts, info)
    metrics = {}
    bits = {}
    all_starts = {}
    for m, ix in systems.items():
        jj = np.sort(ix)
        gap = np.diff(jj)
        assert len(jj) == k and (gap >= 2).all() and 0 <= jj[0] <= jj[-1] < len(starts)
        mask = np.zeros(len(ev), bool)
        for j in jj:
            mask[left[j] : right[j]] = True
        hit = int(mask.sum())
        if m in (
            "B0",
            "gap240",
            "gap480",
            "gap480.W6",
            "gap480.OM",
            "gap960",
            "blocks.B0",
            "blocks.W6",
        ):
            info["near." + m] = int((np.diff(jj) < 4).sum())
            for rad in (30, 60, 120):
                mid = starts[jj] + 120
                info[f"central{rad}." + m] = int(
                    ((ev[:, 0, None] < mid + rad) & (ev[:, 1, None] > mid - rad))
                    .any(1)
                    .sum()
                )
        fp = int((left[jj] == right[jj]).sum())
        duplicate = int((right[jj] - left[jj]).sum()) - hit
        span = int(240 + 60 * np.minimum(4, gap).sum())
        assert hit <= cap
        if row["pool"] == "E0" and m in NAMES:
            r = ref[sid, m]
            assert (
                int(r["train_end"]) == c
                and int(r["event_hits"]) == hit
                and r["group"] == row["group"]
            )
            assert (
                int(r["events"]) == len(ev)
                and int(r["K"]) == k
                and int(r["fully_normal_windows"]) == fp
            )
            assert starts[ix].tolist() == json.loads(r["starts"]), (sid, m)
            assert [int(a[m]) for a in events[sid]] == mask.tolist(), (sid, m)
        metrics[m] = (hit, fp, duplicate, span)
        bits[m] = mask
        all_starts[m] = set(ix)
    info["events_after_grid"] = int((ev[:, 0] >= starts[-1] + 240).sum())
    info["tail"] = int(T - (starts[-1] + 240))
    info["b_multi"] = int((bits["B0"] | bits["W6"]).sum())
    info["oracle_b0w6"] = max(metrics[m][0] for m in ("B0", "W6"))
    info["oracle_fixed"] = max(metrics[m][0] for m in R1)
    info["oracle_all"] = max(val[0] for val in metrics.values())
    for m in (
        "B0+W6_mean",
        "r50.W6",
        "gap240",
        "gap480",
        "gap480.W6",
        "gap480.OM",
        "blocks.B0",
        "blocks.W6",
        "blocks.OM",
        "cap480.OM",
        "cap120.OM",
        "r50.max",
        "r50.L6",
        "r50.OM",
    ):
        info[m + "_win"] = int((bits[m] & ~bits["B0"]).sum())
        info[m + "_loss"] = int((~bits[m] & bits["B0"]).sum())
        info[m + "_swap"] = len(all_starts[m] - all_starts["B0"])
    saved = bits["r50.W6"] & ~bits["B0"]
    for comp in ("gap240", "gap480", "gap480.W6", "r50.OM"):
        for flag, delta in [
            ("won", bits["gap480.OM"] & ~bits[comp]),
            ("lost", bits[comp] & ~bits["gap480.OM"]),
        ]:
            info[f"{comp}.OM480.{flag}"] = int(delta.sum())
    for name, mask in bits.items():
        if name in (
            "B0",
            "gap240",
            "gap480",
            "gap480.OM",
            "cap480.OM",
            "r50.OM",
            "r50.W6",
            "gap480.W6",
        ):
            info[name + ".short"] = int(
                (mask & (np.diff(ev, axis=1).ravel() <= 60)).sum()
            )
            info[name + ".single"] = int(
                (mask & (np.diff(ev, axis=1).ravel() == 1)).sum()
            )
    info["short"] = int((np.diff(ev, axis=1).ravel() <= 60).sum())
    info["single"] = int((np.diff(ev, axis=1).ravel() == 1).sum())
    info["same_gap240"] = int((saved & bits["gap240"]).sum())
    info["same_gap480"] = int((saved & bits["gap480"]).sum())
    info["same_w6"] = int((saved & bits["W6"]).sum())
    info["same_other"] = int(
        (saved & (bits["r50.L6"] | bits["r50.OM"] | bits["r50.max"])).sum()
    )
    return info, metrics


def load(root):
    refs = {(r["id"], r["system"]): r for r in read(root / "partv_results/series.csv")}
    ev = defaultdict(list)
    for r in read(root / "partv_results/events.csv"):
        ev[r["id"]].append(r)
    rows = read(root / "series_index.csv")
    assert len(rows) == 559 and len(refs) == 3150
    assert len({r["group"] for r in rows}) == 226
    costs = {r["id"]: r for r in read(root / "partv_results/cost.csv")}
    assert len(costs) == 450
    for field in (
        "encode_seconds",
        "pcw_l12_seconds",
        "score_l12_b0_seconds",
        "score_l12_omperm_seconds",
        "pcw_l6_seconds",
        "score_l6_omperm_seconds",
    ):
        print(field, round(sum(float(r[field]) for r in costs.values()), 3))
    for row in sorted(rows, key=lambda r: r["id"]):
        assert (root / row["file"]).resolve().is_relative_to(root.resolve())
        if row["pool"] == "E0":
            assert (
                digest((root / "e0_scores" / Path(row["file"]).name).read_bytes())
                == costs[row["id"]]["npz_sha256"]
            )
        if row["pool"] == "E0" or (root / "e1_scores").is_dir():
            yield evaluate_one(root, row, refs, ev)


def label_audit(root):
    by_label = defaultdict(list)
    for r in read(root / "series_index.csv"):
        path = (root / r["file"]).resolve()
        assert (
            path.is_relative_to(root.resolve())
            and digest(path.read_bytes()) == r["file_sha256"]
        )
        with np.load(path, allow_pickle=False) as f:
            assert (
                f["id"].item() == r["id"]
                and digest(f["x"].astype("<f8").tobytes()) == r["input_sha256"]
            )
            assert np.isin(f["label"], [0, 1]).all() and f["label"].sum() == int(
                r["n_label_points"]
            )
            y = f["label"].ravel().astype("u1")
        by_label[digest(y.tobytes())].append(r)
    print(
        "Cross-group identical label vectors, full length. Pool/ID, positive samples, group count."
    )
    links = []
    for sha, rows in sorted(by_label.items()):
        gs = sorted({r["group"] for r in rows})
        if len(gs) > 1:
            links.append(gs)
            print(
                sha[:9],
                ",".join(
                    sorted(r["pool"] + "/" + r["id"].split("::")[1][:9] for r in rows)
                ),
                rows[0]["n_label_points"],
                len(gs),
            )
    return links


def components(groups, links):
    # Union only for the robustness analysis. Never pass these labels to scoring.
    root = {g: g for g in set(groups)}

    def find(g):
        while g != root[g]:
            g = root[g]
        return g

    for link in links:
        present = [g for g in link if g in root]
        for g in present[1:]:
            root[find(g)] = find(present[0])
    return np.array([find(g) for g in groups])


def grouped(x, g):
    return np.stack([x[g == t].mean(axis=0) for t in np.unique(g)])


def draws(x):
    rng = np.random.default_rng(SEED)
    ix = rng.integers(len(x), size=(10000, len(x)))
    # Count bootstrap multiplicity to avoid a large 3D gather.
    counts = np.stack([np.bincount(a, minlength=len(x)) for a in ix])
    return (counts @ x) / len(x)


def interval(x):
    lo, hi = np.quantile(draws(x), [0.025, 0.975])
    return f"{x.mean():+.3f} [{lo:+.3f},{hi:+.3f}]"


def selected(x, g, outer, arms):
    # Leave out the entire group or connected family block before picking an arm.
    idx = np.empty(len(g), int)
    chosen = []
    for z in np.unique(outer):
        train = outer != z
        means = grouped(x[train][:, arms], g[train]).mean(0)
        j = arms[int(np.argmax(means))]
        idx[~train] = j
        chosen.append(j)
    return idx, chosen


def stats(data, links, title):
    print("\n***", title, "***")
    rows, metrics = zip(*data)

    def fact(k):
        return np.array([r[k] for r in rows])

    counts = fact("n")
    keep = counts > 0

    def info(k):
        return fact(k)[keep]

    e = counts[keep]
    k = info("k")
    g = info("group")
    h = info("sha")
    st = info("stratum")
    fam = info("family")
    fam_block = components(g, [sorted(set(g[fam == f])) for f in np.unique(fam)])
    linked = components(g, links)
    methods = list(metrics[0])
    matrix = np.array([[r[m] for m in methods] for r in metrics])
    assert all(len(r) == len(methods) for r in metrics)
    base = methods.index("B0")
    val = 100 * matrix[keep, :, 0] / e[:, None]
    delta = val - val[:, [base]]
    groups = grouped(delta, g)
    avg = groups.mean(0)
    boot = draws(groups)
    lo, hi = np.quantile(boot, [0.025, 0.975], axis=0)
    sd = boot.std(axis=0)
    joint = np.quantile(
        np.max(np.abs(boot - avg) / np.where(sd > 1e-10, sd, np.inf), axis=1), 0.95
    )
    print(
        "rows/eventful/groups/linked/family blocks/input hashes",
        len(rows),
        len(e),
        len(set(g)),
        len(set(linked)),
        len(set(fam_block)),
        len(set(h)),
    )
    print(
        "events/candidates/K/coverable/ceiling/tail misses",
        e.sum(),
        fact("windows").sum(),
        fact("k").sum(),
        info("cover").sum(),
        info("cap").sum(),
        info("events_after_grid").sum(),
    )
    print(
        "No NMS oracle, series gaining over NMS",
        info("relaxed").sum(),
        (info("relaxed") > info("cap")).sum(),
    )
    print(
        "Workload (all IDs). Normal points in union, normal p99 points in union, their contiguous runs, contiguous reading intervals"
    )
    for name in [q[7:] for q in rows[0] if q.startswith("normal.")]:
        print(
            name,
            *[
                fact(key + "." + name).sum()
                for key in ("normal", "p99", "segments", "runs")
            ],
        )
    print("Window methods", len(methods))
    print(
        f"B0 group recall {grouped(val[:, base], g).mean():.4f}  simultaneous bootstrap max standardized deviations {joint:.4f}"
    )
    print(
        "All methods. Recall gain pp, paired 95% bounds, simultaneous lower vs B0, ID and SHA gain, pooled hits, FP, repeated credits, union points incl empty ID, K=1, K>=2, UCR, TSB single, TSB multi"
    )
    masks = [k == 1, k >= 2, st == "UCR", st == "TSB-SINGLE", st == "TSB-MULTI"]
    cuts = [
        grouped(delta[t], g[t]).mean(0) if t.any() else np.full(len(methods), np.nan)
        for t in masks
    ]
    by_sha = grouped(delta, h).mean(0)
    for j, m in enumerate(methods):
        vals = [
            avg[j],
            lo[j],
            hi[j],
            avg[j] - joint * sd[j],
            delta[:, j].mean(),
            by_sha[j],
        ]
        print(
            m,
            *[f"{q:.3f}" for q in vals],
            *matrix[:, j].sum(0),
            *[f"{q[j]:.2f}" for q in cuts],
        )
    print(
        "CV gain and conditional interval for frozen predictions. Counts are folds. Family folds merge co-occurring families transitively."
    )
    options = {
        "R1": R1,
        "B0-gap": ["B0"] + [f"gap{n}" for n in (240, 480, 960, 2400)],
        "blocks": ["B0", "blocks.B0", "blocks.OM", "blocks.W6"],
        "gap-grid": ["B0"]
        + [
            f"gap{n}{suffix}"
            for n in (240, 480, 960)
            for suffix in ("", ".W6", ".OM", ".L6", ".avg")
        ],
        "exploratory-all": methods,
    }
    for label, opts in options.items():
        for fold, classes in [("group", g), ("family", fam_block)]:
            index, chosen = selected(
                delta, g, classes, [methods.index(m) for m in opts]
            )
            gain = delta[np.arange(len(e)), index]
            print(
                label,
                fold,
                interval(grouped(gain, g)),
                dict(Counter(methods[j] for j in chosen)),
            )

    def gain(m):
        return delta[:, methods.index(m)]

    def values(m):
        return val[:, methods.index(m)]

    def diff(x, mask):
        return float(grouped(x[mask], g[mask]).mean()) if mask.any() else float("nan")

    pairs = [
        ("B0+W6_mean", "B0"),
        ("r50.OM", "B0"),
        ("r50.W6", "B0"),
        ("gap240", "B0"),
        ("gap480", "gap240"),
        ("gap480.OM", "gap240"),
        ("gap480.OM", "gap480"),
        ("gap480.W6", "gap480"),
        ("gap480.OM", "gap480.W6"),
        ("gap480.OM", "B0"),
        ("blocks.OM", "B0"),
        ("blocks.OM", "blocks.B0"),
        ("cap480.OM", "B0"),
        ("gap480.OM", "r50.OM"),
    ]
    comparisons = np.column_stack([gain(m) - gain(b) for m, b in pairs])
    bg = grouped(comparisons, g)
    bp = draws(bg)
    ep = bp.std(0)
    joint2 = np.quantile((np.abs(bp - bg.mean(0)) / np.maximum(ep, 1e-10)).max(1), 0.95)
    print(
        "Post hoc contrasts. Group 95%, joint lower over this table, positive/negative/tied groups, identical-label merged 95%, family-equal, range deleting any one family block, no Stock/TAO, no UCR, no MGAB"
    )
    for j, (m, b) in enumerate(pairs):
        x = comparisons[:, j]
        by = bg[:, j]
        leave = [diff(x, fam_block != f) for f in np.unique(fam_block)]
        eq = grouped(x, fam_block).mean()
        print(
            m,
            b,
            interval(by),
            round(float(by.mean() - joint2 * ep[j]), 3),
            int((by > 0).sum()),
            int((by < 0).sum()),
            int((by == 0).sum()),
            interval(grouped(x, linked)),
            *(
                f"{t:.3f}"
                for t in [
                    eq,
                    min(leave),
                    max(leave),
                    diff(x, ~np.isin(fam, ["Stock", "TAO"])),
                    diff(x, fam != "UCR"),
                    diff(x, fam != "MGAB"),
                ]
            ),
        )
    print(
        "Budget subsets. N, groups, events, K, oracle hits, unique event hit counts and group recall B0/240/480/480+OM/oracle"
    )
    for tag, mask in [
        ("all", k >= 1),
        ("K1", k == 1),
        ("K2+", k >= 2),
        ("1event", e == 1),
        ("multi", e > 1),
        ("Stock+TAO", np.isin(fam, ["Stock", "TAO"])),
        ("other", ~np.isin(fam, ["Stock", "TAO"])),
        ("100+", e >= 100),
    ]:
        if not mask.any():
            continue
        print(
            tag,
            mask.sum(),
            len(set(g[mask])),
            e[mask].sum(),
            k[mask].sum(),
            info("cap")[mask].sum(),
            *[
                f"{matrix[keep, j, 0][mask].sum()}/{diff(val[:, j], mask):.2f}"
                for j in map(methods.index, ["B0", "gap240", "gap480", "gap480.OM"])
            ],
            f"{diff(100 * info('cap') / e, mask):.2f}",
        )
    print(
        "Upper bounds with labels. Counts and group recall. B0-W6 union does not respect K."
    )
    for name in [
        "cover",
        "cap",
        "b_multi",
        "oracle_b0w6",
        "oracle_fixed",
        "oracle_all",
    ]:
        print(name, info(name).sum(), f"{grouped(100 * info(name) / e, g).mean():.3f}")
    print("Exchanges vs B0, gains/losses/replaced slots")
    for name in [q[:-4] for q in rows[0] if q.endswith("_win")]:
        print(
            name, *[info(name + "_" + field).sum() for field in ("win", "loss", "swap")]
        )
    print(
        "r50.W6 saves also in gap240, gap480, W6, other branches",
        *[info("same_" + tag).sum() for tag in ("gap240", "gap480", "w6", "other")],
    )
    for m in ("gap240", "gap480", "gap480.W6", "r50.OM"):
        print(
            "gap480.OM vs",
            m,
            "won/lost",
            info(m + ".OM480.won").sum(),
            info(m + ".OM480.lost").sum(),
        )
    print(
        "Cap stress. Original K",
        fact("k").sum(),
        "floor seats",
        int((matrix[:, base, 3] // 240).sum()),
        "union",
        (matrix[:, base, 3] // 240 * 240).sum(),
    )
    for name in [
        q
        for q in rows[0]
        if q.startswith(("floor.", "center.")) and not q.endswith(".fp")
    ]:
        print(
            name,
            interval(grouped(info(name) * 100 / e - val[:, base], g)),
            info(name).sum(),
            fact(name + ".fp").sum(),
        )
    for lab in [v for v in rows[0] if "fallback" in v]:
        print(lab, fact(lab).sum())
    print("Selected subsets, hits and group recall for each method")
    for target in ["short", "single", "central30", "central60"]:
        n = info(target) if target in ("short", "single") else e
        print(target, "den", n.sum())
        for m in (
            "B0",
            "gap240",
            "gap480",
            "gap480.OM",
            "gap480.W6",
            "r50.OM",
            "r50.W6",
            "cap480.OM",
            "blocks.B0",
            "blocks.W6",
            "blocks.OM",
        ):
            key = (
                m + "." + target if target in ("short", "single") else target + "." + m
            )
            if key in rows[0]:
                print(
                    m,
                    info(key).sum(),
                    f"{diff(100 * info(key) / np.maximum(1, n), n > 0):.3f}",
                )


def average_precision(score, lab):
    # Threshold ties are one step, including for float32 inputs.
    ix = order(score)
    end = np.r_[np.flatnonzero(np.diff(score[ix])), len(ix) - 1]
    tp = lab[ix].cumsum()[end]
    return (np.diff(np.r_[0, tp]) * (tp / (end + 1))).sum() / tp[-1]


def point_checks(root, meta):
    ref = {(r["id"], r["system"]): r for r in read(root / "partv_results/series.csv")}
    aps = []
    groups = []
    strata = []
    err = []
    for row in meta:
        if row["pool"] != "E0" or not row["n"]:
            continue
        sid = row["id"]
        key = digest(sid.encode())[:24] + ".npz"
        cut = row["cut"]
        with np.load(root / "series" / key, allow_pickle=False) as f:
            lab = f["label"].ravel()[cut:].astype(int)
        with np.load(root / "e0_scores" / key, allow_pickle=False) as f:
            b, w, l, o = [
                zscale(f[m], cut)
                for m in ("L12_B0", "L6_OM-PERM", "L6_B0", "L12_OM-PERM")
            ]
            raw = f["L12_B0"][cut:]

        def ap(x, lab=lab):
            return average_precision(x, lab)

        a = b[cut:]
        methods = {"B0": ap(raw)}
        methods["B0_max"] = methods["B0"]
        methods["W6"] = ap(w[cut:])
        methods["B0+W6_max"] = ap(np.maximum(a, w[cut:]))
        for v, m in ((w, "W6"), (o, "L12OM"), (l, "L6B0")):
            methods["B0+" + m + "_mean"] = ap(a + v[cut:])
            methods[m] = ap(v[cut:])
            methods[m + ".max"] = ap(np.maximum(a, v[cut:]))
            methods[m + ".min"] = ap(np.minimum(a, v[cut:]))
            methods[m + ".spread"] = ap(np.abs(a - v[cut:]))
            slope = np.cov(b[:cut], v[:cut], ddof=0)[0, 1] / np.var(v[:cut])
            methods[m + ".residual"] = ap(a - slope * v[cut:])
        for name in NAMES:
            err.append(abs(methods[name] - float(ref[sid, name]["AUC-PR"])))
        for size in (15, 60, 120, 240):
            methods["smooth" + str(size)] = ap(
                uniform_filter1d(a, size, mode="nearest")
            )
        for size in (960, 3840):
            bg = uniform_filter1d(a, size, mode="nearest")
            methods["subtract" + str(size)] = ap(a - bg)
            methods["prominence" + str(size)] = ap(a - 0.5 * bg)
        ranks = np.array([rankdata(s[cut:]) / (len(a) + 1) for s in [b, o, w, l]])
        for name, jj in [("same", [0, 1]), ("cross", [0, 2]), ("all", [0, 1, 2, 3])]:
            q = ranks[jj]
            methods[name + ".rank"] = ap(q.mean(0))
            methods[name + ".rankTail"] = ap((-np.log1p(-q)).mean(0))
            methods[name + ".rankMin"] = ap(q.min(0))
            methods[name + ".rankMax"] = ap(q.max(0))
        groups.append(row["group"])
        strata.append(row["stratum"])
        aps.append([v - methods["B0"] for v in methods.values()])
    assert max(err) < 1e-10
    print(
        "AP parity observed",
        len(err),
        f"max abs {max(err):.3g}",
        "over 1e-10",
        sum(e > 1e-10 for e in err),
    )
    groups, strata, aps = map(np.asarray, (groups, strata, aps))
    gg = grouped(aps, groups)
    run = draws(gg)
    avg = gg.mean(0)
    lo, hi = np.quantile(run, [0.025, 0.975], axis=0)
    sd = run.std(0)
    crit = np.quantile((np.abs(run - avg) / np.maximum(sd, 1e-10)).max(1), 0.95)
    print("AP deltas vs B0, paired interval, simultaneous lower, UCR / single / multi")
    for j, m in enumerate(methods):
        cutoffs = [
            grouped(aps[strata == s, j], groups[strata == s]).mean()
            for s in ("UCR", "TSB-SINGLE", "TSB-MULTI")
        ]
        print(
            m,
            *[
                f"{x:.5f}"
                for x in (avg[j], lo[j], hi[j], avg[j] - crit * sd[j], *cutoffs)
            ],
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument(
        "--ledger", type=Path, help="Write per-series metrics to a new file."
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Assertions are required. Do not run with -O.")
    root = args.pack
    with redirect_stdout(io.StringIO()) as log:
        check_dp()
        print("NMS and relaxed oracles vs exhaustive search 250 x 4 passed")
        print("Verified hashes", verify(root))
        links = label_audit(root)
        data = list(load(root))
        e0 = [(r, m) for r, m in data if r["pool"] == "E0"]
        assert len(e0) == 450
        print(
            "E0 replay across 3150 ID-method rows. All starts, hits, normal windows and event indicators match."
        )
        stats(e0, links, "E0")
        point_checks(root, [r for r, _ in e0])
        if len(data) > len(e0):
            assert len(data) == 559
            stats([(r, m) for r, m in data if r["pool"] == "E1"], links, "E1")
            stats(data, links, "E0+E1")
    if args.ledger:
        with args.ledger.open("x", newline="") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "id",
                    "group",
                    "pool",
                    "events",
                    "K",
                    "oracle",
                    "method",
                    "hits",
                    "normal_windows",
                    "repeat_credits",
                    "union",
                ]
            )
            for r, metrics in data:
                for name, cols in metrics.items():
                    w.writerow(
                        [r[z] for z in ("id", "group", "pool", "n", "k", "cap")]
                        + [name, *cols]
                    )
    if args.check:
        assert log.getvalue() == (HERE / "pr123_review8_results.txt").read_text(), (
            "Result mismatch"
        )
        print("Review 8 result reproduced")
    else:
        print(log.getvalue(), end="")


if __name__ == "__main__":
    main()
