"""Offline DEV probe. A periodic extrapolation is a proxy, not a recorded order."""

import itertools
from math import ceil, floor

import numpy as np
from graph import audit, edge_rows

HISTORY, STEP, LAG = 512, 256, 2
ARMS = {
    "tight": (0.30, False),
    "wide": (0.60, False),
    "shape": (0.60, True),
    "alternate": (0.60, 2),
}
METHODS = ["timeout", "count", "edf", "edit", "match", "strict", "hidden", "extra", "greedy_gap"]


def peaks(y, threshold):
    # Each local peak is known after exactly two subsequent samples.
    v = y[2:-2]
    candidates = (
        np.flatnonzero(
            (v >= threshold) & (v > y[1:-3]) & (v > y[:-4]) & (v >= y[3:-1]) & (v >= y[4:])
        )
        + 2
    )
    keep = []
    for t in candidates:
        if not keep or t - keep[-1] >= 5:
            keep.append(int(t))
    return keep


def fit(history):
    lo, hi = np.quantile(history, [0.1, 0.9])
    scale = float(hi - lo)
    if scale <= 1e-12:
        return None
    options = []
    for sign, threshold in [(1, hi), (-1, -lo)]:
        y = sign * history
        ts = peaks(y, threshold)
        if len(ts) < 9:
            continue
        d = np.diff(ts[-9:])
        p = float(np.median(d))
        support = int((abs(d - p) <= p * 0.20).sum())
        if not (8 <= p <= 64 and support >= 6 and len(y) - ts[-1] <= 1.25 * p):
            continue
        heights = y[ts[-9:]]
        h = float(np.median(heights))
        tol = max(0.25 * scale, 3 * float(np.median(abs(heights - h))))
        # From eight past intervals define a small set of plausible clock rates.
        shift = min(0.03 * p, float(np.median(abs(d - p))) / 2)
        options.append(
            (
                support,
                -float(np.median(abs(d - p))) / p,
                sign,
                threshold,
                p,
                shift,
                ts[-1] - len(y),
                h,
                tol,
            )
        )
    return max(options) if options else None


def solve_block(history, block):
    if len(block) < 64 or not np.isfinite(history).all() or not np.isfinite(block).all():
        return None
    fit_result = fit(history)
    if fit_result is None:
        return None
    _, _, sign, threshold, p, shift, anchor, h, tol = fit_result
    # Exploratory fourth arm: alternating expected pulse amplitudes.
    prior = sign * history
    recent = prior[peaks(prior, threshold)[-8:]]
    amp = np.quantile(prior, 0.90) - np.quantile(prior, 0.10)
    pattern = []
    for v in [recent[1::2], recent[::2]]:
        level = float(np.median(v))
        pattern.append((level, max(0.12 * amp, 3 * float(np.median(abs(v - level))))))
    y = sign * block
    times = peaks(y, threshold)
    rates = sorted({p, p - shift, p + shift})
    # Use the same obligations for both bands and all speeds. No interval
    # crosses a block boundary. Do not use any partially observed deadline.
    slots = [
        i
        for i in range(1, 1 + int((len(block) - anchor) / min(rates)))
        if anchor + (i - 0.60) * min(rates) >= LAG
        and anchor + (i + 0.60) * max(rates) < len(block) - LAG
    ]
    if len(slots) < 2:
        return None
    output = {"period": p, "sign": sign, "modes": len(rates), "arms": {}}
    for key, (width, shape) in ARMS.items():
        runs = []
        for q in rates:
            windows = [
                (ceil(anchor + (i - width) * q), floor(anchor + (i + width) * q)) for i in slots
            ]

            # Fixed amplitude and alternating shape gates. A hole in the
            # original list may disappear when universally invalid columns
            # are deleted, so also count gaps between still-usable responses.
            def ok(i, j, shape=shape):
                if not shape:
                    return True
                center, margin = pattern[slots[i] % 2] if shape == 2 else (h, tol)
                return abs(y[times[j]] - center) <= margin

            rows = edge_rows(windows, times, ok)
            valid = times
            stat = audit(windows, valid, rows)
            used = sorted(set().union(*rows))
            ranks = {v: i for i, v in enumerate(used)}
            stat["active_holes"] = sum(
                bool(row) and ranks[row[-1]] - ranks[row[0]] + 1 > len(row) for row in rows
            )
            runs.append((q, stat, windows, valid, rows))
        primary = next(r for r in runs if r[0] == p)
        stat = primary[1].copy()
        stat["edf_gap_any_mode"] = int(any("greedy_gap" in r[1]["first"] for r in runs))
        stat["order_gap_any_mode"] = int(any("order_gap" in r[1]["first"] for r in runs))
        # An alarm of a given kind requires that all admissible clocks
        # raise that kind. Wait for the last such first alarm.
        stat["first"] = {
            key: max(r[1]["first"][key] for r in runs) + LAG
            for key in METHODS
            if all(key in r[1]["first"] for r in runs)
        }
        if "strict" in stat["first"]:
            _, _, windows, valid, rows = primary
            stat["evidence"] = {"windows": windows, "peaks": valid, "options": rows}
        output["arms"][key] = stat
    return output


def forecast(x):
    records = []
    for start in range(HISTORY, len(x) - 63, STEP):
        y = solve_block(x[start - HISTORY : start], x[start : start + STEP])
        records.append({"start": start, "stop": min(start + STEP, len(x)), "fit": y})
    return records


def area(s):
    s = sorted(s)
    return 240 * bool(s) + sum(min(240, b - a) for a, b in itertools.pairwise(s))


def swap(meta, alerts):
    # Offline single-swap sensitivity. H0 order only, never GT.
    n, k = meta["n"], meta["k"]
    baseline = meta["starts"][:k]
    for t in sorted(alerts):
        center = max(0, min(n - 240, t - 120))
        j = min(
            [60 * (center // 60), min(n - 240, 60 * (center // 60 + 1))],
            key=lambda v: abs(v - center),
        )
        if j in baseline or any(abs(v - j) < 120 for v in baseline[:-1]):
            continue
        if area(baseline[:-1] + [j]) == area(baseline):
            return j
    return None
