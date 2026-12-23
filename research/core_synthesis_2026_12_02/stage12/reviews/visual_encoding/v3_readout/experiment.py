"""Prespecified V3 readouts and event-level checks. No labels enter a readout."""

import numpy as np
import pandas as pd

ARMS = ("L", "G", "H", "S")
ALPHAS = (0.1, 0.01, 0.001)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def vectors(grid, op, device):
    check(
        grid.ndim == 2
        and grid.shape[1] == 225
        and grid.dtype == np.float32
        and np.isfinite(grid).all(),
        "bad patch scores",
    )
    local = op.readout(grid, "V3", device)
    global_view = op.readout(grid, "pano", device)
    coarse = local.reshape(-1, 15, 16).mean(axis=2, dtype=np.float32).repeat(16, axis=1)
    return {
        "L": local,
        "G": global_view,
        "H": (local + global_view) * np.float32(0.5),
        "S": (local + coarse) * np.float32(0.5),
    }


def series_scores(v, t, op):
    return {arm: op.stitch(data, t).astype(np.float32) for arm, data in v.items()}


def intersections(left, right):
    a, b = np.asarray(left, dtype=np.int64).reshape(-1, 2).T
    c, d = np.asarray(right, dtype=np.int64).reshape(-1, 2).T
    return (a[:, None] <= d) & (b[:, None] >= c)


def trace_false_alarms(truth, local, current):
    """Describe overlap only. Disjoint predictions might have shifted in time."""
    original = ~intersections(truth, local).any(axis=0)
    links = intersections(local, current)
    match = intersections(truth, current)
    fp = ~match.any(axis=0)
    covered = links[original]
    touches = covered.any(axis=1)
    still_false = covered[:, fp].any(axis=1)
    return {
        "L_gone": int((~touches).sum()),
        "L_still_false": int(still_false.sum()),
        "L_absorbed": int((touches & ~still_false).sum()),
        "new_disjoint_FP": int((fp & ~links.any(axis=0)).sum()),
        "multi_truth": int((match.sum(axis=0) > 1).sum()),
    }


def counts(truth, detected, smoothed):
    """Closed intervals. A label with multiple matches is one hit but several pairs."""
    a, b = np.asarray(truth, dtype=np.int64).reshape(-1, 2).T
    overlap = intersections(truth, detected)
    hits = overlap.any(axis=1)
    peaks = np.array(
        [start + np.argmax(smoothed[start : end + 1]) for start, end in detected],
        dtype=int,
    )
    exact = ((a[:, None] <= peaks) & (b[:, None] >= peaks)).any(axis=1)
    check(np.all(exact <= hits), "peak outside matched event")
    stat = {
        "TP": int(overlap.sum()),
        "FP": int((~overlap.any(axis=0)).sum()),
        "FN": int((~hits).sum()),
    }
    return stat, hits, exact


def marks(truth, starts, b0, points):
    """Reproduce the previous CONDITIONAL B0-mean diagnostic separately."""
    a, b = np.asarray(truth, dtype=np.int64).reshape(-1, 2).T
    anchors = [s + np.argmax(b0[s : s + 240]) for s in starts]
    flags = {}
    for name, x in {"B0": b0, **points}.items():
        hit = np.zeros(len(a), bool)
        for s, p in zip(starts, anchors, strict=True):
            lo, hi = max(s, p - 16), min(s + 240, p + 17)
            peak = p if name == "B0" else lo + np.argmax(x[lo:hi])
            hit |= (a <= peak) & (peak <= b)
        flags[name] = hit
    return flags


def assess(points, truth, eu, old, base):
    rows, flags = [], {}
    local = {}
    for arm in ARMS:
        if arm not in points:
            continue
        score = points[arm]
        check(np.isfinite(score).all(), "nonfinite score")
        for j, alpha in enumerate(ALPHAS):
            detected, _, smooth = eu.compute_detection_intervals(
                score, alpha, smoothing=True
            )
            c, hit, exact = counts(truth, detected, smooth)
            check(
                c == eu.window_wise_metrics(truth, detected), "upstream count mismatch"
            )
            if arm == "L":
                local[j] = detected
                check(
                    all(v == old[f"{k}{j}"] for k, v in c.items()),
                    f"L parity {base['key']} {alpha}",
                )
            trace = trace_false_alarms(truth, local[j], detected)
            check(
                sum(trace[k] for k in ("L_gone", "L_still_false", "L_absorbed"))
                == old[f"FP{j}"],
                "L FP trace",
            )
            rows.append({**base, "arm": arm, "alpha": alpha, **c, **trace})
            flags[arm, j] = (hit, exact)
    return rows, flags


def event_rows(truth, flags, anchors, base):
    out = []
    for i, (a, b) in enumerate(truth):
        width = b - a + 1
        scope = "one" if width == 1 else "two60" if width <= 60 else "long"
        for j, alpha in enumerate(ALPHAS):
            rec = {**base, "event": i, "scope": scope, "alpha": alpha}
            for arm in ARMS:
                hit, peak = flags[arm, j]
                rec[arm + "_hit"] = int(hit[i])
                rec[arm + "_peak"] = int(peak[i])
            out.append(rec)
    marked = []
    for i, (a, b) in enumerate(truth):
        if b - a + 1 <= 60:
            marked.append(
                {
                    **base,
                    "event": i,
                    "scope": "one" if b == a else "two60",
                    **{arm: int(z[i]) for arm, z in anchors.items()},
                }
            )
    return out, marked


def metrics(t):
    den = 2 * t.TP + t.FP + t.FN
    t["precision"] = t.TP / (t.TP + t.FP)
    t["recall"] = t.TP / (t.TP + t.FN)
    t["F1"] = 2 * t.TP / den.where(den > 0, 1)
    return t


def pool(q):
    t = metrics(
        q.groupby(["dataset", "arm", "alpha"], as_index=False)[["TP", "FP", "FN"]].sum()
    )
    t = t.sort_values(["dataset", "arm", "alpha"], ascending=[True, True, False])
    t["best"] = False
    t.loc[t.groupby(["dataset", "arm"]).F1.idxmax(), "best"] = True
    return t


def changes(df, kinds):
    """One row per group/width/alpha/comparison. Group totals can be added."""
    rows = []
    for (ds, scope, alpha), g in df.groupby(["dataset", "scope", "alpha"]):
        for kind in kinds:
            for arm in ARMS[1:]:
                first = g["L" + kind].to_numpy(bool)
                second = g[arm + kind].to_numpy(bool)
                rows.append(
                    {
                        "dataset": ds,
                        "scope": scope,
                        "alpha": alpha,
                        "type": kind[1:] or "anchor",
                        "arm": arm,
                        "events": len(g),
                        "retained": (first & second).sum(),
                        "lost": (first & ~second).sum(),
                        "gained": (~first & second).sum(),
                        "neither": (~first & ~second).sum(),
                    }
                )
    return pd.DataFrame(rows)


def contrasts(q, order, reps=10000):
    """Within-dataset paired series bootstrap. Re-select alpha on every replicate."""
    rng = np.random.default_rng(20261219)
    all_ds = {}
    arms = [*ARMS, "B0", "ORIG"]
    idx = pd.MultiIndex.from_product([arms, ALPHAS])
    for ds, g in order.groupby("dataset", sort=False):
        keys = g.key.tolist()
        shape = (len(keys), len(arms), 3, 3)
        a = q[q.dataset == ds].set_index(["key", "arm", "alpha"])[["TP", "FP", "FN"]]
        check(a.index.is_unique and len(a) == len(keys) * len(idx), "unbalanced design")
        v = a.reindex(pd.MultiIndex.from_product([keys, arms, ALPHAS])).to_numpy()
        check(np.isfinite(v).all(), "missing cell")
        n = len(keys)
        w = np.zeros((reps + 1, n), dtype=np.int64)
        w[0] = 1
        sample = rng.integers(n, size=(reps, n))
        np.add.at(w[1:], (np.arange(reps)[:, None], sample), 1)
        vals = (w @ v.reshape(shape).reshape(n, -1)).reshape(reps + 1, len(arms), 3, 3)
        tp, fp, fn = vals.transpose(3, 0, 1, 2)
        den = 2 * tp + fp + fn
        all_ds[ds] = (2 * tp / np.maximum(den, 1)).max(axis=2)
    out = []
    yahoo = {"A1", "A2", "A3", "A4"}
    for name, omit in [
        ("ALL", set()),
        ("exA2", {"A2"}),
        ("exA4", {"A4"}),
        ("Yahoo", set(all_ds) - yahoo),
        ("non_Yahoo", yahoo),
    ]:
        kept = [v for k, v in all_ds.items() if k not in omit]
        if not kept:
            continue
        d = np.mean(kept, axis=0)
        for i, j in [
            (2, 0),
            (2, 3),
            (2, 1),
            (1, 0),
            (3, 0),
            (2, 4),
            (2, 5),
            (0, 4),
            (0, 5),
        ]:
            delta = d[:, i] - d[:, j]
            lo, hi = np.quantile(delta[1:], [0.025, 0.975])
            out.append(
                {
                    "subset": name,
                    "left": arms[i],
                    "right": arms[j],
                    "F1_left": d[0, i],
                    "F1_right": d[0, j],
                    "delta": delta[0],
                    "lo": lo,
                    "hi": hi,
                }
            )
    return pd.DataFrame(out)
