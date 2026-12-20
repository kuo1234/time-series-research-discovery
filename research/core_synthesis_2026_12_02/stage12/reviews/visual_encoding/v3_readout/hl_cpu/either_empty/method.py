"""Unchanged V3 detector, followed by frozen whole-interval decisions."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1])]
import experiment
import rules

PRIMARY = "either_empty"
SCOPES = ["one", "two60", "long"]
ALPHAS = rules.ALPHAS
POINTS = ["H", "L", "G", "B0", "ORIG"]


def union_masks(old):
    return old["HL"] | old["HH"]


def restore(mask):
    if len(mask) and not mask.any():
        return np.ones_like(mask)
    return mask.copy()


def select(ix, smooth, h, local):
    ew, l, old, support = rules.decide(ix, smooth, h, local)
    raw = rules.peaks(h, ix)
    either = union_masks(old)
    ee = restore(either)
    order = np.argsort(-smooth[ew], kind="stable")
    matched = np.zeros(len(either), bool)
    matched[order[: ee.sum()]] = True
    first = either.copy()
    if first.size and not first.any():
        first[order[0]] = True
    length = ix[:, 1] - ix[:, 0]
    masks = {
        **old,
        "either": either,
        PRIMARY: ee,
        "HL_empty": restore(old["HL"]),
        "HH_empty": restore(old["HH"]),
        "RANK_empty": restore(old["RANK"]),
        "matched": matched,
        "wide_empty": restore(either | (length > 60)),
        "top1": first,
        "guard": restore(either | (length > 1)),
    }
    assert matched.sum() == ee.sum() and (old["CORE"] <= ee).all()
    return masks, ew, raw, l, support


def predict(points, eu):
    """Prediction-only. Half-open intervals internally. No truth input."""
    assert set(points) == set(POINTS)
    h, local = points["H"], points["L"]
    assert h.ndim == 1 and all(
        x.shape == h.shape and np.isfinite(x).all() for x in points.values()
    )
    result = {}
    diagnostics = []
    for alpha in ALPHAS:
        methods = {}
        for name in POINTS:
            vec = points[name]
            intervals, _, smooth = eu.compute_detection_intervals(
                vec, alpha, smoothing=True
            )
            ix = np.asarray(intervals, dtype=int).reshape(-1, 2) + [0, 1]
            assert (ix[:, 0] < ix[:, 1]).all() and (ix[:-1, 1] < ix[1:, 0]).all()
            methods[name] = (ix, rules.peaks(smooth, ix))
            if name == "ORIG":
                methods["ORIG_raw"] = (ix, rules.peaks(vec, ix))
            if name != "H":
                continue
            masks, ew, raw, l, support = select(ix, smooth, h, local)
            if alpha != 0.1:
                assert all(v.all() for v in masks.values())
            for k, m in masks.items():
                methods[k] = (ix[m], l[m])
            methods["Hraw"] = (ix, raw)
            m = masks[PRIMARY]
            methods["either_empty_Hraw"] = (ix[m], raw[m])
            margins = [
                np.asarray(x, dtype=float)[p] - rules.threshold(x)
                for x, p in [(smooth, ew), (h, raw), (local, l)]
            ]
            for i, (a, b) in enumerate(ix):
                diagnostics.append(
                    dict(
                        alpha=alpha,
                        alert=i,
                        width=int(b - a),
                        H_minus_ew=int(raw[i] - ew[i]),
                        L_minus_ew=int(l[i] - ew[i]),
                        smooth_margin=float(margins[0][i]),
                        raw_margin=float(margins[1][i]),
                        local_margin=float(margins[2][i]),
                        **{k: int(x[i]) for k, x in {**masks, **support}.items()},
                    )
                )
        assert bool(len(methods["H"][0])) == bool(len(methods[PRIMARY][0]))
        result[alpha] = methods
    return result, diagnostics


def prediction_sha(result):
    obj = [
        [alpha, name, edges.tolist(), marks.tolist()]
        for alpha, block in result.items()
        for name, (edges, marks) in sorted(block.items())
    ]
    return hashlib.sha256(json.dumps(obj, separators=(",", ":")).encode()).hexdigest()


def assess(meta, result, diag, y, eu):
    y = np.asarray(y)
    assert y.dtype == bool and y.shape == (meta["T"],)
    truth = np.flatnonzero(np.diff(np.r_[0, y, 0])).reshape(-1, 2)
    a, b = truth.T
    gold = [(int(u), int(v - 1)) for u, v in truth]
    header = {k: meta[k] for k in ("key", "cohort", "source", "pair")}
    rows, events, alarms = [], [], []
    for alpha, methods in result.items():
        entry = dict(**header, alpha=alpha)
        bits = {}
        counts = {}
        fallback = int(len(methods["H"][0]) > 0 and len(methods["either"][0]) == 0)
        for name, (edges, points) in methods.items():
            u, v = edges.T
            assert (u <= points).all() and (points < v).all()
            overlap = (a[:, None] < v) & (u < b[:, None])
            exact = (a[:, None] <= points) & (points < b[:, None])
            hit = overlap.any(axis=1)
            peak = exact.any(axis=1)
            assert (peak <= hit).all()
            stat = {
                "TP": int(overlap.sum()),
                "FP": int((~overlap.any(axis=0)).sum()),
                "FN": int((~hit).sum()),
            }
            assert stat == eu.window_wise_metrics(
                gold, [(int(i), int(j - 1)) for i, j in edges]
            )
            counts[name] = stat.copy()
            bits[name + "_hit"] = hit
            bits[name + "_peak"] = peak
            widths = b - a
            for scope, mask in [
                ("one", widths == 1),
                ("two60", (widths >= 2) & (widths <= 60)),
                ("short", widths <= 60),
            ]:
                upper = rules.capacity(edges, truth[mask])
                covered = int(hit[mask].sum())
                marked = int(peak[mask].sum())
                assert marked <= upper <= covered
                stat[scope + "_upper"] = upper
                stat[scope + "_covered"] = covered
                stat[scope + "_marked"] = marked
            rows.append(
                {
                    **entry,
                    "arm": name,
                    "T": len(y),
                    "events": len(a),
                    "alerts": len(u),
                    "fallback": fallback,
                    **stat,
                }
            )
            if name == "H":
                log = [{**header, **d} for d in diag if d["alpha"] == alpha]
                assert len(log) == len(u)
                for j, d in enumerate(log):
                    ids = np.flatnonzero(overlap[:, j])
                    d.update(
                        first_event=int(ids[0]) if len(ids) else -1,
                        pairs=int(overlap[:, j].sum()),
                        short_pairs=int((overlap[:, j] & ((b - a) <= 60)).sum()),
                        **{
                            label + "_event": next(
                                (
                                    i
                                    for i, (l, r) in enumerate(truth)
                                    if l <= methods[label][1][j] < r
                                ),
                                -1,
                            )
                            for label in ("H", "P", "Hraw")
                        },
                    )
                alarms.extend(log)
        assert counts["P"] == counts["Hraw"] == counts["H"]
        assert counts[PRIMARY] == counts["either_empty_Hraw"]
        assert counts["ORIG"] == counts["ORIG_raw"]
        assert (bits[PRIMARY + "_hit"] <= bits["H_hit"]).all()
        assert (bits["either_hit"] <= bits[PRIMARY + "_hit"]).all()
        assert counts["either"]["FP"] <= counts[PRIMARY]["FP"] <= counts["H"]["FP"]
        assert (bits[PRIMARY + "_peak"] <= bits["P_peak"]).all()
        assert (bits["either_empty_Hraw_peak"] <= bits["Hraw_peak"]).all()
        if fallback or alpha < 0.1:
            assert counts[PRIMARY] == counts["H"]
        for i, w in enumerate(b - a):
            events.append(
                dict(
                    **entry,
                    event=i,
                    width=w,
                    scope="one" if w == 1 else "two60" if w <= 60 else "long",
                    **{k: int(x[i]) for k, x in bits.items()},
                )
            )
    return rows, events, alarms


def summarize(s, e):
    per = experiment.pool(s.rename(columns={"source": "dataset"}))
    best = per[per.best].groupby("arm").F1.mean()
    fixed = (
        per[per.alpha == 0.1]
        .fillna({"precision": 0.0, "recall": 0.0})
        .groupby("arm")
        .agg(
            F1=("F1", "mean"),
            precision=("precision", "mean"),
            recall=("recall", "mean"),
            FP=("FP", "sum"),
            FN=("FN", "sum"),
        )
    )
    overall = fixed.join(best.rename("F1_max")).reset_index()
    comparisons = []
    targets = [
        PRIMARY,
        "H",
        "P",
        "Hraw",
        "HL",
        "HH_empty",
        "HL_empty",
        "either",
        "matched",
        "top1",
        "wide_empty",
        "guard",
        "either_empty_Hraw",
    ]
    for scope in SCOPES:
        part = e[(e.alpha == 0.1) & (e.scope == scope)]
        for name in targets:
            for ref in ["H", "P", "Hraw", "L", "ORIG", "ORIG_raw", "either"]:
                for kind in ["hit", "peak"]:
                    u = part[ref + "_" + kind].astype(bool)
                    v = part[name + "_" + kind].astype(bool)
                    comparisons.append(
                        [
                            scope,
                            name,
                            ref,
                            kind,
                            len(u),
                            part.source.nunique(),
                            u.sum(),
                            v.sum(),
                            (u & v).sum(),
                            (u & ~v).sum(),
                            (~u & v).sum(),
                            (~u & ~v).sum(),
                        ]
                    )
    edges = pd.DataFrame(
        comparisons,
        columns=[
            "scope",
            "arm",
            "ref",
            "kind",
            "n",
            "sources",
            "before",
            "after",
            "both",
            "lost",
            "gained",
            "neither",
        ],
    )
    return per.rename(columns={"dataset": "source"}), overall, edges


def stability(per):
    """Paired resampling of whole sources. All correlated channels remain together."""
    scores = (
        per[per.best].pivot(index="source", columns="arm", values="F1").sort_index()
    )
    assert not scores.isna().any().any()
    count = len(scores)
    rng = np.random.default_rng(61987124)
    sample = rng.integers(count, size=(10000, count))
    rows = []
    for ref in [
        "ORIG",
        "B0",
        "H",
        "HL",
        "either",
        "HH_empty",
        "HL_empty",
        "matched",
        "RANK_empty",
        "wide_empty",
        "top1",
        "guard",
    ]:
        d = scores[PRIMARY] - scores[ref]
        boot = d.to_numpy()[sample].mean(axis=1)
        lo, hi = np.quantile(boot, [0.025, 0.975])
        for source in [None, *scores.index]:
            x = d if source is None else d.drop(source)
            rows.append(
                [
                    ref,
                    source or "none",
                    len(x),
                    x.mean(),
                    int((x > 0).sum()),
                    int((x == 0).sum()),
                    int((x < 0).sum()),
                    lo if source is None else None,
                    hi if source is None else None,
                ]
            )
    return pd.DataFrame(
        rows,
        columns=[
            "ref",
            "omitted",
            "sources",
            "delta",
            "wins",
            "ties",
            "losses",
            "lo",
            "hi",
        ],
    )
