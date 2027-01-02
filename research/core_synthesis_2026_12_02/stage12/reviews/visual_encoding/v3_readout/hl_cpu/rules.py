"""Frozen H interval filters. Candidate selection never receives annotations."""

import numpy as np
from scipy.special import ndtri

NEW = ("P", "CORE", "HL", "HH", "SHIFT", "RANK")
BASE = ("L", "G", "H", "S", "post25", "post50", "post75")
ALL = (*BASE, *NEW, "B0", "ORIG")
ALPHAS = (0.1, 0.01, 0.001)


def threshold(x):
    a = np.asarray(x, dtype=np.float64)
    return a.mean() + ndtri(1 - 0.01) * a.std(ddof=0)


def peaks(x, ix):
    # Right-open H intervals, ties broken by the first occurrence.
    return np.array([a + int(np.argmax(x[a:b])) for a, b in ix], dtype=int)


def decide(ix, smoothed, h, local):
    """For an H alert keep its entire original extent or discard it entirely."""
    assert smoothed.shape == h.shape == local.shape and local.ndim == 1
    assert np.isfinite([smoothed, h, local]).all()
    assert ix.shape == (len(ix), 2) and np.all(ix[:, 0] < ix[:, 1])
    assert (
        (ix >= 0).all()
        and (ix[:, 1] <= len(h)).all()
        and (ix[1:, 0] >= ix[:-1, 1]).all()
    )
    main = peaks(smoothed, ix)
    loc = peaks(local, ix)
    raw = peaks(h, ix)
    shifted = np.roll(local, len(local) // 2)
    z = threshold(local)
    level = smoothed[main]
    core = level > threshold(smoothed)
    support = local[loc].astype(float) > z
    h_support = h[raw].astype(float) > threshold(h)
    shifted_support = shifted[peaks(shifted, ix)].astype(float) > z
    primary = core | support
    ranked = np.zeros(len(ix), bool)
    ranked[np.argsort(-level, kind="stable")[: primary.sum()]] = True
    keep = {
        "P": np.ones(len(ix), bool),
        "CORE": core,
        "HL": primary,
        "HH": core | h_support,
        "SHIFT": core | shifted_support,
        "RANK": ranked,
    }
    assert ranked.sum() == primary.sum() and all(
        (core <= a).all() for a in keep.values()
    )
    return (
        main,
        loc,
        keep,
        {"strong_L": support, "strong_raw_H": h_support, "shift_L": shifted_support},
    )


def assess(header, truth, ix, main, loc, keep, support, evaluator):
    """Only here may labels be joined to already computed choices."""
    rows, events, ledger = [], [], []
    a, b = truth.T
    start, end = ix.T
    width = b - a
    intersect = (a[:, None] < end) & (start < b[:, None])
    marked = (a[:, None] <= loc) & (loc < b[:, None])
    assert (marked <= intersect).all()
    baseline = (a[:, None] <= main) & (main < b[:, None])
    flags = {"H_hit": intersect.any(1), "H_peak": baseline.any(1)}
    closed = [(int(l), int(r - 1)) for l, r in truth]
    for name, mask in keep.items():
        selected = intersect[:, mask]
        hit = selected.any(1)
        exact = marked[:, mask].any(1)
        stat = {
            "TP": int(selected.sum()),
            "FP": int((~selected.any(0)).sum()),
            "FN": int((~hit).sum()),
        }
        expected = evaluator.window_wise_metrics(
            closed, [(int(l), int(r - 1)) for l, r in ix[mask]]
        )
        assert stat == expected
        rows.append({**header, "arm": name, **stat})
        flags[name + "_hit"] = hit
        flags[name + "_peak"] = exact
        assert (hit <= flags["H_hit"]).all() and (exact <= hit).all()
        assert (exact <= flags["P_peak"]).all()
    for i, length in enumerate(width):
        scope = "one" if length == 1 else "two60" if length <= 60 else "long"
        events.append(
            {
                **header,
                "event": i,
                "scope": scope,
                **{n: int(v[i]) for n, v in flags.items()},
            }
        )
    for j, length in enumerate(end - start):
        overlaps = intersect[:, j]
        ledger.append(
            {
                **header,
                "alert": j,
                "span": "one" if length == 1 else "two60" if length <= 60 else "long",
                "pairs": int(overlaps.sum()),
                "short_pairs": int((overlaps & (width <= 60)).sum()),
                "H_exact": int(baseline[:, j].any()),
                "L_exact": int(marked[:, j].any()),
                **{k: int(v[j]) for k, v in {**keep, **support}.items()},
            }
        )
    return rows, events, ledger


def capacity(edges, truth):
    """Maximum distinct labels markable by one point per retained alert.

    Both lists are disjoint and ordered internally. A crossing match is
    impossible. Match the first intersecting pair, otherwise advance the list
    that ends first. For an intersecting pair an optimum can always use that
    pair by exchanging at most one match.
    """
    i = j = n = 0
    while i < len(edges) and j < len(truth):
        if edges[i, 1] <= truth[j, 0]:
            i += 1
        elif truth[j, 1] <= edges[i, 0]:
            j += 1
        else:
            i += 1
            j += 1
            n += 1
    return n


def ceilings(info, truth, ix, keep, flags, events):
    """Post-hoc geometry checks. Never used to place markers or select alerts."""
    assert (truth[:-1, 1] <= truth[1:, 0]).all() and (truth[:, 1] > truth[:, 0]).all()
    width = truth[:, 1] - truth[:, 0]
    old = np.asarray([r["peak"] for r in flags if r["arm"] == "L"], bool)
    lost = old & ~np.asarray([r["H_peak"] for r in events], bool)
    both = width <= 60
    rows = []
    for name in ("P", "HL"):
        selected = ix[keep[name]]
        hit = np.asarray([r[name + "_hit"] for r in events], bool)
        exact = np.asarray([r[name + "_peak"] for r in events], bool)
        for scope, mask in [
            ("one", width == 1),
            ("two60", (width > 1) & both),
            ("short", both),
            ("lost_short", lost & both),
        ]:
            upper = capacity(selected, truth[mask])
            observed = int((mask & exact).sum())
            covered = int((mask & hit).sum())
            assert observed <= upper <= covered
            rows.append(
                {
                    **info,
                    "arm": name,
                    "scope": scope,
                    "events": int(mask.sum()),
                    "covered": covered,
                    "upper": upper,
                    "exact": observed,
                }
            )
    return rows
