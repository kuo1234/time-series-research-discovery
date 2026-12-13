"""AP with tie groups, source-group paired summaries, fixed-budget diagnostics."""

import numpy as np
import pandas as pd

from model import ARMS, SEED

COLS = ARMS + ["shuffle_mean"]
PAIRS = [
    ("B4", "B3"),
    ("history_only", "B3"),
    ("surprise_only", "B3"),
    ("B4", "history_only"),
    ("B4", "surprise_only"),
    ("B4", "shuffle_mean"),
    ("B4", "persist"),
    ("B4", "marginal"),
    ("B4", "global_knn"),
    ("B4", "B0"),
    ("B4", "B1"),
    ("B4", "B2"),
    ("B5", "B4"),
    ("B3", "global_knn"),
    ("B3", "B2"),
    ("B1", "B3"),
    ("B4", "transition_alone"),
]


def ap(y, z):
    """Binary noninterpolated AP; undefined in a single-class evaluation unit."""
    if not (y.any() and (~y).any()):
        return np.full(z.shape[1], np.nan)
    order = np.argsort(-z, axis=0, kind="stable")
    v = np.take_along_axis(z, order, axis=0)
    end = np.vstack((v[:-1] != v[1:], np.ones((1, z.shape[1]), bool)))
    tp = np.cumsum(y[order], axis=0)
    prev = np.maximum.accumulate(np.where(end, tp, 0), axis=0)
    change = np.diff(prev, axis=0, prepend=0)
    return (tp * change / np.arange(1, len(y) + 1)[:, None]).sum(axis=0) / y.sum()


def vector(v):
    return dict(zip(COLS, [*v[: len(ARMS)], v[len(ARMS) :].mean()], strict=True))


def summarize(frame, name, dest):
    """Equal series within source, equal source groups, condition on fixed scores."""
    frame = frame.dropna(subset=["B3"])
    g = frame.groupby("group")[COLS].mean()
    n = len(g)
    weight = np.random.default_rng(SEED).multinomial(n, [1 / n] * n, size=10000) / n
    rows = []
    for left, right in PAIRS:
        d = (g[left] - g[right]).to_numpy()
        lo, hi = np.quantile(weight @ d, [0.025, 0.975])
        rows.append(
            {
                "pair": left + "-" + right,
                "n": n,
                "mean": d.mean(),
                "lo": lo,
                "hi": hi,
                "wins": (d > 1e-12).sum(),
                "ties": (abs(d) <= 1e-12).sum(),
                "losses": (d < -1e-12).sum(),
            }
        )
    pd.DataFrame(rows).to_csv(
        dest / (name + "_comparisons.csv"), index=False, float_format="%.8f"
    )
    print(name, len(frame), n, g.mean().round(5).to_dict())
    print(pd.DataFrame(rows).round(5).to_string(index=False))
    return g.mean()


def event_flags(a, b, num_windows, alerts, w):
    """Each contiguous event counts at most once. Score arrives at window end."""
    assert num_windows == len(alerts)
    if len(a) == 0:
        return np.zeros((0, alerts.shape[1]), bool), np.zeros((0, alerts.shape[1]), bool)
    hit = np.vstack([alerts[l // w : (r - 1) // w + 1].any(0) for l, r in zip(a, b, strict=True)])
    by_end = np.vstack([alerts[l // w : r // w].any(0) for l, r in zip(a, b, strict=True)])
    return hit, by_end


def budget(z):
    # Offline diagnostic only. Stable chronological tie-break; no test threshold used online.
    idx = np.argsort(-z, axis=0, kind="stable")
    ans = np.zeros_like(z, dtype=bool)
    np.put_along_axis(ans, idx[: int(np.ceil(len(z) * 0.01))], True, axis=0)
    return ans
