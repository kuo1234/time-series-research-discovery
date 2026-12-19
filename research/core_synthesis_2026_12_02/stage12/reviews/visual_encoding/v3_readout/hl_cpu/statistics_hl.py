"""Paired, dataset-stratified summaries for the frozen CPU follow-up."""

import numpy as np
import pandas as pd

from rules import ALL, ALPHAS, NEW

PAIRS = (
    [
        ("HL", x)
        for x in ("H", "CORE", "HH", "SHIFT", "RANK", "L", "G", "S", "ORIG", "B0")
    ]
    + [
        (x, "H")
        for x in ("P", "CORE", "HH", "SHIFT", "RANK", "post25", "post50", "post75")
    ]
    + [("H", "L"), ("H", "ORIG"), ("H", "B0")]
)
SCOPES = ("one", "two60", "long")


def summarize(q, e, inv, reps=10000):
    rng = np.random.default_rng(20261219)
    perf = {}
    full = q.set_index(["key", "arm", "alpha"], verify_integrity=True)[
        ["TP", "FP", "FN"]
    ]
    first = q[q.alpha == 0.1].pivot(
        index="key", columns="arm", values=["TP", "FP", "FN"]
    )
    delta = pd.DataFrame(index=first.index)
    for name in ("TP", "FP", "FN"):
        delta[name] = first[name]["HL"] - first[name]["H"]
    diagnostics = []
    for scope in SCOPES:
        part = e[(e.alpha == 0.1) & (e.scope == scope)]
        for kind in ("hit", "peak"):
            for left, right in [
                ("P", "H"),
                ("HL", "H"),
                ("HL", "P"),
                ("HL", "L"),
                ("HL", "CORE"),
                ("HL", "RANK"),
            ]:
                x, y = part[left + "_" + kind], part[right + "_" + kind]
                label = f"{scope}_{kind}_{left}_minus_{right}"
                delta[label] = (
                    (x - y).groupby(part.key).sum().reindex(delta.index, fill_value=0)
                )
    diags = np.zeros((reps + 1, delta.shape[1]))
    for ds, g in inv.groupby("dataset", sort=False):
        n = len(g)
        idx = pd.MultiIndex.from_product([g.key, ALL, ALPHAS])
        v = full.loc[idx].to_numpy(float).reshape(n, -1)
        w = np.zeros((reps + 1, n))
        w[0] = 1
        draws = rng.integers(n, size=(reps, n))
        np.add.at(w[1:], (np.arange(reps)[:, None], draws), 1)
        assert (w.sum(axis=1) == n).all()
        tp, fp, fn = np.moveaxis((w @ v).reshape(reps + 1, len(ALL), 3, 3), -1, 0)
        perf[ds] = (2 * tp / np.maximum(2 * tp + fp + fn, 1)).max(2)
        diags += w @ delta.loc[g.key].to_numpy(float)
    for i, field in enumerate(delta):
        diagnostics.append(
            [field, diags[0, i], *np.quantile(diags[1:, i], [0.025, 0.975])]
        )
    yahoo = {"A1", "A2", "A3", "A4"}
    groups = set(perf)
    result = []
    for name, keep in [
        ("ALL", groups),
        ("Yahoo", yahoo),
        ("non_Yahoo", groups - yahoo),
        ("exA2", groups - {"A2"}),
        ("exA4", groups - {"A4"}),
        ("exArt", groups - {"Art"}),
    ]:
        arr = np.mean([v for ds, v in perf.items() if ds in keep], axis=0)
        for left, right in PAIRS:
            a, b = arr[:, ALL.index(left)], arr[:, ALL.index(right)]
            d = a - b
            result.append(
                [
                    name,
                    left,
                    right,
                    a[0],
                    b[0],
                    d[0],
                    *np.quantile(d[1:], [0.025, 0.975]),
                ]
            )
    return pd.DataFrame(
        result,
        columns=["subset", "left", "right", "F1_left", "F1_right", "delta", "lo", "hi"],
    ), pd.DataFrame(diagnostics, columns=["field", "delta", "lo", "hi"])


def transitions(e):
    rows = []
    for (ds, alpha, scope), g in e.groupby(["dataset", "alpha", "scope"]):
        for arm in NEW:
            for kind in ("hit", "peak"):
                old = g["H_" + kind].to_numpy(bool)
                new = g[arm + "_" + kind].to_numpy(bool)
                rows.append(
                    [
                        ds,
                        alpha,
                        scope,
                        arm,
                        kind,
                        len(g),
                        (old & new).sum(),
                        (old & ~new).sum(),
                        (~old & new).sum(),
                        (~old & ~new).sum(),
                    ]
                )
    return pd.DataFrame(
        rows,
        columns=[
            "dataset",
            "alpha",
            "scope",
            "arm",
            "kind",
            "n",
            "retained",
            "lost",
            "gained",
            "neither",
        ],
    )
