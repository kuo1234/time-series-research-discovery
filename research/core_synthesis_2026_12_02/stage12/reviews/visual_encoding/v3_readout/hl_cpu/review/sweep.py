"""Post-hoc sensitivity of whole-interval filters. No change to the registered primary."""

import numpy as np
import pandas as pd

from ledger import SCOPES, union

YAHOO = {"A1", "A2", "A3", "A4"}
NASA = {"MSL", "SMAP"}


def family(d):
    return "Yahoo" if d in YAHOO else "NASA" if d in NASA else "NAB"


def conditions(a):
    return (SCOPES.index(a.span), a.strong_L, a.strong_raw_H)


def score(t, p, n):
    return 2 * t / np.maximum(2 * t + p + n, 1)


def sweep(t, inv, maps, fallback=False):
    raw = t["alarms"].query("alpha==0.1").sort_values("alert")
    a = {k: list(g.itertuples()) for k, g in raw.groupby("key")}
    bins = sorted({conditions(r) for r in raw.itertuples() if not r.CORE})
    assert len(bins) == 11
    core = 1 << len(bins)
    policies = np.arange(core)
    masks = policies | core
    keep = (masks[:, None] & (1 << np.arange(len(bins) + 1))) > 0

    def code(r):
        return len(bins) if r.CORE else bins.index(conditions(r))

    def named(test):
        return sum(1 << i for i, c in enumerate(bins) if test(*c))

    names = {
        "P": core - 1,
        "CORE": 0,
        "HL": named(lambda s, l, h: l),
        "HH": named(lambda s, l, h: h),
        "either": named(lambda s, l, h: l or h),
        "both": named(lambda s, l, h: l and h),
        "not_one": named(lambda s, l, h: s != 0),
        "long": named(lambda s, l, h: s == 2),
        "HL_long": named(lambda s, l, h: l or s == 2),
        "HH_long": named(lambda s, l, h: h or s == 2),
        "either_long": named(lambda s, l, h: l or h or s == 2),
        "both_long": named(lambda s, l, h: (h and l) or s == 2),
    }
    dsets = sorted(inv.dataset.unique())
    strict = t["per_alpha"].query("arm=='H' and alpha<0.1").groupby("dataset").F1.max()
    group = []
    for ds in dsets:
        add = np.zeros((core, 8), int)
        pairbins = np.zeros((len(bins) + 1, 2), int)
        # For each truth, OR together the bits of all supporting alerts.
        # A policy credits that truth at most once, even if it has multiple TP.
        hist = np.zeros((core * 2, 6), int)
        for row in inv[inv.dataset == ds].itertuples():
            alerts = a.get(row.key, [])
            for r in alerts:
                pairbins[code(r)] += [r.pairs, int(not r.pairs)]
            versions, scopes = maps[row.key, 0.1]
            if fallback:
                avail = union(1 << code(r) for r in alerts)
                empty = (masks & avail) == 0
                # No survivors. Restore the complete P alert set for these policies.
                add[empty] += np.array(
                    [
                        sum(x.pairs for x in alerts),
                        sum(x.pairs == 0 for x in alerts),
                        *[
                            (union(edges) & scopes[w]).bit_count()
                            for edges in versions[0]
                            for w in SCOPES
                        ],
                    ]
                )
            prev = None
            for edges, points in versions:
                cur = np.zeros((core, 6), int)
                for event in range(row.events):
                    j = next(
                        j for j, w in enumerate(SCOPES) if scopes[w] & (1 << event)
                    )
                    for offset, links in [(0, edges), (3, points)]:
                        support = union(
                            1 << code(r)
                            for r, mask in zip(alerts, links, strict=True)
                            if mask & (1 << event)
                        )
                        if prev is None:
                            hist[support, j + offset] += 1
                        cur[:, j + offset] += (masks & support) != 0
                if prev is not None:
                    np.testing.assert_array_equal(cur, prev)
                prev = cur
        tp, fp = (keep @ pairbins).T
        totals = np.zeros((core, 6), int)
        for bit in np.flatnonzero(hist.sum(axis=1)):
            totals[(masks & bit) != 0] += hist[bit]
        tp += add[:, 0]
        fp += add[:, 1]
        totals += add[:, 2:]
        fn = hist[:, :3].sum() - totals[:, :3].sum(axis=1)
        f = score(tp, fp, fn)
        group.append(
            pd.DataFrame(
                dict(
                    dataset=ds,
                    policy=policies,
                    TP=tp,
                    FP=fp,
                    FN=fn,
                    F1=f,
                    F1_max=np.maximum(f, strict.at[ds]),
                    **dict(
                        zip(
                            [k + "_" + w for k in ["hit", "peak"] for w in SCOPES],
                            totals.T,
                            strict=True,
                        )
                    ),
                )
            )
        )
    g = pd.concat(group)
    for arm in ["P"] if fallback else ["P", "CORE", "HL", "HH"]:
        d = g[g.policy == names[arm]].set_index("dataset")
        q = t["per_alpha"].query("arm==@arm and alpha==0.1").set_index("dataset")
        e = t["events"].query("alpha==0.1")
        np.testing.assert_array_equal(
            d[["TP", "FP", "FN"]], q.loc[dsets, ["TP", "FP", "FN"]]
        )
        for w in SCOPES:
            for field in ["hit", "peak"]:
                expected = (
                    e[e.scope == w]
                    .groupby("dataset")[arm + "_" + field]
                    .sum()
                    .reindex(dsets, fill_value=0)
                )
                np.testing.assert_array_equal(d[field + "_" + w], expected)

    def pool(frame):
        cols = [
            c for c in frame.columns if c not in ["policy", "dataset", "F1", "F1_max"]
        ]
        return (
            frame.groupby("policy")[cols]
            .sum()
            .join(frame.groupby("policy")[["F1", "F1_max"]].mean())
        )

    q = pool(g)
    q["mark_short"] = q.peak_one + q.peak_two60
    q["hit_short"] = q.hit_one + q.hit_two60
    q["label"] = ["|".join(k for k, v in names.items() if v == i) for i in q.index]
    q["cells"] = [
        " ".join(str(j) for j in range(len(bins)) if i & (1 << j)) for i in q.index
    ]
    q["monotone"] = [
        all(
            not (i & (1 << j)) or i & (1 << k)
            for j, x in enumerate(bins)
            for k, y in enumerate(bins)
            if x[0] == y[0] and x[1] <= y[1] and x[2] <= y[2]
        )
        for i in q.index
    ]
    dec = []
    for i, (w, l, h) in enumerate(bins):
        cell = raw[
            (raw.CORE == 0)
            & (raw.span == SCOPES[w])
            & (raw.strong_L == l)
            & (raw.strong_raw_H == h)
        ]
        dec.append(
            [
                i,
                SCOPES[w],
                l,
                h,
                len(cell),
                (cell.pairs == 0).sum(),
                cell.pairs.sum(),
                cell.short_pairs.sum(),
            ]
        )
    key = pd.DataFrame(
        dec,
        columns=[
            "bit",
            "span",
            "strong_L",
            "strong_raw_H",
            "alerts",
            "FP",
            "TP",
            "short_pairs",
        ],
    )
    # Fix ties by smaller bit mask. Each held-out group only evaluates a rule
    # selected using other groups. Reuses this exposed cohort and the same features.
    folds = []
    for mode in ["same_sample", "dataset", "family"]:
        for ds in dsets:
            ref = (
                g
                if mode == "same_sample"
                else g[g.dataset != ds]
                if mode == "dataset"
                else g[g.dataset.map(family) != family(ds)]
            )
            train = pool(ref)
            for name, ok in [
                ("free", train.index >= 0),
                ("monotone", q.monotone),
                (
                    "cover",
                    train.hit_one + train.hit_two60
                    == train.loc[core - 1, ["hit_one", "hit_two60"]].sum(),
                ),
            ]:
                choice = train.loc[ok, "F1_max"].idxmax()
                record = g[(g.dataset == ds) & (g.policy == choice)].iloc[0].to_dict()
                folds.append(
                    dict(
                        mode=mode,
                        rule=name,
                        train=train.loc[choice, "F1_max"],
                        **record,
                    )
                )
    best = q.F1_max.idxmax()
    detail = g[g.policy.isin(list(names.values()) + [best])].copy()
    return {
        "policies": q.reset_index(),
        "cells": key,
        "folds": pd.DataFrame(folds),
        "policy_groups": detail,
    }
