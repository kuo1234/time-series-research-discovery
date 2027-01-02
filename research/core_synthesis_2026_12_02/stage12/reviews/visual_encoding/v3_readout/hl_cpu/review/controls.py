"""Additional, retrospective whole-alert rules and a matched random control."""

import numpy as np
import pandas as pd

from ledger import SCOPES, union
from sweep import score


def masks(a):
    # Inputs limited to prediction features. All comparisons are at alpha 0.1.
    either = a.HL.to_numpy(bool) | a.HH.to_numpy(bool)
    long = a.span.eq("long").to_numpy()
    wide = either | long
    rank = a.RANK.to_numpy(bool)
    return {
        "either": either,
        "CORE_empty": a.CORE.to_numpy(bool) | (a.CORE.sum() == 0),
        "RANK_empty": rank | (rank.sum() == 0),
        "SHIFT_empty": a.SHIFT.to_numpy(bool) | (a.SHIFT.sum() == 0),
        "wide": wide,
        "HH_long": a.HH.to_numpy(bool) | long,
        "HL_long": a.HL.to_numpy(bool) | long,
        "HH_empty": a.HH.to_numpy(bool) | (a.HH.sum() == 0),
        "either_empty": either | (either.sum() == 0),
        "wide_HL_empty": wide | (a.HL.sum() == 0),
        "wide_HH_empty": wide | (a.HH.sum() == 0),
        "wide_rank": wide | rank,
        "wide_empty": wide | (wide.sum() == 0),
        "wide_one": wide | (wide.sum() <= 1),
        "wide_no_core": wide | (a.CORE.sum() == 0),
        "HL_empty": a.HL.to_numpy(bool) | (a.HL.sum() == 0),
    }


def controls(t, inv, maps, ref, alt, reps=5000):
    alerts = t["alarms"].query("alpha==0.1").sort_values("alert")
    strict = t["per_alpha"].query("arm=='H' and alpha<0.1").groupby("dataset").F1.max()
    rng = np.random.default_rng(9031)
    counts = []
    random = []
    for ds, g in inv.groupby("dataset"):
        samples = np.zeros((2, reps, 5))
        for r in g.itertuples():
            a = alerts[alerts.key == r.key]
            tests = masks(a[["HL", "HH", "span", "RANK", "CORE", "SHIFT"]])
            versions, scopes = maps[r.key, 0.1]
            pairs = a.pairs.to_numpy()
            names = [k + "_" + w for k in ["hit", "peak"] for w in SCOPES]
            for name, mask in tests.items():
                cols = np.flatnonzero(mask)
                variants = set()
                for v in versions:
                    flags = [union(x[j] for j in cols) for x in v]
                    variants.add(
                        tuple(
                            (x & scopes[w]).bit_count() for x in flags for w in SCOPES
                        )
                    )
                assert len(variants) == 1, (name, r.key, variants)
                nums = variants.pop()
                counts.append(
                    [
                        r.key,
                        ds,
                        name,
                        0.1,
                        pairs[cols].sum(),
                        (pairs[cols] == 0).sum(),
                        r.events - sum(nums[:3]),
                        *nums,
                    ]
                )
            # Same number of additions as the >60 rule on this series. Select
            # uniformly without replacement from rejections of the "either" rule.
            candidates = np.flatnonzero(~tests["either"])
            k = int((tests["wide"] & ~tests["either"]).sum())
            draw = np.tile(tests["either"], (reps, 1))
            if k:
                selected = np.argsort(rng.random((reps, len(candidates))), axis=1)[
                    :, :k
                ]
                draw[np.arange(reps)[:, None], candidates[selected]] = True
            idx = np.arange(1 << r.events)
            pop = np.array([i.bit_count() for i in idx])
            measures = []
            for edges, points in versions:

                def credit(values, draw=draw):
                    return np.bitwise_or.reduce(
                        np.where(draw, np.array(values, dtype=int), 0), axis=1
                    )

                hit = credit(edges)
                peak = credit(points)
                measures.append(
                    np.stack(
                        [
                            r.events - pop[hit],
                            pop[hit & scopes["short"]],
                            pop[peak & scopes["short"]],
                        ],
                        axis=1,
                    )
                )
            # Ambiguous rows: keep both per-draw bounds, never select a convenient match.
            bounds = np.stack(measures)
            samples[:, :, :2] += draw @ np.stack([pairs, pairs == 0], axis=1)
            samples[0, :, 2:] += bounds.min(0)
            samples[1, :, 2:] += bounds.max(0)
        random.append(
            (
                samples,
                np.maximum(score(*np.moveaxis(samples[:, :, :3], 2, 0)), strict.at[ds]),
            )
        )
    summary = np.concatenate(
        [
            sum(z[0] for z in random),
            np.mean([z[1] for z in random], axis=0)[:, :, None],
        ],
        axis=2,
    )
    summary.sort(axis=0)
    q = pd.DataFrame(
        counts, columns=["key", "dataset", "arm", "alpha", "TP", "FP", "FN", *names]
    )
    ds = (
        q.groupby(["dataset", "arm"], as_index=False)
        .sum(numeric_only=True)
        .drop(columns="alpha")
    )
    ds["F1"] = score(ds.TP, ds.FP, ds.FN)
    ds["F1_max"] = np.maximum(ds.F1, ds.dataset.map(strict))
    for label, mask in [
        ("either", 1910),
        ("wide", 2038),
        ("HL_long", 2020),
        ("HH_long", 2006),
    ]:
        comp = ref[ref.policy == mask].set_index("dataset")
        value = ds[ds.arm == label].set_index("dataset").drop(columns="arm")
        np.testing.assert_allclose(value, comp.loc[value.index, value.columns])
    for label, mask in [
        ("either_empty", 1910),
        ("wide_empty", 2038),
        ("HL_empty", 1636),
        ("HH_empty", 1366),
    ]:
        comp = alt[alt.policy == mask].set_index("dataset")
        value = ds[ds.arm == label].set_index("dataset").drop(columns="arm")
        np.testing.assert_allclose(value, comp.loc[value.index, value.columns])
    placebo = pd.concat(
        [
            pd.DataFrame(
                {
                    "bound": tag,
                    "field": ["TP", "FP", "FN", "hit_short", "mark_short", "F1_max"],
                    "mean": val.mean(0),
                    "lo": np.quantile(val, 0.025, axis=0),
                    "hi": np.quantile(val, 0.975, axis=0),
                }
            )
            for tag, val in zip(["low", "high"], summary, strict=True)
        ]
    )
    return q, ds, placebo
