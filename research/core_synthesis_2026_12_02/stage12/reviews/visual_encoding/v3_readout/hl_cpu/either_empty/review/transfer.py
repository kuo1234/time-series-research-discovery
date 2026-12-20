"""Post-hoc transfer of all 4096 previous filters. No deployment selection."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from audit import BASE, EE, read

OLD = BASE.parent / "review" / "tables"


def sweep(tables):
    s = tables["series"].query("cohort=='external' and alpha==.1 and arm=='H'")
    a = tables["alarms"].query("cohort=='external' and alpha==.1")
    e = tables["events"].query("cohort=='external' and alpha==.1")
    assert a.width.min() > 1
    bins = pd.read_csv(OLD / "cells.csv")
    codes = {(r.span, r.strong_L, r.strong_raw_H): r.bit for r in bins.itertuples()}
    old = pd.concat(
        [
            pd.read_csv(OLD / (prefix + "policies.csv")).assign(fallback=i)
            for i, prefix in enumerate(["", "fallback_"])
        ],
        ignore_index=True,
    )
    masks = old.policy.to_numpy()
    ifempty = old.fallback.to_numpy(bool)
    strict = (
        tables["per_alpha"]
        .query("cohort=='external' and arm=='H' and alpha<.1")
        .groupby("source")
        .F1.max()
    )
    out = old[["policy", "fallback", "label", "F1_max"]].rename(
        columns={"F1_max": "paper11"}
    )
    totals = np.zeros((len(old), 7), int)
    all_keep = []
    for source, g in s.groupby("source"):
        acc = np.zeros_like(totals)
        for r in g.itertuples():
            aa = a[a.key == r.key].sort_values("alert")
            truth = e[e.key == r.key].sort_values("event")
            tag = np.array(
                [
                    -1
                    if v.CORE
                    else codes[
                        (
                            "long" if v.width > 60 else "two60",
                            v.strong_L,
                            v.strong_raw_H,
                        )
                    ]
                    for v in aa.itertuples()
                ],
                int,
            )
            sel = (tag < 0) | ((masks[:, None] & (1 << np.maximum(tag, 0))) != 0)
            sel[ifempty & ~sel.any(1)] = True
            all_keep.append(sel)
            pairs = aa.pairs.to_numpy()
            acc[:, 0] += sel @ pairs
            acc[:, 1] += sel @ (pairs == 0).astype(int)
            for i, v in enumerate(truth.itertuples()):
                idx = aa.first_event.to_numpy()
                hit = sel[:, (idx <= i) & (idx + pairs > i)].any(1)
                acc[:, 2] += ~hit
                if v.width <= 60:
                    acc[:, 3 + int(v.width > 1)] += hit
                    acc[:, 5 + int(v.width > 1)] += sel[
                        :, aa.P_event.to_numpy() == i
                    ].any(1)
        tp, fp, fn = acc[:, :3].T
        out[source] = np.maximum(2 * tp / (2 * tp + fp + fn), strict[source])
        totals += acc
    selection = np.packbits(np.concatenate(all_keep, axis=1), axis=1)
    out["distinct_id"] = np.unique(selection, axis=0, return_inverse=True)[1].ravel()
    out["external"] = out[sorted(s.source.unique())].mean(axis=1)
    out[["TP", "FP", "FN", "one", "two60", "one_peak", "two60_peak"]] = totals
    out["short"] = out.one + out.two60
    out["marked"] = out.one_peak + out.two60_peak
    for label, reset, name in [
        ("P", 0, "H"),
        ("either", 1, EE),
        ("either_long", 1, "wide_empty"),
    ]:
        r = out[(out.label == label) & (out.fallback == reset)].iloc[0]
        q = tables["overall"].query("cohort=='external' and arm==@name").iloc[0]
        assert np.isclose(r.external, q.F1_max) and r.FP == q.FP and r.FN == q.FN
    return out


if __name__ == "__main__":
    _, d = read(Path(sys.argv[1]))
    t = sweep(d)
    path = Path(sys.argv[2])
    t.to_csv(path, index=False, float_format="%.10g")
    print("all, unique masks", len(t), t.distinct_id.nunique())
    print(
        "descriptive rank correlation over configurations",
        spearmanr(t.paper11, t.external).statistic,
    )
    for k, q in [
        ("all", t),
        ("old>=61.2", t[t.paper11 >= 0.612]),
        ("no short loss", t[t.short == 170]),
        ("FP<=102", t[t.FP <= 102]),
    ]:
        print(
            k,
            len(q),
            q.distinct_id.nunique(),
            q.external.min(),
            q.external.max(),
            q.FP.min(),
        )
        print(
            q.nlargest(1, "external")[
                [
                    "policy",
                    "fallback",
                    "label",
                    "paper11",
                    "external",
                    "FP",
                    "FN",
                    "short",
                    "marked",
                ]
            ].to_string(index=False)
        )
