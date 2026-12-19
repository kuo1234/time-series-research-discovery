"""Audit submitted outcomes, then keep exploratory comparisons separate."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from audit import AX, METRICS, PLAN, eq, pool, same, transitions, verify
from controls import controls
from ledger import FILTERS, SCOPES
from sweep import YAHOO, score, sweep

EXTRA = [
    "either",
    "HL_empty",
    "HH_empty",
    "either_empty",
    "wide",
    "wide_empty",
    "HH_long",
    "HL_long",
]
REPS = 10000
PAIR = [
    "H",
    "HL",
    "L",
    "ORIG",
    "B0",
    "either_empty",
    "HL_empty",
    "HH_empty",
    "wide",
    "G",
]


def direct(t, q):
    # Check the fallback results using the pre-existing event flags alone
    # and original alert masks. No overlap reconstruction in this calculation.
    a = t["alarms"].query("alpha==0.1").copy()
    e = t["events"].query("alpha==0.1").copy()
    for name, bits in [
        ("either", ["HL", "HH"]),
        ("CORE_empty", ["CORE"]),
        ("SHIFT_empty", ["SHIFT"]),
        ("RANK_empty", ["RANK"]),
        ("HL_empty", ["HL"]),
        ("HH_empty", ["HH"]),
        ("either_empty", ["HL", "HH"]),
    ]:
        keep = a[bits].any(axis=1)
        empty = keep.groupby(a.key).sum().eq(0)
        restore = empty[empty].index if name.endswith("_empty") else []
        sel = a[keep | a.key.isin(restore)]
        totals = (
            sel.assign(FP=sel.pairs == 0)
            .groupby("key")
            .agg(TP=("pairs", "sum"), FP=("FP", "sum"))
        )
        target = q[q.arm == name].set_index("key")
        eq(totals.reindex(target.index, fill_value=0), target[["TP", "FP"]])
        for field in ["hit", "peak"]:
            values = e[[arm + "_" + field for arm in bits]].max(axis=1)
            e[name + "_" + field] = values.where(~e.key.isin(restore), e["P_" + field])
            by = (
                e.groupby(["key", "scope"])[name + "_" + field]
                .sum()
                .unstack(fill_value=0)
            )
            eq(
                by.reindex(target.index, fill_value=0)[SCOPES],
                target[[field + "_" + w for w in SCOPES]],
            )
        fn = (1 - e[name + "_hit"]).groupby(e.key).sum()
        eq(fn.reindex(target.index, fill_value=0), target.FN)
    return e


def mark_switch(t):
    # Never condition selection on true width. The submitted raw-peak table
    # permits series-level, not per-alert, switches on the fixed H interval set.
    long_keys = t["alarms"].query("alpha==0.1 and span=='long'").key
    x = (
        t["paired_marks"]
        .query("alpha==0.1 and arm=='H' and mark in ['raw','local']")
        .pivot(index=["key", "dataset", "scope"], columns="mark", values="exact")
        .reset_index()
    )
    x["observed_long"] = x.key.isin(long_keys)
    x["switch"] = np.where(x.observed_long, x.local, x.raw)
    x["reverse"] = np.where(x.observed_long, x.raw, x.local)
    return x


def diagnostic(t, e, inv, q):
    base = (
        t["series"]
        .query("alpha==0.1")
        .pivot(index="key", columns="arm", values=METRICS)
    )
    diffs = {c: base[c].HL - base[c].H for c in METRICS}
    for arm in ["HL_empty", "either_empty", "wide"]:
        alt = q[q.arm == arm].set_index("key")
        for c in METRICS:
            diffs[c + "_" + arm + "_minus_H"] = alt[c] - base[c].H
    m = t["paired_marks"].query("alpha==0.1").copy()
    m["item"] = m.arm + "_" + m.mark
    for w in SCOPES:
        g = e[e.scope == w]
        for kind in ["hit", "peak"]:
            for left, right in [
                ("P", "H"),
                ("HL", "H"),
                ("HL", "P"),
                ("HL", "L"),
                ("HL", "CORE"),
                ("HL", "RANK"),
                ("P", "L"),
                ("either_empty", "H"),
                ("either_empty", "P"),
                ("either_empty", "L"),
            ]:
                diffs[f"{w}_{kind}_{left}_minus_{right}"] = (
                    (g[left + "_" + kind] - g[right + "_" + kind]).groupby(g.key).sum()
                )
    for w in [*SCOPES, "short", "two60_exA2", "non_Yahoo"]:
        if w == "short":
            g = m[m.scope != "long"]
        elif w == "two60_exA2":
            g = m[(m.scope == "two60") & (m.dataset != "A2")]
        elif w == "non_Yahoo":
            g = m[(m.scope != "long") & ~m.dataset.isin(YAHOO)]
        else:
            g = m[m.scope == w]
        a = g.groupby(["key", "item"]).exact.sum().unstack()
        for left, right in [
            ("H_raw", "H_local"),
            ("H_local", "L_raw"),
            ("H_raw", "L_raw"),
            ("H_raw", "H_ewma"),
            ("H_local", "H_local16"),
            ("H_raw", "S_raw"),
            ("H_local", "H_symmetric"),
        ]:
            diffs[f"{w}_{left}_minus_{right}"] = a[left] - a[right]
    sw = mark_switch(t)
    for name, g in [
        ("short", sw[sw.scope != "long"]),
        ("short_exA2", sw[(sw.scope != "long") & (sw.dataset != "A2")]),
    ]:
        for right in ["raw", "local", "reverse"]:
            diffs[name + "_switch_minus_" + right] = (
                (g.switch - g[right]).groupby(g.key).sum()
            )
    return pd.DataFrame(diffs).reindex(inv.key).fillna(0)


def boot(t, s, inv, delta):
    rng = np.random.default_rng(20261219)
    arms = sorted(s.arm.unique())
    cnt = s.set_index(["key", "arm", "alpha"], verify_integrity=True)[METRICS]
    perf = {}
    diagnostics = np.zeros((REPS + 1, len(delta.columns)))
    for ds, part in inv.groupby("dataset", sort=False):
        n = len(part)
        draws = rng.integers(n, size=(REPS, n))
        weight = np.vstack(
            [
                np.ones(n),
                np.apply_along_axis(
                    lambda a, n=n: np.bincount(a, minlength=n), 1, draws
                ),
            ]
        )
        idx = pd.MultiIndex.from_product([part.key, arms, AX])
        raw = cnt.reindex(idx).to_numpy().reshape(n, -1)
        v = (weight @ raw).reshape(REPS + 1, len(arms), 3, 3)
        perf[ds] = score(*np.moveaxis(v, -1, 0))
        diagnostics += weight @ delta.loc[part.key].to_numpy()
    diag = pd.DataFrame(
        {
            "field": delta.columns,
            "delta": diagnostics[0],
            "lo": np.quantile(diagnostics[1:], 0.025, axis=0),
            "hi": np.quantile(diagnostics[1:], 0.975, axis=0),
        }
    )
    same(diag[diag.field.isin(t["diagnostics"].field)], t["diagnostics"], ["field"])
    pairs = set(zip(t["contrasts"].left, t["contrasts"].right, strict=True))
    pairs.update(
        (a, b)
        for a in EXTRA
        for b in ["H", "HL", "ORIG", "B0", "G", "HH_empty", "wide"]
        if a != b
    )
    pairs.update(
        (a, b)
        for a in ["HL_empty", "either_empty"]
        for b in ["HL_empty", "CORE_empty", "SHIFT_empty", "RANK_empty", "either"]
        if a != b
    )
    all_ds = set(perf)
    groups = {
        "ALL": all_ds,
        "Yahoo": YAHOO,
        "non_Yahoo": all_ds - YAHOO,
        **{"ex" + ds: all_ds - {ds} for ds in sorted(all_ds)},
    }
    rows = []
    for subset, include in groups.items():
        arr = np.stack([v for ds, v in perf.items() if ds in include])
        for mode, X in [
            ("max", arr.max(axis=3).mean(axis=0)),
            ("fixed", arr[:, :, :, 0].mean(axis=0)),
        ]:
            for left, right in sorted(pairs):
                a, b = X[:, arms.index(left)], X[:, arms.index(right)]
                lo, hi = np.quantile((a - b)[1:], [0.025, 0.975])
                rows.append(
                    [mode, subset, left, right, a[0], b[0], a[0] - b[0], lo, hi]
                )
    ci = pd.DataFrame(rows, columns=["mode", *t["contrasts"].columns])
    keys = ["subset", "left", "right"]
    ref = t["contrasts"]
    same(
        ci[ci["mode"] == "max"].drop(columns="mode").merge(ref[keys], on=keys),
        ref,
        keys,
    )
    print("Verified all 126 paired F1 contrasts and 39 diagnostics", flush=True)
    return ci, diag


def coverage(t, e):
    stats = []
    for alpha, g in t["events"].groupby("alpha"):
        if alpha == 0.1:
            g = e
        for (ds, w), part in g.groupby(["dataset", "scope"]):
            for arm in ["L", "H", "G", "S", *FILTERS] + (
                [
                    "either",
                    "HL_empty",
                    "HH_empty",
                    "either_empty",
                    "CORE_empty",
                    "SHIFT_empty",
                    "RANK_empty",
                ]
                if alpha == 0.1
                else []
            ):
                stats.append(
                    [
                        ds,
                        alpha,
                        w,
                        arm,
                        len(part),
                        part[arm + "_hit"].sum(),
                        part[arm + "_peak"].sum(),
                    ]
                )
    return pd.DataFrame(
        stats, columns=["dataset", "alpha", "scope", "arm", "events", "hit", "peak"]
    )


def trace(t, e):
    x = e[e.scope != "long"].copy()
    x["from_L"] = np.select(
        [x.L_peak.eq(1) & x.H_peak.eq(1), x.L_peak.eq(1), x.H_peak.eq(1)],
        ["both", "only_L", "only_H"],
        default="neither",
    )
    fields = [
        "H_hit",
        "P_peak",
        "HL_hit",
        "HL_peak",
        "either_empty_hit",
        "either_empty_peak",
    ]
    a = t["alarms"].query("alpha==0.1").copy()
    a["block"] = np.select(
        [a.CORE == 1, a.HL == 1], ["core", "L_support"], default="dropped"
    )
    a["FP"] = a.pairs.eq(0)
    a["TP"] = a.pairs
    a["n"] = 1
    return {
        "lineage": x.assign(n=1)
        .groupby(["scope", "from_L"], as_index=False)[["n", *fields]]
        .sum(),
        "alarm_flow": a.groupby(
            ["dataset", "block", "span", "strong_raw_H"], as_index=False
        )[["n", "FP", "TP", "short_pairs", "H_exact", "L_exact"]].sum(),
        "pairs_H": transitions(
            e, ["scope", "dataset"], "H", [*FILTERS, "either_empty", "HL_empty"]
        ),
        "pairs_L": transitions(
            e, ["scope", "dataset"], "L", ["P", "H", "HL", "either_empty", "HL_empty"]
        ),
    }


def totals(p):
    return p.groupby(["arm", "alpha"], as_index=False).agg(
        F1=("F1", "mean"),
        precision=("precision", "mean"),
        groups=("precision", "count"),
        recall=("recall", "mean"),
        TP=("TP", "sum"),
        FP=("FP", "sum"),
        FN=("FN", "sum"),
    )


def limits(t, p, a):
    sub = p.query("alpha==0.1").set_index(["arm", "dataset"])
    h, hl = sub.loc["H"], sub.loc["HL"]
    out = h[METRICS].copy()
    out[["d", "f", "n"]] = (h[METRICS] - hl[METRICS]) * [1, 1, -1]
    out["margin"] = out.TP * (out.f - out.n) - out.d * (out.FP + out.FN)
    out["delta_fixed"] = hl.F1 - h.F1
    assert np.sign(out.margin).equals(np.sign(out.delta_fixed).astype(int))
    out["floor_FP"] = sub.loc["CORE"].FP
    out["upper_fixed"] = score(out.TP, out.floor_FP, out.FN)
    strict = p.query("arm=='H' and alpha<0.1").groupby("dataset").F1.max()
    out["upper_max"] = np.maximum(out.upper_fixed, strict)
    out["no_FP_after_HL"] = np.maximum(score(hl.TP, 0, hl.FN), strict)
    sums = a.groupby("key")[["HL", "HH"]].sum()
    for name, selection in [
        ("HL", sums.HL.eq(0)),
        ("either", (sums.HH + sums.HL).eq(0)),
    ]:
        subset = a[a.key.isin(sums[selection].index)]
        add = (
            subset.assign(FP=subset.pairs.eq(0))
            .groupby("dataset")
            .agg(series=("key", "nunique"), FP=("FP", "sum"), TP=("pairs", "sum"))
        )
        out = out.join(add.add_prefix(name + "_empty_")).fillna(0)
    return out.reset_index()


def sensitivities(s, inv):
    cases = {
        "full": inv,
        "dedup_first": inv.drop_duplicates("input_sha"),
        "dedup_last": inv.drop_duplicates("input_sha", keep="last"),
        "no_duplicate": inv[~inv.duplicated("input_sha", False)],
        "no_known": inv[~inv.known],
    }
    rows = []
    for label, d in cases.items():
        frame = pool(s[s.key.isin(d.key)])
        for arm, u in frame.groupby("arm"):
            rows.append(
                [
                    label,
                    arm,
                    len(d),
                    d.dataset.nunique(),
                    u[u.best].F1.mean(),
                    u[u.alpha == 0.1].F1.mean(),
                ]
            )
    return pd.DataFrame(
        rows, columns=["subset", "arm", "series", "groups", "max", "fixed"]
    )


def main(root, out):
    t, inv, maps = verify(root)
    z = sweep(t, inv, maps)
    extra = sweep(t, inv, maps, True)
    q, g, placebo = controls(t, inv, maps, z["policy_groups"], extra["policy_groups"])
    z.update({"fallback_" + k: v for k, v in extra.items() if k != "cells"})
    both = pd.concat(
        [z["folds"].assign(fallback=0), extra["folds"].assign(fallback=1)],
        ignore_index=True,
    )
    ids = both.groupby(["mode", "rule", "dataset"]).train.idxmax()
    z["joint_folds"] = both.loc[ids]
    e = direct(t, q)
    z.update(trace(t, e))
    z.update({"length_random": placebo, "context": g, "events": coverage(t, e)})
    s = t["series"]
    strict = s[(s.alpha < 0.1) & (s.arm == "H")]
    all_rows = pd.concat(
        [s, q[s.columns], *[strict.assign(arm=n) for n in q.arm.unique()]],
        ignore_index=True,
    )
    p = pool(all_rows)
    z["fixed"] = totals(p)
    z["per_alpha"] = p
    z["max"] = (
        p[p.best].pivot(index="dataset", columns="arm", values="F1").reset_index()
    )
    z["at_H"] = p.merge(
        p[(p.arm == "H") & p.best][["dataset", "alpha"]], on=["dataset", "alpha"]
    )[["dataset", "arm", "alpha", "F1"]]
    z["sensitivity"] = sensitivities(all_rows, inv)
    z["limits"] = limits(t, p, t["alarms"].query("alpha==0.1"))
    z["ceilings"] = (
        t["ceilings"]
        .groupby(["alpha", "arm", "scope"], as_index=False)[
            ["events", "covered", "upper", "exact"]
        ]
        .sum()
    )
    sw = mark_switch(t)
    z["switch"] = sw.groupby(["dataset", "scope", "observed_long"], as_index=False)[
        ["local", "raw", "switch", "reverse"]
    ].sum()
    oracle = sw[sw.scope != "long"].groupby(["dataset", "key"])[["local", "raw"]].sum()
    z["mark_budget"] = (
        oracle.assign(
            oracle=oracle.max(axis=1),
            raw_wins=oracle.raw > oracle.local,
            local_wins=oracle.local > oracle.raw,
        )
        .groupby(level=0)
        .sum()
        .reset_index()
    )
    z["marks"] = (
        t["peaks"]
        .groupby(["arm", "scope", "alpha", "mark"], as_index=False)[
            ["events", "hit", "exact", "gained", "lost"]
        ]
        .sum()
    )
    z["markers_by_group"] = t["peaks"].query("alpha==0.1 and arm=='H'")
    z["ambiguity"] = (
        pd.DataFrame(
            [(alpha, len(v[0])) for (_, alpha), v in maps.items()],
            columns=["alpha", "solutions"],
        )
        .groupby(["alpha", "solutions"])
        .size()
        .reset_index(name="series")
    )
    z["paired"], z["diagnostics"] = boot(t, all_rows, inv, diagnostic(t, e, inv, q))
    fixed = all_rows[all_rows.alpha == 0.1].copy()
    fixed["negative"] = fixed.key.map(inv.set_index("key").events).eq(0)
    pivot = fixed.pivot(index="key", columns="arm", values=METRICS)
    series = []
    for name in PAIR:
        fp = pivot.FP[name] - pivot.FP.H
        fn = pivot.FN[name] - pivot.FN.H
        series.append(
            [
                name,
                (fp < 0).sum(),
                (fp == 0).sum(),
                (fp > 0).sum(),
                (fn > 0).sum(),
                ((fp < 0) & (fn > 0)).sum(),
                fixed[(fixed.arm == name) & fixed.negative].FP.sum(),
            ]
        )
    z["by_series"] = pd.DataFrame(
        series,
        columns=[
            "arm",
            "less_FP",
            "same_FP",
            "more_FP",
            "more_FN",
            "less_FP_more_FN",
            "FP_without_truth",
        ],
    )
    paper = pd.read_csv(PLAN.parents[1] / "v3_paper11/tables/paper_check.csv")
    orig = p[p.arm == "ORIG"]
    cols = ["dataset", "alpha", *METRICS, "F1", "precision", "recall"]
    same(paper[cols], orig[cols], ["dataset", "alpha"])
    z["paper"] = paper.groupby("dataset", as_index=False).agg(
        reproduced=("F1", "max"), published=("paper_F1", "max")
    )
    out.mkdir(exist_ok=False, parents=True)
    for k, frame in z.items():
        frame.to_csv(out / (k + ".csv"), index=False, float_format="%.10g")
    print("OK", len(z), "tables", len(inv), "series", len(e), "events", flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("do not disable validation")
    main(Path(sys.argv[1]), Path(sys.argv[2]))
