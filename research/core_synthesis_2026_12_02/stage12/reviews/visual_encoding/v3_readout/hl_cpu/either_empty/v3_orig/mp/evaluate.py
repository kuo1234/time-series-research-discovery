"""Paper interval scores and paired event/marker checks for the four arms."""

import argparse
import io
import itertools
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import signals as sg
from scipy.special import ndtri
from signals import BASE, BITS, EXTRA, PILOT, cohort, trial

MAIN = ["A", "B", "C", "D"]
INDEX = ["D" + bits for bits in BITS]
DETECTORS = (
    MAIN
    + ["v3_P", "align_MS", "B00", "B01", "B10", "B11", "within000", "within111"]
    + INDEX
)
SIZES = ["one", "two60", "long"]
OTHERS = ["overview_P", "local_P", "C", "rot1", "rot2", "rot3"]
MEASURES = [
    "TP",
    "FP",
    "FN",
    "alerts",
    "points",
    "one",
    "two60",
    "one_peak",
    "two60_peak",
    "events",
    "distinct",
    "repeated",
    "normal_fp",
    "normal_alerted",
]
ALPHAS = trial.ALPHAS


def capacity(alarms, events):
    # Greedy maximum matching of two disjoint ordered interval collections.
    i = j = total = 0
    while i < len(alarms) and j < len(events):
        if alarms[i, 1] <= events[j, 0]:
            i += 1
        elif events[j, 1] <= alarms[i, 0]:
            j += 1
        else:
            total += 1
            i += 1
            j += 1
    return total


def detect(eu, x, truth):
    f = trial.ew(x, max(1, len(x) // 100))
    gold = (truth - [0, 1]).tolist()
    for alpha in ALPHAS:
        found, _, smooth = eu.compute_detection_intervals(x, alpha)
        np.testing.assert_array_equal(f, smooth)
        bounds = trial.intervals(f > f.mean() + ndtri(1 - alpha) * f.std())
        np.testing.assert_array_equal(
            np.array(found, dtype=int).reshape(-1, 2) + [0, 1], bounds
        )
        expected = eu.window_wise_metrics(gold, found)
        counts, hit = trial.count(bounds, truth)
        assert counts == [expected[k] for k in ("TP", "FP", "FN")]
        yield alpha, bounds, counts, hit


def diff(now, old, keep):
    gained = int((keep & now & ~old).sum())
    lost = int((keep & old & ~now).sum())
    assert gained - lost == int((keep & now).sum()) - int((keep & old).sum())
    return gained, lost


def assess(eu, meta, y, v):
    from points import marked

    truth = trial.intervals(y)
    lengths = truth[:, 1] - truth[:, 0]
    groups = [lengths == 1, (lengths > 1) & (lengths <= 60), lengths > 60]
    assert sum(int(q.sum()) for q in groups) == len(truth)
    assert set(v) == set(DETECTORS + OTHERS)
    assert all(x.shape == y.shape and np.isfinite(x).all() for x in v.values())
    for key in ("B", "D"):
        np.testing.assert_array_equal(v[key], v[key + ("11" if key == "B" else "111")])
    src, uid = meta["source"], meta["key"]
    series, changes, markers = [], [], []
    baseline = {}
    for arm in DETECTORS:
        marker = "local_P" if arm in [*INDEX, "D", "within000", "within111"] else arm
        for alpha, ix, counts, hit in detect(eu, v[arm], truth):
            peak = trial.peaks(v[marker], ix)
            met = trial.metrics(ix, peak, truth)
            assert met[:3] == counts
            distinct = int(hit.sum())
            assert distinct + counts[2] == len(truth) and distinct <= counts[0]
            series.append(
                [
                    src,
                    uid,
                    arm,
                    alpha,
                    *met,
                    len(truth),
                    distinct,
                    counts[0] - distinct,
                    counts[1] if not len(truth) else 0,
                    int(not len(truth) and counts[1] > 0),
                ]
            )
            if alpha != 0.1:
                continue
            ok = marked(peak, truth)
            if arm == "A":
                baseline["A"] = (hit, ok)
            if arm == "D":
                baseline["D"] = (hit, ok)
            for ref, (old, marks) in baseline.items():
                if arm == ref or (
                    ref == "D" and arm not in INDEX + ["within000", "within111"]
                ):
                    continue
                for kind, keep in zip(SIZES, groups, strict=True):
                    changes.append(
                        [
                            src,
                            arm,
                            ref,
                            kind,
                            int(keep.sum()),
                            int((hit & keep).sum()),
                            int((ok & keep).sum()),
                            *diff(hit, old, keep),
                            *diff(ok, marks, keep),
                        ]
                    )
            if arm in ("D", "D000", "A", "B"):
                control = marked(trial.peaks(v[arm], ix), truth)
                ceilings = [capacity(ix, truth[keep]) for keep in groups]
                for k in [arm, *OTHERS]:
                    where = trial.peaks(v[k], ix)
                    assert ((ix[:, 0] <= where) & (where < ix[:, 1])).all()
                    assert trial.metrics(ix, where, truth)[:7] == met[:7]
                    at = marked(where, truth)
                    for kind, keep, maximum in zip(
                        SIZES, groups, ceilings, strict=True
                    ):
                        correct = int((at & keep).sum())
                        covered = int((hit & keep).sum())
                        assert correct <= maximum <= covered
                        markers.append(
                            [
                                src,
                                arm,
                                k,
                                kind,
                                int(keep.sum()),
                                covered,
                                maximum,
                                correct,
                                *diff(at, control, keep),
                            ]
                        )
    return series, changes, markers


def summarize(by, sets):
    frames = []
    for scope, names in sets.items():
        sub = by[by.source.isin(names)]
        group = sub.groupby("arm")
        assert group.source.nunique().eq(len(names)).all()
        out = group[MEASURES].sum().join(group[["F1", "F1max"]].mean()).reset_index()
        out.insert(0, "scope", scope)
        frames.append(out)
    return pd.concat(frames, ignore_index=True)


def comparisons(by, sets):
    rows = []
    for scope, names in sets.items():
        n = len(names)
        idx = np.array(list(itertools.product(range(n), repeat=n)))
        for metric in ("F1max", "F1"):
            wide = by.pivot(index="source", columns="arm", values=metric).loc[
                list(names)
            ]
            for target, ref in [
                ("D", "A"),
                ("D000", "A"),
                ("D", "D000"),
                ("B", "A"),
                ("C", "A"),
                ("D", "C"),
                ("B", "B00"),
                ("D", "within111"),
            ]:
                d = (wide[target] - wide[ref]).to_numpy()
                lo, hi = np.quantile(d[idx].mean(axis=1), [0.025, 0.975])
                loo = (d.sum() - d) / (n - 1) if n > 1 else np.array([np.nan])
                rows.append(
                    [
                        scope,
                        metric,
                        target,
                        ref,
                        n,
                        d.mean(),
                        lo,
                        hi,
                        int((d > 0).sum()),
                        int((d == 0).sum()),
                        int((d < 0).sum()),
                        loo.min(),
                        loo.max(),
                    ]
                )
    return pd.DataFrame(
        rows,
        columns=[
            "scope",
            "metric",
            "arm",
            "ref",
            "sources",
            "delta",
            "low",
            "high",
            "win",
            "tie",
            "loss",
            "drop_min",
            "drop_max",
        ],
    )


def attribution(frame, key):
    rows = []
    for name, t in frame.groupby(key):
        z = t.set_index("arm")
        for metric in (
            "F1max",
            "F1",
            "FP",
            "FN",
            "one",
            "two60",
            "one_peak",
            "two60_peak",
        ):
            y = z[metric].to_dict()
            for prefix, factors in [("D", "HRS"), ("B", "XZ")]:
                contrib = []
                for j, factor in enumerate(factors):
                    deltas = {}
                    for b in itertools.product("01", repeat=len(factors)):
                        if b[j] == "1":
                            continue
                        x = "".join(b)
                        change = x[:j] + "1" + x[j + 1 :]
                        deltas[x] = y[prefix + change] - y[prefix + x]
                    # Average over every ordering, allowing interactions.
                    average = []
                    for order in itertools.permutations(range(len(factors))):
                        prev = order[: order.index(j)]
                        average.append(
                            deltas[
                                "".join(
                                    str(int(i in prev)) for i in range(len(factors))
                                )
                            ]
                        )
                    contrib.append(np.mean(average))
                    rows.append(
                        [
                            name,
                            prefix,
                            metric,
                            factor,
                            contrib[-1],
                            min(deltas.values()),
                            max(deltas.values()),
                            *list(deltas.values()),
                            *([None] * (4 - len(deltas))),
                        ]
                    )
                np.testing.assert_allclose(
                    sum(contrib), y[prefix] - y[prefix + "0" * len(factors)], atol=1e-12
                )
    return pd.DataFrame(
        rows,
        columns=[
            key,
            *[
                "arm",
                "metric",
                "switch",
                "contribution",
                "minimum",
                "maximum",
                "d00",
                "d01",
                "d10",
                "d11",
            ],
        ],
    )


def tables(items, eu, sets):
    s, c, m = [], [], []
    seen = set()
    for meta, y, v in items:
        assert meta["key"] not in seen
        seen.add(meta["key"])
        a, b, d = assess(eu, meta, y, v)
        s.extend(a)
        c.extend(b)
        m.extend(d)
    detail = pd.DataFrame(s, columns=["source", "key", "arm", "alpha", *MEASURES])
    assert not detail.duplicated(["key", "arm", "alpha"]).any()
    group = ["source", "arm"]
    per = trial.score(detail.groupby(group + ["alpha"], as_index=False)[MEASURES].sum())
    best = per.groupby(group).F1.max().rename("F1max")
    by = per[per.alpha == 0.1].drop(columns="alpha").join(best, on=group)
    overall = summarize(by, sets)
    out = {
        "thresholds": per,
        "by_source": by,
        "overall": overall,
        "comparisons": comparisons(by, sets),
        "index_source": attribution(by, "source"),
        "index_scope": attribution(overall, "scope"),
    }
    changes = pd.DataFrame(
        c,
        columns=[
            "source",
            "arm",
            "ref",
            "length",
            "events",
            "hit",
            "peak",
            "gain",
            "lost",
            "peak_gain",
            "peak_lost",
        ],
    )
    marks = pd.DataFrame(
        m,
        columns=[
            "source",
            "arm",
            "marker",
            "length",
            "events",
            "hit",
            "ceiling",
            "peak",
            "gain",
            "lost",
        ],
    )
    out["events"] = changes.groupby(
        ["source", "arm", "ref", "length"], as_index=False
    ).sum()
    out["markers"] = marks.groupby(
        ["source", "arm", "marker", "length"], as_index=False
    ).sum()
    for kind in ("events", "markers"):
        frames = []
        for scope, names in sets.items():
            t = out[kind]
            q = (
                t[t.source.isin(names)]
                .groupby(list(t.columns[1:4]), as_index=False)
                .sum(numeric_only=True)
            )
            q.insert(0, "scope", scope)
            frames.append(q)
        out[kind + "_scope"] = pd.concat(frames, ignore_index=True)
    return out, detail


def real_items(data, archive, vectors, sets):
    assert cohort.digest(archive) == trial.HASH
    rows = []
    with zipfile.ZipFile(archive) as z:
        for meta, _, y in cohort.real(data, True):
            rows.append(meta)
            if meta["source"] not in sets:
                continue
            v = sg.read(vectors, meta)
            with np.load(
                io.BytesIO(z.read("local/" + meta["key"] + ".npz")), allow_pickle=False
            ) as f:
                v["A"] = f["ORIG"]
            yield meta, y, v
    pd.testing.assert_frame_equal(
        pd.DataFrame(rows), pd.read_csv(BASE.parent / "external.csv"), check_dtype=False
    )


def verify(out, detail):
    mapping = {
        "A": "ORIG",
        "B": "v3_MS",
        "C": "align_P",
        "D": "overview_M",
        "D000": "overview_Mzero",
        "within000": "overview_Mwithin",
        "v3_P": "v3_P",
        "align_MS": "align_MS",
        "B00": "v3_zero",
    }

    def check_frame(table, filename, keys, cols):
        ref = pd.read_csv(BASE / "tables" / filename)
        ref = ref[ref["mode"] == "forward"]
        t = table[
            table.arm.isin(mapping) & (table.source.isin(PILOT) | (table.arm == "A"))
        ].copy()
        t.arm = t.arm.map(mapping)
        a = t.set_index(keys)[cols].sort_index()
        b = ref.set_index(keys).loc[a.index, cols].sort_index()
        assert a.index.is_unique
        pd.testing.assert_frame_equal(a, b, check_dtype=False)
        print("Matched pilot or original", filename, len(a))

    # In the pilot tables D's own raw peaks were separate from local P.
    check_frame(
        detail[detail.alpha == 0.1],
        "channels.csv",
        ["source", "key", "arm"],
        MEASURES[:7],
    )
    check_frame(
        out["thresholds"], "thresholds.csv", ["source", "arm", "alpha"], MEASURES[:7]
    )
    z = out["markers"]
    for r in (
        pd.read_csv(BASE / "tables" / "markers.csv")
        .query("mode=='forward' and arm=='overview_M'")
        .itertuples()
    ):
        name = {"align_P": "C", "overview_M": "D"}.get(r.marker, r.marker)
        test = z[(z.source == r.source) & (z.arm == "D") & (z.marker == name)]
        if len(test):
            assert test.set_index("length").peak.loc[["one", "two60"]].tolist() == [
                r.one_peak,
                r.two60_peak,
            ]


def save(out, dest):
    dest.mkdir(parents=True, exist_ok=False)
    for name, table in out.items():
        trial.save(table, dest / (name + ".csv"))


def main():
    p = argparse.ArgumentParser()
    for k in ("data", "evaluator", "archive", "vectors", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--sets", nargs="+", choices=cohort.SOURCES)
    args = p.parse_args()
    if args.sets:
        assert len(set(args.sets)) == len(args.sets)
        sets = {"partial": args.sets}
    else:
        sets = {"four": EXTRA, "six": EXTRA + PILOT, "pilot": PILOT}
    items = real_items(
        args.data, args.archive, args.vectors, args.sets or cohort.SOURCES
    )
    out, detail = tables(items, trial.load_eu(args.evaluator), sets)
    verify(out, detail)
    out["channels"] = detail[(detail.alpha == 0.1) & detail.arm.isin(MAIN + ["D000"])]
    save(out, args.out)
    q = out["overall"]
    print(q[q.arm.isin(MAIN + ["D000"])].round(5).to_string(index=False))


if __name__ == "__main__":
    main()
