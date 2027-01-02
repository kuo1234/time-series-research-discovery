"""Re-derive committed predictions, then perform exploratory score diagnostics."""

import argparse
import importlib.util
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtri

from audit import EE, cohort, compare, read, score

import method  # isort: skip

HASH = "0e39305e272e4ec13eb7353c7e17d894f490d3055c4233d3790cfdb959efce41"


def load_archive(archive, points, folder):
    raw, _ = read(archive)
    assert cohort.digest(points) == HASH
    with zipfile.ZipFile(points) as z:
        names = {Path(k).stem: k for k in z.namelist() if k.endswith(".npz")}
        assert len(names) == 618
        for r, (m, x, y) in zip(
            raw["blind"]["receipts"], cohort.inputs(folder, True), strict=True
        ):
            data = z.read(names[m["key"]])
            assert r["key"] == m["key"] and r["input_sha"] == m["input_sha"]
            with np.load(io.BytesIO(data), allow_pickle=False) as f:
                p = {k: f[k] for k in f.files}
            assert {k: cohort.sha(v.tobytes()) for k, v in p.items()} == r["points"]
            yield m, p, y, r, cohort.sha(data) == r["cache"]


def verify(args):
    raw, d = read(args.archive)
    assert cohort.digest(args.evaluator) == raw["config"]["evaluator"]
    spec = importlib.util.spec_from_file_location("evaluation_utils", args.evaluator)
    eu = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(eu)
    s, e, a = [], [], []
    identical = 0
    for m, p, y, r, cache in load_archive(args.archive, args.points, args.data):
        identical += int(cache)
        pred, diag = method.predict(p, eu)
        assert r["prediction"] == method.prediction_sha(pred), m["key"]
        u, v, w = method.assess(m, pred, diag, y, eu)
        s.extend(u)
        e.extend(v)
        a.extend(w)
    for key, rows in [("series", s), ("events", e), ("alarms", a)]:
        pd.testing.assert_frame_equal(
            pd.DataFrame(rows),
            d[key],
            check_dtype=False,
            check_exact=False,
            rtol=1e-10,
            atol=1e-12,
        )
    print(
        "Replayed 618 prediction digests and all 3 ledgers. Byte-identical cache files",
        identical,
        flush=True,
    )


def args_for_run():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("points", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("evaluator", type=Path)
    parser.add_argument("out", type=Path)
    return parser.parse_args()


def ew(x, n):
    return pd.Series(x).ewm(span=n).mean().to_numpy()


def standard(x):
    return (x - x.mean()) / x.std()


def intervals(mask):
    return np.flatnonzero(np.diff(np.r_[0, mask, 0])).reshape(-1, 2)


def count(bounds, truth):
    # All windows are disjoint internally. Count overlap pairs in both directions.
    a, b = bounds.T
    x, y = truth.T
    k = np.searchsorted(x, b, "left") - np.searchsorted(y, a, "right")
    support = np.searchsorted(a, y, "left") - np.searchsorted(b, x, "right")
    assert k.sum() == support.sum()
    return [int(k.sum()), int((k == 0).sum()), int((support == 0).sum())], support > 0


def marked(point, truth):
    a, b = truth.T
    return np.searchsorted(point, a) < np.searchsorted(point, b)


def metrics(bounds, peak, truth):
    counts, hit = count(bounds, truth)
    a, b = truth.T
    ok = marked(peak, truth)
    assert (ok <= hit).all()
    one = (b - a) == 1
    few = (b - a <= 60) & ~one
    return [
        *counts,
        len(bounds),
        int((bounds[:, 1] - bounds[:, 0]).sum()),
        int(hit[one].sum()),
        int(hit[few].sum()),
        int(ok[one].sum()),
        int(ok[few].sum()),
    ]


def peaks(x, ix):
    return np.array([i + np.argmax(x[i:j]) for i, j in ix], dtype=int)


def analyses(args):
    # All new arms here are post-hoc and use the 42 exposed external series.
    rows = []
    shape = []
    marks = []
    frontier = []
    support = []
    for m, p, y, _, _ in load_archive(args.archive, args.points, args.data):
        if m["cohort"] != "external":
            break
        t = len(y)
        f = t // 100
        h, l, o = p["H"], p["L"], p["ORIG"]
        truth = intervals(y)
        u = m["key"]
        src = m["source"]
        smooth = {k: ew(x, f) for k, x in p.items()}
        e0 = standard(smooth["H"])
        for k, x in p.items():
            v = standard(smooth[k])
            z = standard(x)
            shape.append(
                [
                    src,
                    u,
                    k,
                    t,
                    f,
                    len(truth),
                    v.min(),
                    v.max(),
                    z.max(),
                    standard(ew(x, min(f, 60))).max(),
                    (v > ndtri(0.9)).mean(),
                    v[y].mean() - v[~y].mean(),
                    (v[y] > ndtri(0.9)).mean(),
                    (v[~y] > ndtri(0.9)).mean(),
                ]
            )

        def add(k, label, alpha, ix, location, src=src, u=u, truth=truth):
            rows.append([src, u, k, label, alpha, *metrics(ix, location, truth)])

        for alpha in [0.1, 0.01, 0.001]:
            cut = ndtri(1 - alpha)
            ref = intervals(e0 > cut)
            primary = ref
            if alpha == 0.1:
                keep, *_ = method.select(ref, smooth["H"], h, l)
                primary = ref[keep[EE]]
            add("H", "EE", alpha, primary, peaks(l, primary))
            for k, x in p.items():
                v = smooth[k]
                base = intervals(standard(v) > cut)
                add(k, "paper", alpha, base, peaks(x, base))
                if alpha == 0.1 and k in ("H", "ORIG"):
                    ix2 = primary if k == "H" else base
                    for name, ix in [(k, base)] + ([(EE, ix2)] if k == "H" else []):
                        for loc, z in p.items():
                            marks.append(
                                [src, name, loc, *metrics(ix, peaks(z, ix), truth)]
                            )
                    # Empty candidate vs censored signal at the labeled instant.
                    for kind, xv in [("raw", x), ("smooth", v)]:
                        w = standard(xv)
                        maxima = np.array([w[a:b].max() for a, b in truth])
                        for scope, mask in [
                            ("one", np.diff(truth).ravel() == 1),
                            (
                                "two60",
                                (np.diff(truth).ravel() > 1)
                                & (np.diff(truth).ravel() <= 60),
                            ),
                            ("long", np.diff(truth).ravel() > 60),
                        ]:
                            support.append(
                                [
                                    src,
                                    k,
                                    kind,
                                    scope,
                                    mask.sum(),
                                    (maxima[mask] > cut).sum(),
                                    (maxima[mask] > ndtri(0.99)).sum(),
                                ]
                            )
                if k in ("H", "ORIG", "B0"):
                    for donor in ("ORIG", "H", "B0"):
                        if k != donor:
                            n = int((standard(smooth[donor]) > cut).sum())
                            mask = np.zeros(t, dtype=bool)
                            mask[np.argsort(-v, kind="stable")[:n]] = True
                            ix = intervals(mask)
                            assert np.diff(ix, axis=1).sum() == n
                            add(k, "size_" + donor, alpha, ix, peaks(x, ix))
                    for label, scorevec in [
                        ("reverse", ew(x[::-1], f)[::-1]),
                        ("longer", ew(x, 2 * f)),
                        ("no_smooth", x),
                        ("cap15", ew(x, min(f, 15))),
                        ("cap60", ew(x, min(f, 60))),
                        ("cap240", ew(x, min(f, 240))),
                        ("twosided", (v + ew(x[::-1], f)[::-1]) / 2),
                        ("quantile", v),
                    ]:
                        mask = (
                            scorevec > np.quantile(scorevec, 1 - alpha)
                            if label == "quantile"
                            else standard(scorevec) > cut
                        )
                        ix = intervals(mask)
                        add(k, label, alpha, ix, peaks(x, ix))
            for name, choice in [
                ("orig_if_no_H", len(ref) == 0),
                ("orig_if_no_core", e0.max() <= ndtri(0.99)),
            ]:
                ix = intervals(standard(smooth["ORIG"]) > cut) if choice else ref
                add("H", name, alpha, ix, peaks(o if choice else h, ix))
            for label, v in [
                ("z_mean", standard(smooth["ORIG"]) + e0),
                ("z_max", np.maximum(standard(smooth["ORIG"]), e0)),
            ]:
                ix = intervals(standard(v) > cut)
                add("H", label, alpha, ix, peaks(h, ix))
            ot = standard(smooth["ORIG"] + ew(o[::-1], f)[::-1])
            ht = standard(smooth["H"] + ew(h[::-1], f)[::-1])
            for label, vec in [
                ("twosided_mean", standard(ot + ht)),
                ("twosided_gate", ot if ht.max() <= ndtri(0.99) else ht),
            ]:
                ix = intervals(vec > cut)
                add("H", label, alpha, ix, peaks(h, ix))
        # Shared FP budget, ex post threshold grid. Include the three published thresholds.
        for k in ("H", "ORIG", "L", "B0", "G"):
            for label, v in [
                ("paper", smooth[k]),
                ("cap60", ew(p[k], min(60, f))),
                ("twosided", smooth[k] + ew(p[k][::-1], f)[::-1]),
            ]:
                w = standard(v)
                for z in np.r_[
                    np.arange(0.25, 4.01, 0.125), ndtri([0.9, 0.99, 0.999]), np.inf
                ]:
                    ix = intervals(w > z)
                    stat, hit = count(ix, truth)
                    frontier.append(
                        [
                            src,
                            k,
                            label,
                            z,
                            *stat,
                            hit[np.diff(truth).ravel() <= 60].sum(),
                        ]
                    )
    cols = [
        "TP",
        "FP",
        "FN",
        "alerts",
        "points",
        "one",
        "two60",
        "one_peak",
        "two60_peak",
    ]
    z = pd.DataFrame(rows, columns=["source", "key", "arm", "variant", "alpha", *cols])
    per = score(
        z.groupby(["source", "arm", "variant", "alpha"], as_index=False)[cols].sum()
    )
    best = (
        per.groupby(["source", "arm", "variant"])
        .F1.max()
        .groupby(["arm", "variant"])
        .mean()
    )
    q = per[per.alpha == 0.1]
    fixed = q.groupby(["arm", "variant"])[cols].sum()
    fixed["F1"] = q.groupby(["arm", "variant"]).F1.mean()
    fixed["F1max"] = best
    _, t = read(args.archive)
    m = t["overall"].query("cohort=='external'").set_index("arm")
    for k, name in [("ORIG", "paper"), ("B0", "paper"), ("H", "paper"), ("H", "EE")]:
        fields = ["FP", "FN", "F1", "F1_max"]
        compare(
            fixed.loc[(k, name), fields[:3] + ["F1max"]].to_numpy(),
            m.loc[EE if name == "EE" else k, fields].to_numpy(dtype=float),
        )
    loc = pd.DataFrame(marks, columns=["source", "boundaries", "marker", *cols])
    grid = pd.DataFrame(
        frontier, columns=["source", "arm", "variant", "z", "TP", "FP", "FN", "short"]
    )
    save = {
        "shape": pd.DataFrame(
            shape,
            columns=[
                "source",
                "key",
                "arm",
                "T",
                "span",
                "events",
                "zmin",
                "zmax",
                "raw_max",
                "cap60_max",
                "fraction_flagged",
                "mean_gap",
                "positive_above",
                "negative_above",
            ],
        ),
        "signal": pd.DataFrame(
            support,
            columns=["source", "arm", "kind", "scope", "n", "above_10", "above_01"],
        )
        .groupby(["source", "arm", "kind", "scope"], as_index=False)
        .sum(),
        "markers": loc.groupby(["boundaries", "marker"], as_index=False)[cols].sum(),
        "variants": fixed.reset_index(),
        "variants_by_source": per,
        "budget": budget(grid),
    }
    for name, result in save.items():
        result.to_csv(args.out / (name + ".csv"), index=False, float_format="%.10g")
    print(fixed.round(4).to_string())


def budget(g):
    # One common cut across the six sources, fixed in standard deviation units.
    # Diagnostic upper envelope, not an operational or equal-FP estimate.
    groups = ["arm", "variant", "z"]
    by = score(
        g.groupby(["source", *groups], as_index=False)[
            ["TP", "FP", "FN", "short"]
        ].sum()
    )
    v = g.groupby(groups)[["TP", "FP", "FN", "short"]].sum()
    v["macro"] = by.groupby(groups).F1.mean()
    v = v.reset_index()
    rows = []
    for cap in (102, 203, 307):
        sub = v[v.FP <= cap].sort_values(["macro", "FP"], ascending=[False, True])
        rows.append(sub.drop_duplicates(["arm", "variant"]).assign(cap=cap))
    return pd.concat(rows, ignore_index=True)


if __name__ == "__main__":
    args = args_for_run()
    verify(args)
    analyses(args)
