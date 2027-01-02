"""Reconstruct the sealed comparison from per-series and event ledgers."""

import argparse
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE))
import cohort

RUN = "d989a939a75f29686bc02cafdf141327bda3ff4054995aba75431782787127b6"
SEAL = "7347802c82909a3873f75e73388e561fe4ba8cf3f017b079cb9fda970cc30feb"
EE = "either_empty"
ARMS = ["ORIG", "B0", "L", "G", "H", "either", EE, "wide_empty", "matched", "top1"]
LOC = ["ORIG_raw", "Hraw", "P", "either_empty_Hraw"]
ALPHAS = [0.1, 0.01, 0.001]
IDX = ["key", "alpha"]
SCOPES = ["one", "two60", "long"]


def read(path):
    assert cohort.digest(path) == RUN
    with zipfile.ZipFile(path) as z:
        assert len(z.namelist()) == 16
        files = {k: z.read(k) for k in z.namelist()}
    manifest = {
        k: h
        for h, k in (
            line.split() for line in files.pop("SHA256SUMS").decode().splitlines()
        )
    }
    assert {k: hashlib.sha256(v).hexdigest() for k, v in files.items()} == manifest
    assert manifest["blind.json"] == SEAL
    raw = {k[:-5]: json.loads(v) for k, v in files.items() if k.endswith(".json")}
    for f, h in raw["blind"]["files"].items():
        assert h == manifest[f]
    pins = raw["config"]["scripts"]
    assert len(pins) == 13 and all(
        cohort.digest(BASE / f) == h for f, h in pins.items()
    )
    p = pd.DataFrame(raw["pilot"])
    assert len(p) == 27 == len(p.drop_duplicates(["key", "arm", "alpha"]))
    assert p.boundaries_equal.all() and p.max_abs.eq(0).all()
    inv = pd.DataFrame(raw["roster"])
    rc = raw["blind"]["receipts"]
    assert [(r["key"], r["input_sha"]) for r in rc] == list(
        zip(inv.key, inv.input_sha, strict=True)
    )
    assert inv.input_sha.nunique() == inv.key.nunique() == len(rc) == 618
    assert all(set(r["points"]) == {"L", "H", "G", "ORIG", "B0"} for r in rc)
    return raw, {
        k[:-4]: pd.read_csv(io.BytesIO(v))
        for k, v in files.items()
        if k.endswith(".csv")
    }


def gold(folder, raw, events):
    info = []
    widths = []
    for expected, (m, x, y) in zip(
        raw["roster"], cohort.inputs(folder, True), strict=True
    ):
        assert m == expected
        ix = np.flatnonzero(np.diff(np.r_[0, y, 0])).reshape(-1, 2)
        w = ix[:, 1] - ix[:, 0]
        widths.extend((m["key"], i, v) for i, v in enumerate(w))
        info.append(
            [
                m["source"],
                m["key"],
                len(x),
                cohort.sha(y.tobytes()),
                int(y.sum()),
                len(w),
                int((w == 1).sum()),
                int(((w >= 2) & (w <= 60)).sum()),
                int((w > 60).sum()),
                len(x) // 100,
            ]
        )
    for alpha in ALPHAS:
        part = events[events.alpha == alpha]
        assert sorted(widths) == sorted(
            zip(part.key, part.event, part.width, strict=True)
        )
    return pd.DataFrame(
        info,
        columns=[
            "source",
            "key",
            "T",
            "label_sha",
            "positive",
            "events",
            *SCOPES,
            "span",
        ],
    )


def compare(a, b):
    np.testing.assert_allclose(
        np.asarray(a), np.asarray(b), atol=2e-12, rtol=0, equal_nan=True
    )


def check_events(s, e, a, meta):
    assert len(s) == 618 * 3 * 23 == len(s.drop_duplicates([*IDX, "arm"]))
    assert s.groupby(IDX).arm.nunique().eq(23).all()
    assert set(s.alpha) == set(ALPHAS) and set(s.key) == set(meta.key)
    for field in ["T", "events", "source"]:
        assert (s[field] == s.key.map(meta.set_index("key")[field])).all()
    assert np.array_equal(
        e.scope,
        np.select([e.width == 1, e.width <= 60], ["one", "two60"], default="long"),
    )
    for k, g in s.groupby("arm"):
        v = g.set_index(IDX)
        for metric in ("hit", "peak"):
            x = e[k + "_" + metric]
            assert x.isin([0, 1]).all()
            if metric == "hit":
                compare(
                    v.events - v.FN,
                    x.groupby([e.key, e.alpha]).sum().reindex(v.index, fill_value=0),
                )
            else:
                assert (x <= e[k + "_hit"]).all()
            for scope in ["one", "two60", "short"]:
                col = scope + ("_covered" if metric == "hit" else "_marked")
                z = x * ((e.scope == scope) if scope != "short" else (e.width <= 60))
                compare(
                    v[col],
                    z.groupby([e.key, e.alpha]).sum().reindex(v.index, fill_value=0),
                )
                assert (v[scope + "_marked"] <= v[scope + "_upper"]).all() and (
                    v[scope + "_upper"] <= v[scope + "_covered"]
                ).all()
    # Verify membership, exact event IDs and TP/FP/FN independently of author summary.
    af = {k: g.sort_values("alert") for k, g in a.groupby(IDX)}
    ef = {k: g.sort_values("event") for k, g in e.groupby(IDX)}
    ss = s.set_index([*IDX, "arm"])
    for key in ss.xs("H", level="arm").index:
        g = af.get(key, a.iloc[:0])
        u = ef.get(key, e.iloc[:0])
        n = len(g)
        assert list(g.alert) == list(range(n))
        core = g.smooth_margin.to_numpy() > 0
        hh = core | (g.raw_margin.to_numpy() > 0)
        hl = core | (g.local_margin.to_numpy() > 0)
        union = hh | hl
        fb = n > 0 and not union.any()
        assert ss.at[(*key, EE), "fallback"] == int(fb)
        masks = {
            "H": np.ones(n, bool),
            "Hraw": np.ones(n, bool),
            "P": np.ones(n, bool),
            "CORE": core,
            "HH": hh,
            "HL": hl,
            "either": union,
            EE: union | fb,
            "either_empty_Hraw": union | fb,
        }
        js = np.arange(len(u))[:, None]
        starts = g.first_event.to_numpy()
        counts = g.pairs.to_numpy()
        hit = (js >= starts) & (js < (starts + counts))
        compare(hit.sum(0), counts)
        compare(hit[(u.width <= 60).to_numpy()].sum(0), g.short_pairs)
        for arm, keep in masks.items():
            if arm in g:
                compare(keep, g[arm])
            selected = hit[:, keep]
            marker = (
                arm
                if arm in ["H", "Hraw"]
                else "Hraw"
                if arm == "either_empty_Hraw"
                else "P"
            )
            mark = js == g[marker + "_event"].to_numpy()
            assert (mark <= hit).all()
            compare(selected.any(1), u[arm + "_hit"])
            compare(mark[:, keep].any(1), u[arm + "_peak"])
            compare(
                [
                    keep.sum(),
                    selected.sum(),
                    (~selected.any(0)).sum(),
                    (~selected.any(1)).sum(),
                ],
                [ss.at[(*key, arm), c] for c in ("alerts", "TP", "FP", "FN")],
            )
        if key[1] < 0.1:
            assert union.all()


def score(t):
    v = t.copy()
    for k, num, den in [
        ("precision", v.TP, v.TP + v.FP),
        ("recall", v.TP, v.TP + v.FN),
        ("F1", 2 * v.TP, 2 * v.TP + v.FP + v.FN),
    ]:
        v[k] = num / den.replace(0, np.nan)
    v.F1 = v.F1.fillna(0)
    return v


def aggregate(s, tables):
    by = ["cohort", "source", "arm", "alpha"]
    cols = ["TP", "FP", "FN", "precision", "recall", "F1"]
    z = score(
        s.groupby(by, as_index=False)[["TP", "FP", "FN", "alerts", "events"]].sum()
    )
    z = z.sort_values(by, ascending=[True, True, True, False])
    z["best"] = ~z.sort_values("F1", ascending=False, kind="stable").duplicated(by[:-1])
    ref = tables["per_alpha"].set_index(by).sort_index()
    ref2 = z.set_index(by).sort_index()
    assert ref.index.equals(ref2.index)
    compare(ref[cols], ref2[cols])
    compare(ref.best, ref2.best)
    v = z[z.best].groupby(["cohort", "arm"]).F1.mean()
    compare(v, tables["overall"].set_index(["cohort", "arm"]).sort_index().F1_max)
    return z


def paired(z, tables):
    best = z[z.best].pivot(index="source", columns="arm", values="F1").sort_index()
    rng = np.random.default_rng(61987124)
    sample = rng.integers(6, size=(10000, 6))
    rows = []
    for name, ref in [
        ("B0", "ORIG"),
        ("H", "B0"),
        ("H", "ORIG"),
        (EE, "H"),
        (EE, "either"),
        (EE, "ORIG"),
        ("wide_empty", "H"),
        ("wide_empty", EE),
        ("matched", EE),
    ]:
        d = best[name] - best[ref]
        leave = (d.sum() - d) / 5
        lo, hi = np.percentile(d.to_numpy()[sample].mean(1), [2.5, 97.5])
        win, tie, loss = int((d > 0).sum()), int((d == 0).sum()), int((d < 0).sum())
        rows.append(
            [
                name,
                ref,
                d.mean(),
                lo,
                hi,
                win,
                tie,
                loss,
                leave.min(),
                leave.max(),
                binomtest(win, win + loss).pvalue if win + loss else 1.0,
            ]
        )
        if name == EE:
            g = tables["stability"]
            g = g[g.ref == ref].set_index("omitted")
            compare(g.loc[leave.index, "delta"], leave)
            compare(
                g.loc["none", ["delta", "lo", "hi", "wins", "ties", "losses"]].astype(
                    float
                ),
                [d.mean(), lo, hi, win, tie, loss],
            )
    best = best[ARMS].copy()
    for a, b in [("B0", "ORIG"), ("H", "B0"), (EE, "H"), (EE, "ORIG")]:
        best[a + "-minus-" + b] = best[a] - best[b]
    return best.reset_index(), pd.DataFrame(
        rows,
        columns=[
            "arm",
            "ref",
            "diff",
            "lo",
            "hi",
            "wins",
            "ties",
            "losses",
            "loo_min",
            "loo_max",
            "sign_p",
        ],
    )


def changes(e):
    rows = []
    for scope in ["all", *SCOPES, "short"]:
        t = (
            e
            if scope == "all"
            else e[(e.scope != "long") if scope == "short" else (e.scope == scope)]
        )
        for source, u in [("ALL", t), *t.groupby("source")]:
            for left, right in [
                ("ORIG_raw", "B0"),
                ("B0", "H"),
                ("H", EE),
                ("ORIG_raw", EE),
                ("either", EE),
                ("P", EE),
                ("Hraw", EE),
                (EE, "wide_empty"),
                (EE, "either_empty_Hraw"),
                ("ORIG_raw", "Hraw"),
            ]:
                for what in ["hit", "peak"]:
                    a = u[left + "_" + what].astype(bool)
                    b = u[right + "_" + what].astype(bool)
                    rows.append(
                        [
                            scope,
                            source,
                            left,
                            right,
                            what,
                            len(a),
                            a.sum(),
                            b.sum(),
                            (a & b).sum(),
                            (a & ~b).sum(),
                            (~a & b).sum(),
                            (~a & ~b).sum(),
                        ]
                    )
    return pd.DataFrame(
        rows,
        columns=[
            "scope",
            "source",
            "before",
            "after",
            "metric",
            "n",
            "old",
            "new",
            "both",
            "lost",
            "gained",
            "neither",
        ],
    )


def arm_summary(x):
    q = x.assign(
        any_fp=x.FP.gt(0),
        silent=x.alerts.eq(0),
        found=x.events - x.FN,
        duplicate=x.TP - (x.events - x.FN),
    )
    z = q.groupby("arm").sum(numeric_only=True).loc[ARMS + LOC].drop(columns=["alpha"])
    z["fp_10k"] = 1e4 * z.FP / z["T"]
    return z.reset_index()


def diagnoses(s, a):
    # After-the-fact ceiling. For fixed disjoint intervals, removing all
    # false positives and keeping all others maximizes pair-count F1.
    h = s[(s.arm == "H")].copy()
    h["FP"] = 0
    oracle = score(
        h.groupby(["source", "alpha"], as_index=False)[["TP", "FN", "FP"]].sum()
    )
    oracle = oracle.groupby("source").F1.max().rename("H_oracle_max")
    x = s[s.alpha == 0.1]
    baseline = x[x.arm == "H"].set_index("key")
    ids = baseline.alerts.eq(0)
    status = pd.Series(
        np.select(
            [ids, baseline.fallback.eq(1)], ["no_H", "fallback"], default="has_support"
        ),
        index=ids.index,
    )
    f = (
        x.assign(group=x.key.map(status), found=x.events - x.FN)
        .groupby(["group", "arm"], as_index=False)
        .agg(
            n=("events", "size"),
            events=("events", "sum"),
            alerts=("alerts", "sum"),
            TP=("TP", "sum"),
            FP=("FP", "sum"),
            FN=("FN", "sum"),
            found=("found", "sum"),
            short=("short_covered", "sum"),
            marked=("short_marked", "sum"),
        )
    )
    g = a[a.alpha == 0.1].copy()
    g["outcome"] = np.select(
        [g.either.eq(1), g[EE].eq(1)], ["support", "restored"], default="deleted"
    )
    g["FP"] = g.pairs.eq(0)
    g["band"] = np.select(
        [g.width <= 60, g.width <= 240], ["1-60", "61-240"], default="241+"
    )
    flows = g.groupby(["source", "outcome", "band"], as_index=False).agg(
        n=("key", "size"),
        TP=("pairs", "sum"),
        FP=("FP", "sum"),
        short_pairs=("short_pairs", "sum"),
    )
    return oracle, f, flows


def design(meta, s):
    x = meta[meta.source.isin(cohort.SOURCES)].copy()
    x["h_alerts"] = x.key.map(s[s.arm == "H"].set_index("key").alerts)
    x["fb"] = x.key.map(s[s.arm == EE].set_index("key").fallback)
    return x.groupby("source", as_index=False).agg(
        n=("key", "size"),
        points=("T", "sum"),
        events=("events", "sum"),
        normal=("events", lambda u: u.eq(0).sum()),
        distinct_labels=("label_sha", "nunique"),
        one=("one", "sum"),
        two60=("two60", "sum"),
        long=("long", "sum"),
        min_span=("span", "min"),
        max_span=("span", "max"),
        silent=("h_alerts", lambda u: u.eq(0).sum()),
        fb=("fb", "sum"),
    )


def probes(t, s):
    q = s[s.events > 0]
    assert len(t) == 23 * 288 == len(q)
    merged = t.merge(q, on=["pair", "arm", "source", "T"], validate="one_to_one")
    compare(merged.injected_hit, 1 - merged.FN)
    short = merged[merged.width <= 60]
    compare(short.injected_peak, short.short_marked)
    rows = []
    for (arm, width), g in t.groupby(["arm", "width"]):
        for kind in ("hit", "peak"):
            x = g["clean_" + kind].astype(bool)
            y = g["injected_" + kind].astype(bool)
            rows.append(
                [
                    arm,
                    width,
                    kind,
                    len(x),
                    x.sum(),
                    y.sum(),
                    (x & y).sum(),
                    (x & ~y).sum(),
                    (~x & y).sum(),
                    (~x & ~y).sum(),
                ]
            )
    return pd.DataFrame(
        rows,
        columns=[
            "arm",
            "width",
            "metric",
            "n",
            "clean",
            "injected",
            "both",
            "lost",
            "new",
            "neither",
        ],
    )


def gates(s, e, z, tests, refs):
    results = {}

    def gate(k, b, n=True):
        results[k] = ("pass" if b else "fail") if n else "insufficient"

    t = tests[(tests.arm == EE) & (tests.ref == "ORIG")].iloc[0]
    ex = z[(z.cohort == "external") & (z.alpha == 0.1)]
    means = ex.groupby("arm")[["F1", "precision"]].mean()
    gate(
        "F1_max_vs_ORIG",
        t.lo > 0
        and t["diff"] > 0
        and t.loo_min > 0
        and t.wins >= 5
        and means.at[EE, "F1"] >= means.at["ORIG", "F1"],
    )
    fp = ex.groupby("arm").FP.sum()
    for r in ("ORIG", "H"):
        gate(
            "FP_and_precision_vs_" + r,
            fp[EE] < fp[r] and means.at[EE, "precision"] > means.at[r, "precision"],
        )
    for c in ["external", "stress"]:
        normal = s[(s.cohort == c) & (s.events == 0)]
        count = normal.groupby("arm").FP.sum()
        gate(
            c + "_normal_FP",
            count.get(EE, 0) < count.get("H", 0)
            and count.get(EE, 0) <= count.get("ORIG", 0),
            normal.key.nunique() >= 20 and normal.source.nunique() >= 2,
        )
        for w in ["one", "two60"]:
            g = e[(e.scope == w) & (e.cohort == c)]
            for r in ("H", "ORIG", "P", "Hraw", "ORIG_raw"):
                k = "hit" if r in ["H", "ORIG"] else "peak"
                base = g[r + "_" + k].sum()
                gate(
                    f"{c}_{w}_{k}_vs_{r}",
                    g[EE + "_" + k].sum() >= base,
                    base > 0 and len(g) >= 20 and g.source.nunique() >= 2,
                )
    assert results == refs.set_index("test").status.to_dict()
    return refs.copy()


def run(path, folder, out):
    raw, d = read(path)
    s, e, a = d["series"], d["events"], d["alarms"]
    meta = gold(folder, raw, e)
    check_events(s, e, a, meta)
    z = aggregate(s, d)
    best, tests = paired(z[z.cohort == "external"], d)
    oracle, groups, flows = diagnoses(
        s[s.cohort == "external"], a[a.cohort == "external"]
    )
    x = s[(s.cohort == "external") & (s.alpha == 0.1)]
    y = s[(s.cohort == "stress") & (s.alpha == 0.1)]
    at = e[e.alpha == 0.1]
    tables = {
        "sources": design(meta, x),
        "best": best.join(oracle, on="source"),
        "tests": tests,
        "fixed": arm_summary(x),
        "stress": arm_summary(y),
        "normal": arm_summary(y[y.events == 0]),
        "flow": flows,
        "groups": groups,
        "pairs": changes(at[at.cohort == "external"]),
        "probe": probes(d["probe"], y),
        "per_alpha": z,
        "gates": gates(s[s.alpha == 0.1], at, z, tests, d["gates"]),
    }
    out.mkdir(exist_ok=True, parents=True)
    for name, result in tables.items():
        result.to_csv(out / (name + ".csv"), index=False, float_format="%.10g")
    print("Verified 618 series, 23 arms, 3 alphas, 25 gates.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.archive, args.data, args.out)
