"""Independent checks of the returned HL tables and the published design."""

import hashlib
import io
import json
import tarfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from ledger import FILTERS, SCOPES, reconstruct

HERE = Path(__file__).resolve().parent
PLAN = HERE.parent
SHA = "c86892e61b3430a52074069e99ebe0eeb2dff0fda2c8832dbdc8d88a1d3186e8"
OLD = "86bdfbf352e21662bdefcd898c94bc5d4a8ec0654e01d2220150289864f50ac5"
PACK = "6874b8360409911071756be35dd899eefa8a61d68dbf6133af88ed397320d28e"
METRICS = ["TP", "FP", "FN"]
AX = [0.1, 0.01, 0.001]
COUNTS = {
    "series": 22140,
    "events": 7047,
    "alarms": 3862,
    "ceilings": 11808,
    "paired_marks": 78939,
    "peaks": 2940,
    "contrasts": 126,
    "diagnostics": 39,
    "transitions": 720,
    "per_alpha": 495,
}


def sha(b):
    return hashlib.sha256(b).hexdigest()


def eq(x, y):
    np.testing.assert_allclose(x, y, rtol=0, atol=1e-10, equal_nan=True)


def same(df, other, keys):
    def clean(d):
        return d.set_index(keys, verify_integrity=True).sort_index().sort_index(axis=1)

    pd.testing.assert_frame_equal(
        clean(df), clean(other), rtol=0, atol=1e-10, check_dtype=False
    )


def read(root, stem, expected):
    path = root / (stem + ".zip")
    assert (
        sha(path.read_bytes())
        == expected
        == (root / (stem + ".zip.sha256")).read_text().split()[0]
    )
    with zipfile.ZipFile(path) as f:
        assert f.testzip() is None and len(f.namelist()) == len(set(f.namelist()))
        data = {k: f.read(k) for k in f.namelist()}
    checks = data.pop("SHA256SUMS").decode().splitlines()
    assert {line.split()[1]: line.split()[0] for line in checks} == {
        k: sha(b) for k, b in data.items()
    }
    meta = json.loads(data.pop("manifest.json"))
    tables = {k[:-4]: pd.read_csv(io.BytesIO(b)) for k, b in data.items()}
    assert meta["rows"] == {k: len(v) for k, v in tables.items()}
    return meta, tables


def pool(s):
    p = (
        s.groupby(["dataset", "arm", "alpha"], as_index=False)[METRICS]
        .sum()
        .sort_values(["dataset", "arm", "alpha"], ascending=[True, True, False])
    )
    p["precision"] = p.TP / (p.TP + p.FP)
    p["recall"] = p.TP / (p.TP + p.FN)
    p["F1"] = 2 * p.TP / (2 * p.TP + p.FP + p.FN).clip(lower=1)
    p["best"] = (
        p.groupby(["dataset", "arm"]).F1.rank(method="first", ascending=False) == 1
    )
    return p


def transitions(e, by, old, arms):
    rows = []
    for group, part in e.groupby(by):
        for name in arms:
            for kind in ["hit", "peak"]:
                left = part[old + "_" + kind].astype(bool)
                right = part[name + "_" + kind].astype(bool)
                rows.append(
                    [
                        *group,
                        name,
                        kind,
                        len(part),
                        (left & right).sum(),
                        (left & ~right).sum(),
                        (~left & right).sum(),
                        (~left & ~right).sum(),
                    ]
                )
    return pd.DataFrame(
        rows, columns=[*by, "arm", "kind", "n", "retained", "lost", "gained", "neither"]
    )


def verify(root):
    meta, t = read(root, "hl_cpu", SHA)
    base, old = read(root, "v3_readout", OLD)
    assert meta["status"] == "COMPLETE" and meta["base_zip"] == OLD
    assert meta["base_design"] == base["design"] and meta["rows"] == COUNTS
    for d, files in [
        (PLAN, meta["files"]),
        (PLAN.parent, meta["previous_scripts"]),
        (PLAN.parent, base["design"]["scripts"]),
    ]:
        for path, h in files.items():
            assert sha((d / path).read_bytes()) == h, path
    pack = root / "s12-explore-20261219.tar.gz"
    assert sha(pack.read_bytes()) == PACK
    with tarfile.open(pack) as f:

        def get(name):
            return f.extractfile("pack_explore_20261219/paper11/" + name).read()

        for filename, h in base["design"]["inputs"].items():
            assert sha(get(filename)) == h
        inv = pd.read_csv(io.BytesIO(get("inventory.csv")))
        inv["known"] = inv.series.isin(
            pd.read_csv(io.BytesIO(get("matches.csv"))).series
        )
    inv["key"] = inv.series.map(lambda s: sha(s.encode())[:24])
    assert (
        inv.key.nunique() == len(inv) == 492
        and inv.input_sha.nunique() == 488
        and inv.known.sum() == 71
    )
    s, e, a, m, c = (
        t[k] for k in ["series", "events", "alarms", "paired_marks", "ceilings"]
    )
    keys = inv.set_index("key")
    for g in [s, e, a, m, c]:
        assert g.key.map(keys.dataset).equals(g.dataset)
        assert set(g.alpha) == set(AX) and not g.isna().any().any()
    cols = ["key", "alpha"]
    same(
        s[s.arm.isin(old["series"].arm.unique())],
        old["series"][s.columns],
        cols + ["arm"],
    )
    same(e[old["events"].columns], old["events"], cols + ["event"])
    same(pool(s), t["per_alpha"], ["dataset", "arm", "alpha"])
    assert (s[METRICS] >= 0).all().all()
    assert s.groupby(cols).arm.nunique().eq(15).all() and s.key.nunique() == 492
    data = s.set_index(["arm", *cols], verify_integrity=True)[METRICS].sort_index()
    pd.testing.assert_frame_equal(data.loc["H"], data.loc["post50"])
    pd.testing.assert_frame_equal(data.loc["H"], data.loc["P"])
    assert set(a.span) == set(e.scope) == set(SCOPES)
    assert a.P.eq(1).all() and a.short_pairs.between(0, a.pairs).all()
    assert ((a.pairs != 0) | ((a.H_exact + a.L_exact) == 0)).all()
    assert a[a.span == "one"].pairs.le(1).all()
    assert (
        a.loc[a.span == "one", "H_exact"] == a.loc[a.span == "one", "L_exact"]
    ).all()
    for method, test in [
        ("HL", "strong_L"),
        ("HH", "strong_raw_H"),
        ("SHIFT", "shift_L"),
    ]:
        eq(a[method], a.CORE | a[test])
    eq(a.groupby(cols).HL.sum(), a.groupby(cols).RANK.sum())
    assert (a[FILTERS].ge(a.CORE, axis=0)).all().all() and a.loc[
        a.alpha < 0.1, FILTERS
    ].eq(1).all().all()
    for arm in FILTERS:
        sub = a[a[arm] == 1]
        d = sub.assign(FP=sub.pairs == 0).groupby(cols)[["pairs", "FP"]].sum()
        target = data.loc[arm]
        eq(d.reindex(target.index, fill_value=0), target[["TP", "FP"]])
        for kind in ["hit", "peak"]:
            assert e[arm + "_" + kind].le(e["P_" + kind]).all()
    for arm in [*FILTERS, "L", "G", "H", "S"]:
        target = data.loc[arm]
        eq(
            (1 - e[arm + "_hit"])
            .groupby([e.key, e.alpha])
            .sum()
            .reindex(target.index, fill_value=0),
            target.FN,
        )
        assert (e[arm + "_peak"] <= e[arm + "_hit"]).all()
    same(
        transitions(e, ["dataset", "alpha", "scope"], "H", FILTERS),
        t["transitions"],
        ["dataset", "alpha", "scope", "arm", "kind"],
    )
    marks = ["key", "alpha", "scope", "arm"]
    assert (
        not m.duplicated(marks + ["mark"]).any()
        and m.groupby(marks).mark.nunique().eq(7).all()
    )
    std = m[m.mark == "ewma"].set_index(marks)
    cmp = m.join(std[["exact", "hit"]], on=marks, rsuffix="_base")
    assert (cmp.hit == cmp.hit_base).all() and cmp.exact.between(0, cmp.hit).all()
    eq(cmp.exact - cmp.exact_base, cmp.gained - cmp.lost)
    groups = ["dataset", "arm", "alpha", "scope", "mark"]
    same(
        m.groupby(groups, as_index=False)[
            ["events", "hit", "exact", "lost", "gained"]
        ].sum(),
        t["peaks"],
        groups,
    )
    for arm, mark, key in [("H", "local", "P")] + [(k, "ewma", k) for k in "LGHS"]:
        d = m[(m.arm == arm) & (m.mark == mark)]
        g = e.groupby(cols + ["scope"])
        expected = g.agg(
            events=("event", "size"),
            hit=(key + "_hit", "sum"),
            exact=(key + "_peak", "sum"),
        ).reset_index()
        same(d[expected.columns], expected, cols + ["scope"])
    same(m[m.arm == "H"], m[m.arm == "post50"].assign(arm="H"), marks + ["mark"])
    assert not c.duplicated(cols + ["arm", "scope"]).any()
    maps = reconstruct(t)
    assert len(maps) == 1476
    print(
        "Verified files, source, base scores, filters, flags and ceilings", flush=True
    )
    return t, inv, maps
