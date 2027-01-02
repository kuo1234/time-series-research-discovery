"""Check the entire return against c84b724, the previous run and release records."""

import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ALPHA = (0.1, 0.01, 0.001)
ARMS = ["L", "G", "H", "S", "B0", "ORIG"]
COUNTS = ["TP", "FP", "FN"]
ZIP_SHA = "86bdfbf352e21662bdefcd898c94bc5d4a8ec0654e01d2220150289864f50ac5"
PACK_SHA = "76aa7ffde84429285696738d681f1d81e8b8540258bf00da514fd8ed3a16852e"
REF_SHA = "87dccfa0251ad5bf35a65b48881e4a1e9b8140c2faca8a4eef7ea92c6a75c742"
YAHOO = ["A1", "A2", "A3", "A4"]


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def same(a, b):
    np.testing.assert_allclose(a, b, atol=1e-11, rtol=0, equal_nan=True)


def table(a, b, idx):
    assert set(a) == set(b)
    left, right = [
        v.set_index(idx, verify_integrity=True).sort_index().sort_index(axis=1)
        for v in [a, b]
    ]
    pd.testing.assert_frame_equal(left, right, check_dtype=False, atol=1e-11, rtol=0)


def packed(root):
    d = root / "pack_explore_20261219"
    manifest = (d / "SHA256SUMS").read_bytes()
    assert digest(manifest) == PACK_SHA
    for line in manifest.decode().splitlines():
        v, n = line.split(maxsplit=1)
        assert digest((d / n).read_bytes()) == v, n
    return d


def verify(root):
    base = packed(root) / "paper11"
    z = root / "v3_readout.zip"
    assert (
        digest(z.read_bytes())
        == (root / "v3_readout.zip.sha256").read_text().split()[0]
        == ZIP_SHA
    )
    with zipfile.ZipFile(z) as archive:
        assert archive.testzip() is None and len(archive.namelist()) == 9
        contents = {s: archive.read(s) for s in archive.namelist()}
    sums = contents.pop("SHA256SUMS").decode().splitlines()
    assert len(sums) == 8 and {n: digest(v) for n, v in contents.items()} == {
        n: v for v, n in (s.split(maxsplit=1) for s in sums)
    }
    meta = json.loads(contents.pop("manifest.json"))
    design = meta["design"]
    assert meta["status"] == "COMPLETE"
    for directory, group in [(base, "inputs"), (ROOT, "scripts")]:
        for n, v in design[group].items():
            assert digest((directory / n).read_bytes()) == v, n
    assert (
        design["refine"] == digest((root / "paper_refine.csv").read_bytes()) == REF_SHA
    )
    assert (
        design["evaluator"]
        == "1bc86c8475c303c9232e96d3aaa0812ecd3908f3ddec391ec7caf962044626ae"
    )
    label = ROOT.parents[4] / "vlm4ts_o1_temporal_scale/g1/g1_pilot_metrics.py"
    assert design["label_code"] == digest(label.read_bytes())
    assert meta["runtime"]["pins"] == (base / "pin/PIN").read_text().split()
    assert (
        meta["runtime"]["weights"]
        == (base / "upstream.sha256").read_text().splitlines()[-1].split()[0]
    )
    data = {Path(k).stem: pd.read_csv(io.BytesIO(v)) for k, v in contents.items()}
    assert (
        {k: len(v) for k, v in data.items()}
        == meta["rows"]
        == {
            "series": 8856,
            "events": 7047,
            "hashes": 492,
            "per_alpha": 198,
            "anchors": 2177,
            "transitions": 360,
            "contrasts": 45,
        }
    )
    inv = pd.read_csv(base / "inventory.csv")
    inv["key"] = inv.series.map(lambda s: digest(s.encode())[:24])
    inv["known"] = inv.series.isin(pd.read_csv(base / "matches.csv").series)
    assert (
        inv.key.nunique() == len(inv) == 492
        and inv.known.sum() == 71
        and inv.input_sha.nunique() == 488
    )
    assert meta["pilot"] == list(
        dict.fromkeys(
            [
                *inv.drop_duplicates("dataset").key,
                inv.loc[inv["T"].idxmax(), "key"],
                inv[inv.events == 0].key.iloc[0],
            ]
        )
    )
    keys = inv.set_index("key")
    for name in ["series", "events", "anchors"]:
        q = data[name]
        assert q.key.map(keys.dataset).equals(q.dataset)
    # Compare L pixel, embedding and score hashes independently to both GPU logs.
    logs = [
        json.loads(row)
        for i in (0, 1)
        for row in (base / f"gpu{i}.log").read_text().splitlines()
        if row.startswith('{"i":') and '"V3"' in row
    ]
    saved = pd.DataFrame(logs).merge(inv[["key", "series"]], validate="1:1")
    h = data["hashes"]
    table(
        h[["key", "pixel_sha", "l12_sha", "L_sha"]],
        saved[["key", "pixel_sha", "l12_sha", "sha"]].rename(columns={"sha": "L_sha"}),
        ["key"],
    )
    for field in set(h) - {"key"}:
        assert h[field].str.fullmatch("[0-9a-f]{64}").all()
        assert (
            h[field].nunique() == 488
            and h.groupby(h.key.map(keys.input_sha))[field].nunique().eq(1).all()
        )

    s = data["series"]
    assert (
        not s.duplicated(["key", "arm", "alpha"]).any()
        and set(s.arm) == set(ARMS)
        and set(s.alpha) == set(ALPHA)
    )
    assert (s[COUNTS] >= 0).all().all() and (s.FN <= s.key.map(keys.events)).all()
    assert (s.FN + s.TP >= s.key.map(keys.events)).all()
    prev = pd.read_csv(base / "series.csv")
    rows = []
    for row in prev[prev.arm != "V4"].to_dict("records"):
        for j, alpha in enumerate(ALPHA):
            rows.append(
                {
                    "key": digest(row["series"].encode())[:24],
                    "arm": "L" if row["arm"] == "V3" else row["arm"],
                    "alpha": alpha,
                    **{k: row[k + str(j)] for k in COUNTS},
                }
            )
    want = pd.DataFrame(rows)
    table(
        s[s.arm.isin(["ORIG", "B0", "L"])][want.columns], want, ["key", "arm", "alpha"]
    )
    loc = s[s.arm.isin(ARMS[:4])].copy()
    trace = loc[
        ["L_gone", "L_still_false", "L_absorbed", "new_disjoint_FP", "multi_truth"]
    ]
    assert (trace >= 0).all().all() and (trace % 1 == 0).all().all()
    assert (loc.new_disjoint_FP <= loc.FP).all() and (
        2 * loc.multi_truth <= loc.TP
    ).all()
    orig = loc[loc.arm == "L"].set_index(["key", "alpha"]).FP
    same(
        trace.iloc[:, :3].sum(axis=1),
        orig.reindex(pd.MultiIndex.from_frame(loc[["key", "alpha"]])).values,
    )
    assert (
        loc.loc[loc.arm == "L", "L_still_false"] == loc.loc[loc.arm == "L", "FP"]
    ).all()

    e = data["events"]
    m = data["anchors"]
    ev = ["key", "event"]
    assert not e.duplicated([*ev, "alpha"]).any() and set(e.alpha) == set(ALPHA)
    assert (
        e.groupby(ev).scope.nunique().eq(1).all() and e.groupby(ev).size().eq(3).all()
    )
    x = e[e.alpha == 0.1]
    assert x.scope.value_counts().to_dict() == {"one": 1869, "two60": 308, "long": 172}
    assert (
        x.groupby("key").size().reindex(keys.index, fill_value=0) == keys.events
    ).all()
    assert x.event.ge(0).all() and x.event.lt(x.key.map(keys.events)).all()
    table(x[x.scope != "long"][ev + ["scope"]], m[ev + ["scope"]], ev)
    assert m[ARMS[:5]].isin([0, 1]).all().all()
    for arm in ARMS[:4]:
        hits, peaks = e[arm + "_hit"], e[arm + "_peak"]
        assert (
            hits.isin([0, 1]).all()
            and peaks.isin([0, 1]).all()
            and peaks.le(hits).all()
        )
        # Increasing the threshold cannot add covered truth points.
        z = e.pivot(index=ev, columns="alpha", values=arm + "_hit")
        assert (z[0.001] <= z[0.01]).all() and (z[0.01] <= z[0.1]).all()
        fn = (1 - hits).groupby([e.key, e.alpha]).sum()
        ref = s[s.arm == arm].set_index(["key", "alpha"]).FN
        same(fn.reindex(ref.index, fill_value=0), ref)
    old = pd.read_csv(root / "paper_refine.csv")
    for name, arm in [("B0", "B0"), ("V3", "L")]:
        selected = old[
            (old.arm == name) & (old.policy == "mean") & (old.scope != "short")
        ].set_index(["key", "scope"])
        agg = (
            m.groupby(["key", "scope"])[arm]
            .agg(["size", "sum"])
            .reindex(selected.index, fill_value=0)
        )
        same(agg, selected[["events", "exact"]])
    return inv, data
