"""CPU regression tests. No external target annotations or weights required."""

import argparse
import importlib.util
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

import cohort
import method
import protocol


def previous(path):
    assert (
        cohort.digest(path)
        == "c86892e61b3430a52074069e99ebe0eeb2dff0fda2c8832dbdc8d88a1d3186e8"
    )
    with zipfile.ZipFile(path) as z:
        a, e, s = [
            pd.read_csv(z.open(k + ".csv")) for k in ["alarms", "events", "series"]
        ]
    a = a[a.alpha == 0.1]
    e = e[e.alpha == 0.1]
    s = s[s.arm == "H"].copy()
    fallback = set()
    selected = []
    for key, g in a.groupby("key"):
        either = method.union_masks(
            {"HL": g.HL.to_numpy(bool), "HH": g.HH.to_numpy(bool)}
        )
        if not either.any():
            fallback.add(key)
        selected.append(g[method.restore(either)])
    assert len(fallback) == 117
    kept = pd.concat(selected)
    assert len(kept) == 1476  # 941 touching alerts yield 1,192 TP pairs.
    clean = set(s.key) - set(e.key)
    assert len(clean) == 4 and not fallback.intersection(clean)
    for frame, expected, fp in [(a, 43, 410), (kept, 12, 241)]:
        normal = frame[frame.key.isin(clean)]
        assert (
            len(normal) == expected
            and normal.key.nunique() == 4
            and normal.pairs.sum() == 0
        )
        assert frame[frame.pairs.eq(0)].key.nunique() == fp
        assert frame.key.nunique() == 490
    for kind, n in [("hit", 1038), ("peak", 250)]:
        bits = e["HL_" + kind] | e["HH_" + kind]
        flag = bits.where(~e.key.isin(fallback), e["P_" + kind])
        assert flag[e.scope != "long"].sum() == n
        if kind == "hit":
            missed = (1 - flag).groupby(e.key).sum()
    for field, group in {
        "TP": kept.groupby("key").pairs.sum(),
        "FP": kept.pairs.eq(0).groupby(kept.key).sum(),
        "FN": missed,
    }.items():
        u = s.alpha == 0.1
        s.loc[u, field] = s.loc[u, "key"].map(group).fillna(0).astype(int)
    assert tuple(s.loc[u, ["TP", "FP", "FN"]].sum()) == (1192, 535, 1184)
    per = method.experiment.pool(s)
    val = per[per.best].F1.mean()
    assert abs(val - 0.625393799) < 1e-9
    print("HL ledger replay", val)


def cases():
    x = np.zeros(100)
    ix = np.array([[1, 3], [5, 7], [12, 17], [23, 25]])
    s, h, l = x.copy(), x.copy(), x.copy()
    s[1] = h[5] = l[13] = l[14] = 1
    m, _, _, loc, _ = method.select(ix, s, h, l)
    np.testing.assert_array_equal(m["either_empty"], [True, True, True, False])
    assert loc[2] == 13
    assert m["matched"].sum() == 3
    m, *_ = method.select(ix, x, x, x)
    assert m["either_empty"].all() and not m["either"].any()
    assert m["top1"].sum() == 1 and m["top1"][0]
    assert not method.restore(np.empty(0, bool)).size
    test = list(cohort.stress())
    assert len(test) == 576 and sum(r["windows"] for r, x, y in test) == 30528
    for (u, a, p), (v, b, q) in zip(test[::2], test[1::2], strict=True):
        assert u["pair"] == v["pair"] and not p.any() and q.sum() in cohort.WIDTHS
        np.testing.assert_array_equal(a != b, q)
    print("Selection and 288 pairs OK")


def end_to_end(work, eu):
    (work / "local").mkdir()
    for name in ("config", "runtime", "pilot", "roster"):
        protocol.locked(work / (name + ".json"), {})
    cases = []
    for i, src in enumerate(cohort.SOURCES + cohort.FAMILIES):
        m = {
            "cohort": "external" if i < 6 else "stress",
            "source": src,
            "pair": str(i),
            "key": str(i),
            "T": 100,
            "input_sha": "fixture",
        }
        x = np.zeros(100, dtype=np.float32)
        if i:
            x[3:8] = 1
            x[23:28] = 1
        y = np.zeros(100, bool)
        if i % 3:
            y[[3, 6, 7]] = True
        data = np.arange(100, dtype=float)
        if i >= 6:
            m["pair"] = str(i // 2)
            m["source"] = cohort.FAMILIES[(i - 6) // 2]
            y[:] = False
            if i % 2:
                y[3:5] = True
                data[y] += 2 * data.std()
        cases.append((m, data, y))
        points = {k: x.copy() for k in method.POINTS}
        f = work / "local" / (str(i) + ".npz")
        np.savez(f, **points)
        pred, diag = method.predict(points, eu)
        got = method.assess(m, pred, diag, y, eu)[0][0]
        if i >= 6:
            assert got["two60_upper"] == int(i % 2)
        elif i % 3:
            assert got["short_covered"] == 2 and got["short_upper"] == 1
        if i < 6:
            assert (got["TP"], got["FP"], got["FN"]) == (
                (2, 1, 0) if i % 3 else (0, 2 if i else 0, 0)
            )
        protocol.locked(f.with_suffix(".json"), protocol.receipt(m, f, points, pred))
    revealed = []

    def fake_records(work, labels=False):
        if labels:
            revealed.append(True)
        for m, x, y in cases:
            yield m, x, y if labels else None

    with patch.object(protocol, "records", fake_records):
        h = protocol.seal(work, eu)
        damaged = work / "local/3.json"
        original = damaged.read_text()
        for wrong in (True, False):
            if not wrong:
                damaged.write_text("{}")
            try:
                protocol.finish(work, eu, "0" * 64 if wrong else h)
            except AssertionError:
                assert not revealed
            else:
                raise RuntimeError("failed to block unsealed scores")
        damaged.write_text(original)
        scores = work / "local/3.npz"
        raw = scores.read_bytes()
        with np.load(scores, allow_pickle=False) as z:
            modified = {k: z[k] for k in z.files}
        modified["L"][0] = 0.125
        np.savez(scores, **modified)
        try:
            protocol.finish(work, eu, h)
        except AssertionError:
            assert not revealed
        else:
            raise RuntimeError("modified point scores accepted")
        scores.write_bytes(raw)
        with patch("builtins.print"):
            protocol.finish(work, eu, h)
        assert revealed == [True]
    with zipfile.ZipFile(work / "either_empty.zip") as z:
        for line in z.read("SHA256SUMS").decode().splitlines():
            expected, name = line.split()
            assert cohort.sha(z.read(name)) == expected
        probe = pd.read_csv(z.open("probe.csv"))
        assert len(probe) == 2 * 23 and probe.clean_hit.equals(probe.injected_hit)
        assert len(pd.read_csv(z.open("series.csv"))) == 10 * 23 * 3
    print("Temporary CPU fixture OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("evaluator", type=Path)
    parser.add_argument("--hl", type=Path)
    args = parser.parse_args()
    assert (
        cohort.digest(args.evaluator)
        == "1bc86c8475c303c9232e96d3aaa0812ecd3908f3ddec391ec7caf962044626ae"
    )
    spec = importlib.util.spec_from_file_location("eu", args.evaluator)
    eu = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(eu)
    cases()
    if args.hl:
        previous(args.hl)
    with TemporaryDirectory() as d:
        end_to_end(Path(d), eu)
