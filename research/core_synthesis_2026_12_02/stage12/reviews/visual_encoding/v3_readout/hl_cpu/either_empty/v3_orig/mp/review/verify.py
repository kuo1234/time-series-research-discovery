"""Verify the sealed result bundle and, when available, replay sealed scores."""

import argparse
import io
import itertools
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
MP = ROOT.parent
sys.path.insert(0, str(MP))
import evaluate as ev
import lab
import signals as sg
from signals import cohort, trial

BUNDLE = "5dc873fe43fef3731b32722b9944338c1b112441e9657aed45b9660a13f78078"
SEAL = "5a4db05f95b05b7b1213358ebc9b0028936518ef7ad651883467a5347336e50f"
NAMES = list(ev.DETECTORS) + ["local_P", "overview_P", "rot1", "rot2", "rot3"]
ALPHAS = (0.1, 0.01, 0.001)


def read(path):
    assert cohort.digest(path) == BUNDLE
    with zipfile.ZipFile(path) as z:
        assert len(set(z.namelist())) == len(z.namelist()) == 14 and z.testzip() is None
        data = {n: z.read(n) for n in z.namelist()}
    check = {
        k: h
        for h, k in (
            line.split() for line in data.pop("SHA256SUMS").decode().splitlines()
        )
    }
    assert check == {k: cohort.sha(v) for k, v in data.items()}
    assert check["seal.json"] == SEAL
    seal = json.loads(data.pop("seal.json"))
    assert seal["config"] == json.loads(data.pop("config.json"))
    tables = {Path(k).stem: pd.read_csv(io.BytesIO(v)) for k, v in data.items()}
    return seal, tables


def metadata(seal, eu):
    cfg = seal["config"]
    assert cfg["device"] == "cuda" and cfg["batch"] == 16
    ref = lab.config("full", eu, "cpu", 16)
    for k in ["mode", "code", "seed", "weights", "evaluator"]:
        assert ref[k] == cfg[k], k
    assert len(seal["receipts"]) == 576
    pairs = set()
    keys = set()
    n = 0
    last = None
    for (m, x, y), r in zip(lab.cases("full"), seal["receipts"], strict=True):
        for k in ["source", "key", "pair", "T", "windows", "input_sha"]:
            assert r[k] == m[k], k
        assert r["key"] not in keys
        keys.add(r["key"])
        assert set(r["scores"]) == set(NAMES)
        assert r["scores"]["B"] == r["scores"]["B11"]
        assert r["scores"]["D"] == r["scores"]["D111"]
        n += r["windows"]
        if not y.any():
            assert last is None
            last = m["pair"], x
        else:
            assert last[0] == m["pair"] and m["pair"] not in pairs
            pairs.add(m["pair"])
            assert np.array_equal(x != last[1], y)
            last = None
    assert n == 30528 and len(pairs) == 288 and last is None
    print(
        "Verified code, 576 inputs, 288 pairs, 30528 windows per view, B11 and D111 digests"
    )


def audit(t):
    a = t["thresholds"]
    assert len(a) == 240 and not a.duplicated(["arm", "source", "alpha"]).any()
    assert a.events.eq(72).all()
    for f in [a, t["duration"], t["by_source"], t["overall"]]:
        assert (f.TP == f.distinct + f.repeated).all() and (
            f.FN == f.events - f.distinct
        ).all()
        assert (f.alerts == f.TP + f.FP).all()  # one truth per injected sample
    assert np.allclose(a.F1, 2 * a.TP / (2 * a.TP + a.FP + a.FN), rtol=0, atol=1e-9)
    fixed = a[a.alpha == 0.1]
    idx = ["source", "arm"]
    best = a.groupby(idx).F1.max()
    assert np.allclose(a[a.alpha == 0.001].set_index(idx).sort_index().F1, best)
    b = t["by_source"].set_index(idx).sort_index()
    np.testing.assert_allclose(b.F1max, best)
    pd.testing.assert_frame_equal(
        b.drop(columns="F1max"), fixed.drop(columns="alpha").set_index(idx).sort_index()
    )
    overall = t["overall"].set_index("arm").sort_index()
    np.testing.assert_allclose(
        overall[["F1", "F1max"]], b.groupby("arm")[["F1", "F1max"]].mean()
    )
    for d in [fixed, t["duration"]]:
        pd.testing.assert_frame_equal(
            d.groupby("arm")[ev.MEASURES].sum(), overall[ev.MEASURES]
        )
    widths = t["duration"]
    assert len(widths) == 720 and widths.n.eq(16).all()
    assert (widths.events == 16 * widths.injected).all()
    for name, ref in [("events", "ref"), ("markers", "marker")]:
        m = t[name]
        q = m.groupby(["arm", ref, "length"], as_index=False).sum(numeric_only=True)
        pd.testing.assert_frame_equal(q, t[name + "_scope"].drop(columns="scope"))
        assert (m.peak <= m.hit).all() and (m.hit <= m.events).all()
        if name == "markers":
            assert (m.ceiling == m.hit).all()
            own = m[m.arm == m.marker].set_index(["source", "arm", "length"])
            x = m.join(own.peak.rename("base"), on=["source", "arm", "length"])
            assert (x.peak - x.base == x.gain - x.lost).all()
        else:
            for ref in ("A", "D"):
                for length, col in (("one", "one"), ("two60", "two60")):
                    base = b.xs(ref, level="arm")
                    x = m[(m.ref == ref) & (m.length == length)].set_index("source")
                    assert (x.hit - x.gain + x.lost == base.loc[x.index, col]).all()
                    assert (
                        x.peak - x.peak_gain + x.peak_lost
                        == base.loc[x.index, col + "_peak"]
                    ).all()
    sample = np.array(list(itertools.product(range(4), repeat=4)))
    for row in t["comparisons"].itertuples():
        d = (
            b.xs(row.arm, level="arm")[row.metric]
            - b.xs(row.ref, level="arm")[row.metric]
        ).to_numpy()
        loo = (sum(d) - d) / 3
        np.testing.assert_allclose(
            [row.delta, row.low, row.high, row.drop_min, row.drop_max],
            [
                d.mean(),
                *np.quantile(d[sample].mean(1), [0.025, 0.975]),
                loo.min(),
                loo.max(),
            ],
            atol=1e-9,
        )
        assert (row.win, row.tie, row.loss) == (
            (d > 0).sum(),
            (d == 0).sum(),
            (d < 0).sum(),
        )
    for name, base in [("index_scope", overall), ("index_source", b)]:
        for row in t[name].itertuples():
            y = base if name == "index_scope" else base.loc[row.source]
            f = "HRS" if row.arm == "D" else "XZ"
            j = f.index(row.switch)
            val = 0.0
            for bits in itertools.product("01", repeat=len(f)):
                if bits[j] == "1":
                    continue
                k = bits.count("1")
                coef = ([1 / 3, 1 / 6, 1 / 3] if f == "HRS" else [0.5, 0.5])[k]
                off = row.arm + "".join(bits)
                on = off[: j + 1] + "1" + off[j + 2 :]
                val += coef * (y.loc[on, row.metric] - y.loc[off, row.metric])
            assert abs(val - row.contribution) < 1e-8
    print(
        "Checked count identities, maxima, event changes, 256 ordered resamples, switch contributions"
    )


def replay(zip_path, seal, t, eu, local):
    assert (
        cohort.digest(zip_path)
        == "baa1a6a914ce8fd1af77e1db8e87e6ea93798302035f1beb38fbdbf774780c68"
    )
    local.mkdir(exist_ok=False, parents=True)
    with zipfile.ZipFile(zip_path) as z:
        paths = [k for k in z.namelist() if k.endswith(".npz") and "__MACOSX" not in k]
        bykey = {Path(k).stem: k for k in paths}
        assert len(paths) == len(bykey) == 576
        for m in seal["receipts"]:
            with np.load(io.BytesIO(z.read(bykey[m["key"]])), allow_pickle=False) as f:
                v = {k: f[k] for k in f.files}
            assert {k: cohort.sha(x.tobytes()) for k, x in v.items()} == m["scores"]
            sg.store(local, m, v)

    def items():
        for m, _, y in lab.cases("full"):
            yield m, y, sg.read(local, m)

    out, detail = ev.tables(items(), trial.load_eu(eu), {"new_pairs": cohort.FAMILIES})
    out["duration"] = lab.pair_stats(detail, "full")
    assert out.keys() == t.keys()
    for name, df in out.items():
        pd.testing.assert_frame_equal(
            df.reset_index(drop=True),
            t[name],
            check_dtype=False,
            check_exact=False,
            rtol=1e-8,
            atol=1e-9,
        )
    print("Replayed 14400 arrays, 34560 evaluation settings, all eleven sealed tables")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("bundle", type=Path)
    p.add_argument("evaluator", type=Path)
    p.add_argument("--points", type=Path)
    p.add_argument("--local", type=Path)
    args = p.parse_args()
    seal, t = read(args.bundle)
    metadata(seal, args.evaluator)
    audit(t)
    if args.points:
        assert args.local
        replay(args.points, seal, t, args.evaluator, args.local)


if __name__ == "__main__":
    main()
