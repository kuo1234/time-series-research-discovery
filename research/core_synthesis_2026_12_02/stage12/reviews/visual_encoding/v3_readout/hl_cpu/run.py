"""CPU follow-up on the original machine. No model, weights or network required."""

import argparse
import io
import json
import os
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

import rules
import statistics_hl as stats

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
sys.path[:0] = [str(PARENT / "review"), str(PARENT)]
import peak_probe as probe
from experiment import pool
from verify import ZIP_SHA, digest

SOURCE = {
    "review/peak_probe.py": "f3327630082061f68c1bd5b690dde8b2a0e64ca3cb424a898a87236e6d9ffade",
    "review/verify.py": "edd83f56b246e71e8084156e2607a97a553d783a5f8ad5a66039888fa6a023e2",
    "lab_run.py": "703ce7a069eb4b7abc0c0294d54de21aca6d75986000aa79bfb53ea55109df24",
    "experiment.py": "7d7fd23710f3e9a1dc9616cc13241718a2ca6968a5b497d3cf484a5c78364427",
}
METRICS = ["TP", "FP", "FN"]


def check_inputs(paper, work):
    for path, h in SOURCE.items():
        assert digest((PARENT / path).read_bytes()) == h, path
    z = work / "v3_readout.zip"
    assert digest(z.read_bytes()) == ZIP_SHA, (
        "v3_readout.zip differs from the reviewed release"
    )
    with zipfile.ZipFile(z) as bundle:
        assert bundle.testzip() is None
        manifest = json.loads(bundle.read("manifest.json"))
        old = {
            k: pd.read_csv(io.BytesIO(bundle.read(k + ".csv")))
            for k in ["series", "events", "contrasts"]
        }
    for path, h in manifest["design"]["inputs"].items():
        assert digest((paper / path).read_bytes()) == h, path
    sys.path[:0] = [str(paper / "pin"), str(paper)]
    import inventory as src

    for module, key in [(src.eu, "evaluator"), (src.gp, "label_code")]:
        assert digest(Path(module.__file__).read_bytes()) == manifest["design"][key], (
            key
        )
    inv = pd.read_csv(paper / "inventory.csv")
    inv["key"] = inv.series.map(lambda s: digest(s.encode())[:24])
    assert len(inv) == inv.key.nunique() == 492
    return src.eu, inv, old, manifest["design"]


def score_one(meta, truth, signals, evaluator):
    assert set(signals) == set(rules.BASE)
    series, marks, bits, events, ledger, limits = [[] for _ in range(6)]
    for alpha in rules.ALPHAS:
        # Keep all seven previous readouts and seven peak choices for parity.
        counts, loc, flags = probe.inspect(meta, truth, signals, alpha)
        series.extend(counts)
        bits.extend(flags)
        marks.extend(loc)
        ix, smoothed, _, _ = probe.detect(signals["H"], alpha)
        native, _, smooth = evaluator.compute_detection_intervals(
            signals["H"], alpha, smoothing=True
        )
        assert [(int(l), int(r - 1)) for l, r in ix] == list(map(tuple, native))
        np.testing.assert_array_equal(smoothed, smooth)
        main, local, keep, support = rules.decide(
            ix, smoothed, signals["H"], signals["L"]
        )
        if alpha < 0.1:
            assert all(mask.all() for mask in keep.values())
        info = {**meta, "alpha": alpha}
        new, paired, alarms = rules.assess(
            info, truth, ix, main, local, keep, support, evaluator
        )
        series.extend(new)
        events.extend(paired)
        ledger.extend(alarms)
        limits.extend(rules.ceilings(info, truth, ix, keep, flags, paired))
    return series, marks, bits, events, ledger, limits


def validate(q, events, ledger, old):
    idx = ["key", "alpha"]
    c = q.set_index([*idx, "arm"], verify_integrity=True)[METRICS]
    assert len(c) == 492 * 3 * len(rules.ALL) and set(q.arm) == set(rules.ALL)
    h = c.xs("H", level="arm").sort_index()
    assert len(events) == 7047 and not events.duplicated([*idx, "event"]).any()
    assert not ledger.duplicated([*idx, "alert"]).any()
    previous = old["events"].set_index([*idx, "event"]).sort_index()
    current = events.set_index([*idx, "event"]).sort_index()
    shared = ["dataset", "scope", "H_hit", "H_peak"]
    pd.testing.assert_frame_equal(current[shared], previous[shared], check_dtype=False)
    for name in rules.NEW:
        v = c.xs(name, level="arm").sort_index()
        assert (v.TP <= h.TP).all() and (v.FP <= h.FP).all() and (v.FN >= h.FN).all()
        mask = v.index.get_level_values("alpha") < 0.1
        pd.testing.assert_frame_equal(v[mask], h[mask], check_dtype=False)
        if name == "P":
            pd.testing.assert_frame_equal(v, h, check_dtype=False)
        filtered = ledger[ledger[name] == 1]
        got = (
            filtered.assign(false=filtered.pairs == 0)
            .groupby(idx)[["pairs", "false"]]
            .sum()
        )
        np.testing.assert_array_equal(
            got.reindex(v.index, fill_value=0), v[["TP", "FP"]]
        )
        misses = (1 - events[name + "_hit"]).groupby([events.key, events.alpha]).sum()
        np.testing.assert_array_equal(misses.reindex(v.index, fill_value=0), v.FN)
    np.testing.assert_array_equal(
        ledger.groupby(idx).HL.sum(), ledger.groupby(idx).RANK.sum()
    )
    assert (events.P_hit == events.H_hit).all()
    assert (events.HL_peak <= events.P_peak).all()
    assert len(events[events.alpha == 0.1]) == 2349
    assert tuple(h.xs(0.1, level="alpha").sum()) == (1470, 1701, 957)


def finish(frames, old, inv, work):
    series, marks, bits, events, ledger, limits = map(pd.DataFrame, frames)
    probe.check_lab(work, series, bits)
    assert len(series) == 492 * 3 * 13 and len(bits) == 2349 * 3 * 7
    controls = old["series"][old["series"].arm.isin(["ORIG", "B0"])]
    q = pd.concat([series, controls[series.columns]], ignore_index=True)
    validate(q, events, ledger, old)
    idx = ["key", "dataset", "alpha", "event", "scope"]
    e = events.merge(
        old["events"][idx + ["L_hit", "L_peak", "G_hit", "G_peak", "S_hit", "S_peak"]],
        on=idx,
        validate="1:1",
    )
    assert len(e) == 7047
    check = marks[(marks.arm == "H") & (marks.mark == "local")].set_index(
        ["key", "alpha", "scope"]
    )
    exact = e.groupby(["key", "alpha", "scope"]).P_peak.sum().sort_index()
    pd.testing.assert_series_equal(
        check.exact.sort_index(), exact, check_names=False, check_dtype=False
    )
    grouped = marks.groupby(
        ["dataset", "arm", "alpha", "scope", "mark"], as_index=False
    )[["events", "hit", "exact", "gained", "lost"]].sum()
    per = pool(q)
    assert len(per) == 495 and per.best.sum() == 165
    diff, diag = stats.summarize(q, e, inv)
    both = old["contrasts"].merge(diff, on=["subset", "left", "right"], validate="1:1")
    assert len(both) == 15
    for k in ["F1_left", "F1_right", "delta", "lo", "hi"]:
        np.testing.assert_allclose(both[k + "_x"], both[k + "_y"], rtol=0, atol=1e-10)
    assert len(limits) == 492 * 3 * 2 * 4
    lost = limits[
        (limits.arm == "P") & (limits.scope == "lost_short") & (limits.alpha == 0.1)
    ]
    assert (lost.events.sum(), lost.covered.sum()) == (40, 28)
    assert len(marks) == 1611 * 7 * 7 and len(grouped) == 2940
    assert len(diff) == 126 and len(diag) == 39
    return {
        "ceilings": limits,
        "series": q,
        "per_alpha": per,
        "events": e,
        "alarms": ledger,
        "paired_marks": marks,
        "peaks": grouped,
        "contrasts": diff,
        "diagnostics": diag,
        "transitions": stats.transitions(e),
    }


def publish(out, tables, source):
    manifest = {
        "base_zip": ZIP_SHA,
        "base_design": source,
        "previous_scripts": SOURCE,
        "files": {
            k: digest((HERE / k).read_bytes())
            for k in [
                "run.py",
                "run.sh",
                "rules.py",
                "statistics_hl.py",
                "README.md",
                "RUN.md",
                "test_cpu.py",
            ]
        },
        "versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
        },
        "rows": {k: len(t) for k, t in tables.items()},
        "status": "COMPLETE",
    }
    data = {
        k + ".csv": t.to_csv(index=False, float_format="%.12g").encode()
        for k, t in tables.items()
    }
    data["manifest.json"] = (
        json.dumps(manifest, sort_keys=True, indent=2) + "\n"
    ).encode()
    data["SHA256SUMS"] = "".join(
        f"{digest(v)}  {k}\n" for k, v in data.items()
    ).encode()
    out.mkdir(parents=True, exist_ok=False)
    dest = out / "hl_cpu.zip"
    tmp = out / "hl_cpu.part"
    with zipfile.ZipFile(tmp, "x", zipfile.ZIP_DEFLATED) as bundle:
        for name, b in data.items():
            bundle.writestr(name, b)
    with zipfile.ZipFile(tmp) as bundle:
        assert bundle.testzip() is None and all(
            bundle.read(k) == v for k, v in data.items()
        )
    tmp.replace(dest)
    checksum = digest(dest.read_bytes())
    (out / "hl_cpu.zip.sha256").write_text(checksum + "  hl_cpu.zip\n")
    print("COMPLETE", checksum, "hl_cpu.zip")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["paper", "work", "out"]:
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    paper, work, out = map(Path.resolve, [args.paper, args.work, args.out])
    assert not out.exists() and not any(out.is_relative_to(d) for d in [paper, work]), (
        "use a fresh output directory outside inputs"
    )
    os.chdir(paper)
    evaluator, inv, old, source = check_inputs(paper, work)
    frames = [[] for _ in range(6)]
    for i, (meta, truth, points) in enumerate(probe.lab(paper, work), 1):
        result = score_one(meta, truth, points, evaluator)
        for bag, block in zip(frames, result, strict=True):
            bag.extend(block)
        if i % 50 == 0 or i == 492:
            print("scored", i, flush=True)
    tables = finish(frames, old, inv, work)
    print("PARITY OK", len(tables["series"]), "rows")
    publish(out, tables, source)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("do not disable checks")
    main()
