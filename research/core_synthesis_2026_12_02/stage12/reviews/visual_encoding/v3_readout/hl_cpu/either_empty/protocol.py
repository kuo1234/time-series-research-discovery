"""Separate selection, blind inference, sealing and label scoring."""

import argparse
import json
import os
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

import cohort
import method

import lab_run  # isort: skip
import report
from cohort import ROOT, digest, sha


def read(f):
    return json.loads(f.read_text())


def locked(f, obj):
    if f.exists():
        assert read(f) == obj, "changed " + f.name
    else:
        lab_run.store(f, obj)


def prepare(base, work):
    cohort.download(work / "data")
    roster = [m for m, x, y in cohort.inputs(work / "data")]
    frame = pd.DataFrame(roster)
    assert len(frame) == frame.key.nunique() == frame.input_sha.nunique() == 618
    assert frame.groupby("cohort").windows.sum().to_dict() == {
        "external": 20687,
        "stress": 30528,
    }
    assert frame[frame.cohort == "stress"].pair.value_counts().eq(2).all()
    for f in (base / "inventory.csv", base / "pin/index.csv"):
        assert not set(frame.input_sha).intersection(pd.read_csv(f).input_sha)
    locked(work / "roster.json", roster)
    print("PREPARED", len(frame), frame.windows.sum())


def receipt(m, f, points, result):
    return {
        "key": m["key"],
        "input_sha": m["input_sha"],
        "cache": digest(f),
        "points": {k: sha(x.tobytes()) for k, x in points.items()},
        "prediction": method.prediction_sha(result),
    }


def cache(work, m, eu):
    f = work / "local" / (m["key"] + ".npz")
    with np.load(f, allow_pickle=False) as z:
        points = {k: z[k] for k in z.files}
    assert all(len(x) == m["T"] for x in points.values())
    pred, diag = method.predict(points, eu)
    obj = receipt(m, f, points, pred)
    assert obj == read(f.with_suffix(".json")), m["key"]
    return obj, pred, diag


def records(work, labels=False):
    roster = read(work / "roster.json")
    assert len(roster) == 618
    for expected, (m, x, y) in zip(
        roster, cohort.inputs(work / "data", labels), strict=True
    ):
        assert expected == m
        yield m, x, y


def encode(work, state, eu):
    import gpu

    for i, (m, x, _) in enumerate(records(work), 1):
        f = work / "local" / (m["key"] + ".npz")
        if f.with_suffix(".json").exists():
            cache(work, m, eu)
            continue
        print(i, m["source"], m["key"], m["windows"], "windows")
        p = gpu.points(x, eu, state)
        pred, _ = method.predict(p, eu)
        tmp = f.with_suffix(".part.npz")
        np.savez(tmp, **p)
        tmp.replace(f)
        locked(f.with_suffix(".json"), receipt(m, f, p, pred))
        cache(work, m, eu)
    print("ENCODED 618")


def seal(work, eu):
    receipts = [cache(work, m, eu)[0] for m, _, _ in records(work)]
    obj = {
        name: digest(work / name)
        for name in ["config.json", "runtime.json", "roster.json", "pilot.json"]
    }
    locked(work / "blind.json", {"files": obj, "receipts": receipts})
    return digest(work / "blind.json")


def package(work, tables):
    files = {
        k + ".csv": v.to_csv(index=False, lineterminator="\n").encode()
        for k, v in tables.items()
    }
    for name in ("config", "runtime", "roster", "pilot", "blind"):
        files[name + ".json"] = (work / (name + ".json")).read_bytes()
    files["SHA256SUMS"] = "".join(
        f"{sha(value)}  {k}\n" for k, value in sorted(files.items())
    ).encode()
    f = work / "either_empty.zip"
    if not f.exists():
        tmp = f.with_suffix(".part")
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as z:
            for k, v in files.items():
                z.writestr(k, v)
        tmp.replace(f)
    with zipfile.ZipFile(f) as z:
        assert set(z.namelist()) == set(files) and all(
            z.read(k) == v for k, v in files.items()
        )
    print("COMPLETE", digest(f), f.name)


def finish(work, eu, expected):
    assert expected and (work / "blind.json").exists()
    assert expected == digest(work / "blind.json") == seal(work, eu), (
        "wrong or changed blind digest"
    )
    rows, events, alarms = [], [], []
    clean = None
    probes = []
    for m, x, y in records(work, True):
        _obj, pred, diag = cache(work, m, eu)
        a, b, c = method.assess(m, pred, diag, y, eu)
        if m["cohort"] == "stress":
            if y.any():
                probes.extend(report.probe(clean, m, x, y, pred))
                clean = None
            else:
                assert clean is None
                clean = m, x, pred
        rows.extend(a)
        events.extend(b)
        alarms.extend(c)
    tables = report.tables(rows, events, alarms)
    assert clean is None
    tables["probe"] = pd.DataFrame(probes)
    print(tables["gates"].to_string(index=False))
    package(work, tables)


def main():
    if not __debug__:
        raise RuntimeError("Do not use python -O")
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "phase", choices=["prepare", "pilot", "encode", "seal", "finish"]
    )
    parser.add_argument("base", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("expected", nargs="?")
    args = parser.parse_args()
    base, work = args.base.resolve(), args.work.resolve()
    assert not work.is_relative_to(base) and not base.is_relative_to(work)
    lab_run.verify_files(base)
    (work / "local").mkdir(parents=True, exist_ok=True)
    os.chdir(base)
    sys.path[:0] = [str(base / "pin"), str(base)]
    import inventory as src

    evaluator = digest(Path(src.eu.__file__))
    assert (
        evaluator == "1bc86c8475c303c9232e96d3aaa0812ecd3908f3ddec391ec7caf962044626ae"
    )
    pins = {
        "../rules.py": "3f7d505502a9dcea6c08fc3fa417079a61b72f790230d0d1ff5c28467e9c3239",
        "../../experiment.py": "7d7fd23710f3e9a1dc9616cc13241718a2ca6968a5b497d3cf484a5c78364427",
        "../../lab_run.py": "703ce7a069eb4b7abc0c0294d54de21aca6d75986000aa79bfb53ea55109df24",
    }
    assert all(digest(ROOT / k) == v for k, v in pins.items())
    for name in (
        "cohort.py",
        "gpu.py",
        "method.py",
        "protocol.py",
        "report.py",
        "run.sh",
        "test_cpu.py",
        "external.csv",
        "README.md",
        "RUN.md",
    ):
        pins[name] = digest(ROOT / name)
    config = {
        "scripts": pins,
        "inputs": lab_run.PINS,
        "evaluator": evaluator,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "pilot_labels": digest(Path(src.gp.__file__)),
    }
    if args.phase != "prepare":
        assert (work / "roster.json").exists()
    locked(work / "config.json", config)
    if args.phase == "prepare":
        prepare(base, work)
    elif args.phase in ("pilot", "encode"):
        assert not (work / "blind.json").exists(), "already sealed"
        import gpu

        if args.phase == "encode":
            assert len(read(work / "pilot.json")) == 27
            assert shutil.disk_usage(work).free > 20 * 2**30
        env, state = gpu.runtime(base, work)
        locked(work / "runtime.json", env)
        if args.phase == "pilot":
            locked(work / "pilot.json", gpu.pilot(base, src, state))
            print("PILOT 27")
        else:
            encode(work, state, src.eu)
    elif args.phase == "seal":
        print("BLIND", seal(work, src.eu))
    else:
        finish(work, src.eu, args.expected)


if __name__ == "__main__":
    main()
