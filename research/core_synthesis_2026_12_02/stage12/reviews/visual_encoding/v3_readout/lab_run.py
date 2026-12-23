"""One V3 forward per series on the existing PAPER11 machine, isolated workspace."""

import argparse
import ast
import hashlib
import json
import os
import sys
import zipfile
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import experiment as ex
from experiment import ALPHAS, ARMS, check

HERE = Path(__file__).resolve().parent
PINS = {
    "inventory.csv": "c9cbfce4481ae77c1614cf75ed9f4e41c42460cb7e27ba08080ed2964dfac11c",
    "series.csv": "93d91dea05ae0cb705ec28c8c92ebe599890c44acaae0225c64dfbbec8e8e934",
    "inventory.py": "0e746a8964e652e3754aed660cf987fe0718309588b0820d88694e4d38fceeb8",
    "pin/SOURCES.sha256": "7a9d15d90fca0e0b2a25ae669a82e689c07b0b26ad1b79dbb79549fd7cf417b6",
    "upstream.sha256": "fce026bb74d4856e364609f5c10e1e00114e215c7beae5c2b8c7e92594428ab3",
}
REFINE = "87dccfa0251ad5bf35a65b48881e4a1e9b8140c2faca8a4eef7ea92c6a75c742"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_files(base):
    for name, target in PINS.items():
        check(digest(base / name) == target, "old input changed: " + name)
    for root, manifest in [(base / "pin", "SOURCES.sha256"), (base, "upstream.sha256")]:
        for line in (root / manifest).read_text().splitlines():
            val, name = line.split(maxsplit=1)
            check(digest(root / name) == val, "source or weight changed: " + name)


def store(path, obj):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


@lru_cache(maxsize=16)
def labels(directory):
    a = pd.read_csv(directory / "anomalies.csv")
    return dict(zip(a.signal, a.events.map(ast.literal_eval), strict=True))


def truth_for(r, src):
    d = (src.root / r.raw).parent
    t, truth, y = src.gp.labels(d, r.series, labels(d))
    check(
        (t, len(truth), int(y.sum())) == (r.T, r.events, r.positive),
        r.key + " truth counts",
    )
    edges = np.flatnonzero(np.diff(np.r_[False, y, False].astype(int))).reshape(-1, 2)
    check(
        sorted(truth) == [(int(a), int(b - 1)) for a, b in edges],
        r.key + " annotation boundaries",
    )
    return sorted(truth)


def load_input(r, root):
    f = root / r.raw
    check(digest(f) == r.file_sha, "file " + r.key)
    x = pd.read_csv(f).value.to_numpy(float)
    check(len(x) == r.T and sha(x.tobytes()) == r.input_sha, "input " + r.key)
    return x


def old_points(r, base, old):
    with np.load(base / "points" / (r.series + ".npz"), allow_pickle=False) as z:
        v, b = z["V3"], z["B0"]
    for name, x in [("V3", v), ("B0", b)]:
        check(
            x.shape == (r.T,)
            and np.isfinite(x).all()
            and sha(x.tobytes()) == old.at[(r.series, name), "point_sha"],
            "old point hash " + r.key,
        )
    return v, b


def anchor_flags(truth, b0, points, op, ref, key):
    s, _, _, chosen, _ = op.select(b0, 0)
    flags = ex.marks(truth, s[chosen], b0, points)
    w = np.array([b - a + 1 for a, b in truth])
    for scope, mask in [("one", w == 1), ("two60", (w >= 2) & (w <= 60))]:
        for current, old in [("B0", "B0"), ("L", "V3")]:
            row = ref.loc[(key, old, scope)]
            check(
                (row.events, row.exact) == (mask.sum(), flags[current][mask].sum()),
                "anchor parity " + key,
            )
    return flags


def cached(work, r, old):
    f = work / "local" / (r.key + ".npz")
    receipt = json.loads(f.with_suffix(".json").read_text())
    check(receipt["sha"] == digest(f), "damaged local cache " + r.key)
    with np.load(f, allow_pickle=False) as z:
        check(z["grid"].shape == (r.windows, 225), "cache grid " + r.key)
        points = {arm: z[arm] for arm in ARMS}
    check(
        all(
            x.dtype == np.float32 and x.shape == (r.T,) and np.isfinite(x).all()
            for x in points.values()
        ),
        "cache points " + r.key,
    )
    check(
        sha(points["L"].tobytes()) == old.at[(r.series, "V3"), "point_sha"],
        "L hash " + r.key,
    )
    check(
        receipt["key"] == r.key
        and all(sha(x.tobytes()) == receipt[arm + "_sha"] for arm, x in points.items()),
        "receipt " + r.key,
    )
    return points, receipt


def encode(todo, src, op, base, work, old, lab):
    lab.P = base / "upstream"
    lab.SCRATCH = work
    env, build, pre = lab.runtime()
    os.chdir(base)
    envfile = work / "runtime.json"
    if envfile.exists():
        check(env == json.loads(envfile.read_text()), "environment drift")
    else:
        store(envfile, env)
    net = build()
    for i, r in enumerate(todo.itertuples()):
        f = work / "local" / (r.key + ".npz")
        if f.with_suffix(".json").exists():
            cached(work, r, old)
            continue
        x = load_input(r, src.root)
        with patch.object(lab, "load_x", return_value=(x, r.input_sha)):
            _, z, log = lab.score(net, pre, {"set": "D", "T": r.T}, "V3", {}, {})
        check(
            z["legal"].min() > 0
            and np.array_equal(z["starts"], np.arange(0, r.T - 239, 60)),
            "reference or window error " + r.key,
        )
        v = ex.vectors(z["grid"], op, "cuda")
        p = ex.series_scores(v, r.T, op)
        np.testing.assert_array_equal(v["L"], z["vectors"])
        np.testing.assert_array_equal(p["L"], z["points"])
        check(
            sha(p["L"].tobytes()) == old.at[(r.series, "V3"), "point_sha"],
            "L score drift " + r.key,
        )
        tmp = f.with_suffix(".part.npz")
        np.savez(tmp, grid=z["grid"], **p)
        tmp.replace(f)
        receipt = {
            "key": r.key,
            "sha": digest(f),
            "grid_sha": sha(z["grid"].tobytes()),
            "pixel_sha": log["pixel_sha"],
            "l12_sha": log["l12_sha"],
            **{a + "_sha": sha(x.tobytes()) for a, x in p.items()},
        }
        store(f.with_suffix(".json"), receipt)
        print(i + 1, len(todo), r.key, "saved", flush=True)


def evaluate(inv, src, op, base, work, old, ref, preflight=False):
    counts, events, marks, receipts = [], [], [], []
    for r in inv.itertuples():
        truth = truth_for(r, src)
        v, b0 = old_points(r, base, old)
        header = {"key": r.key, "dataset": r.dataset}
        if preflight:
            load_input(r, src.root)
            points = {"L": v}
        else:
            points, receipt = cached(work, r, old)
            receipts.append(receipt)
        anchors = anchor_flags(truth, b0, points, op, ref, r.key)
        rows, flags = ex.assess(
            points, truth, src.eu, old.loc[(r.series, "V3")], header
        )
        if preflight:
            continue
        e, m = ex.event_rows(truth, flags, anchors, header)
        counts.extend(rows)
        events.extend(e)
        marks.extend(m)
    return tuple(pd.DataFrame(frame) for frame in (counts, events, marks, receipts))


def plus_controls(q, inv, old):
    rows = []
    for r in inv.itertuples():
        for arm in ["B0", "ORIG"]:
            v = old.loc[(r.series, arm)]
            for j, alpha in enumerate(ALPHAS):
                rows.append(
                    {
                        "key": r.key,
                        "dataset": r.dataset,
                        "arm": arm,
                        "alpha": alpha,
                        **{k: int(v[k + str(j)]) for k in ("TP", "FP", "FN")},
                    }
                )
    return pd.concat([q, pd.DataFrame(rows)], ignore_index=True)


def package(frames, work, inv, old, config):
    q, e, m, h = frames
    check([len(d) for d in frames] == [5904, 7047, 2177, 492], "return sizes")
    check(
        not e.duplicated(["key", "event", "alpha"]).any()
        and not m.duplicated(["key", "event"]).any(),
        "event uniqueness",
    )
    check(
        m.scope.value_counts().to_dict() == {"one": 1869, "two60": 308}, "width counts"
    )
    check((m.B0.sum(), m.L.sum()) == (56, 118), "anchor totals")
    for arm in ARMS:
        miss = (1 - e[arm + "_hit"]).groupby([e.key, e.alpha]).sum()
        counts = q[q.arm == arm].set_index(["key", "alpha"])
        np.testing.assert_array_equal(
            miss.reindex(counts.index, fill_value=0), counts.FN
        )
    all_q = plus_controls(q, inv, old)
    per = ex.pool(all_q)
    check(len(per) == 198 and per.best.sum() == 66, "pooled alpha rows")
    delta = ex.contrasts(all_q, inv)
    for baseline, expected in [
        ("B0", -0.0969403042756346),
        ("ORIG", -0.07061265192072153),
    ]:
        row = delta[
            (delta.subset == "ALL") & (delta.left == "L") & (delta.right == baseline)
        ]
        np.testing.assert_allclose(row.delta.item(), expected, rtol=0, atol=1e-12)
    transitions = ex.changes(e, ["_hit", "_peak"])
    out = {
        "series": all_q,
        "events": e,
        "anchors": m,
        "hashes": h,
        "per_alpha": per,
        "contrasts": delta,
        "transitions": transitions,
    }
    archive = work / "v3_readout.zip"
    check(not archive.exists(), "archive exists; keep the original")
    data = {
        k + ".csv": v.to_csv(index=False, float_format="%.12g").encode()
        for k, v in out.items()
    }
    meta = {
        "design": config,
        "runtime": json.loads((work / "runtime.json").read_text()),
        "pilot": json.loads((work / "pilot.json").read_text()),
        "rows": {k: len(v) for k, v in out.items()},
        "status": "COMPLETE",
    }
    data["manifest.json"] = (json.dumps(meta, indent=2, sort_keys=True) + "\n").encode()
    data["SHA256SUMS"] = "".join(
        sha(v) + "  " + k + "\n" for k, v in data.items()
    ).encode()
    tmp = archive.with_suffix(".part")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for name, v in data.items():
            z.writestr(name, v)
    with zipfile.ZipFile(tmp) as z:
        check(
            z.testzip() is None and all(z.read(k) == v for k, v in data.items()),
            "archive verify",
        )
    tmp.replace(archive)
    print("COMPLETE", digest(archive), archive.name)


def pilot(inv):
    # Fixed by inventory order, not model outcomes.
    return pd.concat(
        [
            inv.groupby("dataset", sort=False).head(1),
            inv.nlargest(1, "T"),
            inv[inv.events == 0].head(1),
        ]
    ).drop_duplicates("key")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["check", "pilot", "encode", "finish"])
    p.add_argument("paper", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("refine", type=Path)
    args = p.parse_args()
    base, work = args.paper.resolve(), args.work.resolve()
    check(not work.is_relative_to(base), "work must be outside PAPER11")
    refine = args.refine.resolve()
    check(digest(refine) == REFINE, "wrong paper_refine.csv")
    verify_files(base)
    work.mkdir(parents=True, exist_ok=True)
    (work / "local").mkdir(exist_ok=True)
    sys.path[:0] = [str(base / "pin"), str(base)]
    os.chdir(base)
    import inventory as src
    import operators as op

    config = {
        "inputs": PINS,
        "refine": REFINE,
        "evaluator": digest(Path(src.eu.__file__)),
        "label_code": digest(Path(src.gp.__file__)),
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "scripts": {
            name: digest(HERE / name)
            for name in ("experiment.py", "lab_run.py", "run.sh", "README.md")
        },
    }
    lock = work / "config.json"
    if lock.exists():
        check(json.loads(lock.read_text()) == config, "work configuration changed")
    else:
        check(
            args.phase == "check" and not any((work / "local").iterdir()),
            "start with check in a fresh workspace",
        )
        store(lock, config)
    inv = pd.read_csv(base / "inventory.csv")
    inv["key"] = inv.series.map(lambda s: sha(s.encode())[:24])
    old = pd.read_csv(base / "series.csv").set_index(
        ["series", "arm"], verify_integrity=True
    )
    ref = pd.read_csv(refine)
    ref = ref[ref.policy == "mean"].set_index(
        ["key", "arm", "scope"], verify_integrity=True
    )
    check(
        inv.key.nunique() == len(inv) == 492
        and inv.events.sum() == 2349
        and inv.windows.sum() == 24057,
        "roster",
    )
    small = pilot(inv)
    selected = small.key.tolist()
    if args.phase == "check":
        evaluate(inv, src, op, base, work, old, ref, True)
        store(work / "checked.json", {"preflight": True})
        print("CHECKED", len(inv), "pilot", len(small))
        return
    check((work / "checked.json").is_file(), "missing CPU parity")
    if args.phase == "pilot":
        import lab

        encode(small, src, op, base, work, old, lab)
        evaluate(small, src, op, base, work, old, ref)
        store(work / "pilot.json", selected)
        print("PILOT", len(selected))
        return
    check(json.loads((work / "pilot.json").read_text()) == selected, "pilot incomplete")
    if args.phase == "encode":
        import lab

        encode(
            inv.sort_values("windows", ascending=False, kind="stable"),
            src,
            op,
            base,
            work,
            old,
            lab,
        )
        print("ENCODED", len(inv))
    else:
        package(evaluate(inv, src, op, base, work, old, ref), work, inv, old, config)


if __name__ == "__main__":
    main()
