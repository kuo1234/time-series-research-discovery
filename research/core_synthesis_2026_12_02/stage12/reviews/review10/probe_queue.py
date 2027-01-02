"""Offline fault injection into the reviewed copy of A1. Only uses a temp tree.

Pass the pinned research checkout's S12_R/R1PRE. No worker, fetch or GPU.
"""

import argparse
import csv
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

MODULES = {
    "readouts.py": "794583e3623c2442663899a6e84b8405dc79d6e4c7ecd58341ebe03f39a31163",
    "a1_queue.py": "c4f56d0a8e1cbdb9bc29dc7467134569fe6e3ae806b116dd45e4fffd7223eedc",
    "a1_worker.py": "7ebd8ac3e0f194fe28967067a2ffbadfbf6a2e26cfdf37ee450623670656f582",
    "transfer.py": "7cd1c7ace38d60c5e55d1166a69c89b4704c2ef20b0c9e1f9ad6badbfa0c91d6",
    "windows.py": "158621f020149fb9d5fb7dda5e06e747e6c943f599692fa116246ffca5214415",
    "score_new.py": "f604f030e54ab61604ec7237dc076344064be45f46e3cc6d9da5b8ac7430ba90",
    "smoke_manifest.json": "1e4d9f749c5260494d00527e060dbecd5a1f34bc9df7c140266ddf985137f324",
}


def dump(p, data):
    p.write_text(json.dumps(data, sort_keys=True))


def trial(q, folder, rows, mode):
    from check_batch import check_batch

    folder.mkdir(parents=True)
    (folder / "audit").mkdir()
    template = json.loads((q.HERE / "smoke_manifest.json").read_bytes())
    code = template["code"]
    code["score_new.py"] = MODULES["score_new.py"]
    if mode == "code":
        code["xlib.py"] = "0" * 64
    rng = np.random.default_rng(4480)
    ready = {}
    for i, record in enumerate(rows):
        sid = record["id"]
        signal = rng.normal(size=1200)
        xs = q.digest(signal.tobytes())
        sha = q.digest(b"placeholder" + signal.tobytes())
        meta = {
            "record": record,
            "header": "synthetic",
            "T": 1200,
            "end": 1200,
            "train_end": 120,
            "status": "ok",
            "x_sha": xs,
            "input_sha": sha,
            "acquired": 1,
        }
        if mode == "excluded" and i == 0:
            meta.update(status="missing_channel")
            for k in ("input_sha", "x_sha"):
                del meta[k]
        if mode == "wrong_x" and i == 0:
            meta["x_sha"] = "0" * 64
        dump(folder / "audit" / (sid + ".json"), meta)
        if mode in ("missing", "excluded") and i == 0:
            continue
        ready[sid] = sha
        d = folder / "shards" / sid
        d.mkdir(parents=True)
        b, o = rng.random((2, 1200)).astype("f4")
        picks, valid = q.select(b, o, 120)
        p = d / (sid + ".npz")
        np.savez(p, B=b, O=o, train_end=120, valid=valid, **picks)
        row = {
            "T": len(b),
            "train_end": 120,
            "K": 1,
            "unit": sid,
            "input_sha": sha,
            "x_sha": xs,
            "output_sha": q.digest(p.read_bytes()),
            "seconds": {},
        }
        dump(
            d / "manifest.json",
            {"code": code, "weights": template["weights"], "rows": {sid: row}},
        )
        q.verify(d, sid, sha)
        dump(d / "done", {"host": "lab", "code": 0, "sha": sha, "start": 2, "end": 3})
    dump(folder / "ready.json", ready)
    if not q.collect(folder):
        raise RuntimeError("upstream did not complete")
    try:
        check_batch(rows, folder, scores=True)
    except ValueError as exc:
        if mode in ("control", "excluded"):
            raise
        expected = {
            "missing": "eligible set",
            "wrong_x": "input linkage",
            "code": "pinned scorer",
        }
        if str(exc) != expected[mode]:
            raise
        print(mode, "upstream=complete", "guard=reject", str(exc))
    else:
        if mode not in ("control", "excluded"):
            raise RuntimeError("unnoticed fault")
        print(mode, "upstream=complete", "guard=pass")


def boundaries(q):
    import readouts
    import transfer

    # Cross both boundaries, include -1 and a gapless tie for B0, K=135.
    n, cut = 900000, 90000
    y = np.zeros(n + 30, dtype=np.int8)
    y[cut - 8 : cut + 1] = 1
    y[cut + 1 : cut + 6] = -1
    y[cut + 239 : cut + 241] = 1
    y[n - 1 :] = 1
    result = transfer.event_record(y, len(y))
    if result != {
        "events": [[cut, cut + 1], [cut + 239, cut + 241], [n - 1, n]],
        "unscored": [[cut + 1, cut + 6]],
    }:
        raise RuntimeError("interval crop")
    b = np.zeros(n, dtype="f4")
    o = np.arange(n, dtype="f4")
    picks, valid = q.select(b, o, cut)
    row = readouts.evaluate(b, o, cut, picks, **result)
    if valid.shape != (2, 13497) or row["K"] != 135 or row["B0_unscored"] != 5:
        raise RuntimeError("grid or -1")
    if not np.array_equal(picks["R1"][:, 1], np.arange(135) % 2):
        raise RuntimeError("slot schedule")
    for k, v in picks.items():
        positions = {i for s, branch in v for i in range(s, s + 240)}
        lengths = [
            sum(i in positions for i in range(a, b)) for a, b in result["events"]
        ]
        expect = {
            "hit": sum(count > 0 for count in lengths),
            "mid": sum((a + b - 1) // 2 in positions for a, b in result["events"]),
            "half": sum(
                2 * count >= b - a for count, (a, b) in zip(lengths, result["events"])
            ),
            "U": len(positions),
            "R": sum(i - 1 not in positions for i in positions),
            "unscored": sum(y[i] == -1 for i in positions),
        }
        if any(row[k + "_" + field] != value for field, value in expect.items()):
            raise RuntimeError("readouts")
    print("synthetic 900000: intervals, 13497 candidates, K=135, 5 arms x 6 metrics OK")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("r1pre", type=Path)
    a = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        work = root / "a1work"
        work.mkdir()
        (root / "A1").mkdir()
        for name, digest in MODULES.items():
            raw = (a.r1pre / name).read_bytes()
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError(name)
            (work / name).write_bytes(raw)
        shutil.copyfile(a.r1pre / "A1/order.csv", work / "order.csv")
        sys.path.insert(0, str(work))
        import a1_queue as q

        boundaries(q)
        with (work / "order.csv").open() as f:
            rows = list(csv.DictReader(f))[:100]
        for mode in ("control", "excluded", "missing", "wrong_x", "code"):
            trial(q, root / mode / "B1", rows, mode)


if __name__ == "__main__":
    main()
