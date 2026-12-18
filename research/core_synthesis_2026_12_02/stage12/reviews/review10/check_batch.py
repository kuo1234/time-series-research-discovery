"""Read-only, offline MGH A1 pre-reveal cross-check. No annotation access.

Use the original order.csv from 6820217e. A batch folder contains complete,
ready.json, and batch/{manifest,hashes,audit}.json. --scores also checks the
merged NPZs. Does not replace the remote hash commitment, source or timing audit.
"""

import argparse
import csv
import io
import json
import re
from collections import Counter
from hashlib import sha256
from pathlib import Path

ORDER = "696056ceb1b60f68ea2d8daa655976fa8cbdbd8669715319b6a10b71f7c67356"
WEIGHTS = "8fb26589b9a8bab2e7a683d280e48df89b8e742f3a82132707282620b36facba"
CODE = {
    "b_run.py": "a5a190ff2ab8c1c42c6cccfd80f51809869ea8efe1832f37ee0173f0c2b6c83f",
    "cost_trial.py": "9822544c18ff83ee40cf99436eb9387d7aca5233829ae7e0df61464d9b22b412",
    "encode_s7_tokens.py": "8f02eb0209c4f5edf9c73649faf0afded65b4e31b856dbaf675d59f7c2673d67",
    "run_part_v.py": "086bf42dbc2ba5fc5bdbe9a9aa36515bd7262c2245d91413c06aaf8534412e3c",
    "s4_vit4ts.py": "a775695c02a523eee2b13f1a552d5b1d7a4c631bd88739be11ebd3c7261115fc",
    "s7_p1.py": "b52a404c3994eb7f9884b4ba2794ed8ff7a905c96789a2e957da80dc71fa31a3",
    "score_new.py": "f604f030e54ab61604ec7237dc076344064be45f46e3cc6d9da5b8ac7430ba90",
    "windows.py": "158621f020149fb9d5fb7dda5e06e747e6c943f599692fa116246ffca5214415",
    "xlib.py": "0fe2619198fbbf9bfdbc84ea46fc60038b3e4189fb452d3cb1d7e28326c6e539",
}
ARRAYS = {"B", "O", "train_end", "valid", "R1", "R1UR", "Q1", "Q1UR", "B0"}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(data):
    return sha256(data).hexdigest()


def read_json(path, expected=None):
    def unique(pairs):
        require(len(pairs) == len(dict(pairs)), "duplicate key")
        return dict(pairs)

    raw = path.read_bytes()
    if expected is not None:
        require(digest(raw) == expected, "file hash")
    return json.loads(raw, object_pairs_hook=unique)


def schedule(folder):
    for key, sha in {
        "RECORDS": "d878adb9c4b7576d93a029ddb091fb134564cf8e2062026764711f8549a10c44",
        "SHA256SUMS.txt": "3af34948bcee480d4e34d6ed556f2e832e5234ddb17a4b0f964f0b28ddc47e8b",
        "expected.csv": "c693f78820d69a13a7adf2b5b2707aecee785c429fc4a1bec884c03ac2b27c13",
    }.items():
        require(digest((folder / key).read_bytes()) == sha, key)
    raw = (folder / "order.csv").read_bytes()
    require(digest(raw) == ORDER, "unrecognized order")
    rows = list(csv.DictReader(io.StringIO(raw.decode())))
    records = [
        s.split("/")[1]
        for s in (folder / "RECORDS").read_text().splitlines()
        if s.startswith("training/")
    ]
    sums = {
        name: h
        for h, name in (
            s.split()
            for s in (folder / "SHA256SUMS.txt").read_text().splitlines()
            if s.strip()
        )
    }
    require(
        len(set(records))
        == len(records)
        == len(rows)
        == len({r["id"] for r in rows})
        == 994,
        "roster",
    )

    def order(s):
        return digest((s + "|S12-R1-MGH|A1").encode())

    for j, (s, r) in enumerate(zip(sorted(records, key=order), rows)):
        require(
            r["record"] == s
            and r["order_sha"] == order(s)
            and int(r["rank"]) == j + 1
            and r["id"] == digest(("challenge-2018/1.0.0/" + s).encode())[:24]
            and r["batch"] == (f"B{j // 100 + 1}" if j < 300 else ""),
            "schedule",
        )
        for field, suffix in (
            ("hea", ".hea"),
            ("mat", ".mat"),
            ("arousal", "-arousal.mat"),
        ):
            require(sums[f"training/{s}/{s}{suffix}"] == r[field], "file commitment")
    return rows


def check_npz(path, row, hashes):
    import numpy as np

    raw = path.read_bytes()
    require(digest(raw) == row["output_sha"], "NPZ")
    with np.load(io.BytesIO(raw), allow_pickle=False) as f:
        require(len(f.files) == len(ARRAYS) and set(f.files) == ARRAYS, "arrays")
        for k in ARRAYS:
            require(digest(f[k].tobytes()) == hashes[k], "array hash")
        n, cut = row["T"], row["train_end"]
        require(
            all(f[k].shape == (n,) for k in "BO")
            and int(f["train_end"]) == cut
            and f["valid"].shape == (2, (n - cut) // 60 - 3)
            and all(f[k].shape == (row["K"], 2) for k in ("B0", "R1")),
            "grid",
        )


def check_batch(rows, folder, scores):
    expected = {r["id"]: r for r in rows if r["batch"] == folder.name}
    require(len(expected) == 100, "batch name")
    complete = read_json(folder / "complete")
    ready = read_json(folder / "ready.json")
    output = folder / "batch"
    files = ["audit.json", "manifest.json", "hashes.json"]
    require(set(complete) == set(files), "complete index")
    audit, manifest, hashes = [read_json(output / k, complete[k]) for k in files]
    require(audit.keys() == expected.keys(), "audit IDs")
    for sid, a in audit.items():
        require(a["record"] == expected[sid], "record mismatch")
        require(
            a["status"] in ("ok", "too_short", "missing_channel", "missing_value"),
            "exclusion",
        )
        require(
            a["end"] == min(900000, a["T"])
            and a["train_end"] == 60 * (a["end"] // 600),
            "cut",
        )
        require(a["status"] != "too_short" or a["end"] < 600, "short exclusion")
    eligible = {s: a["input_sha"] for s, a in audit.items() if a["status"] == "ok"}
    scored = manifest["rows"]
    require(
        eligible
        and eligible == ready
        and eligible.keys() == hashes.keys() == scored.keys(),
        "eligible set",
    )
    require(
        manifest["code"] == CODE and manifest["weights"] == WEIGHTS, "pinned scorer"
    )
    require(
        len(scored) == len(manifest["shards"])
        and {r["shard"] for r in scored.values()} == manifest["shards"].keys(),
        "shards",
    )
    for shard in manifest["shards"].values():
        require(shard["code"] == CODE and shard["weights"] == WEIGHTS, "shard code")
    for sid, r in scored.items():
        a, h = audit[sid], hashes[sid]
        t = h["timing"]
        require(
            t["code"] == 0
            and t["host"] in ("lab", "lab2", "kuo")
            and t["start"] <= t["end"],
            "worker",
        )
        require(
            r["unit"] == sid
            and r["input_sha"] == eligible[sid] == t["sha"]
            and r["x_sha"] == a["x_sha"]
            and r["T"] == a["end"]
            and r["train_end"] == a["train_end"],
            "input linkage",
        )
        n = (r["T"] - r["train_end"]) // 60 - 3
        require(
            n > 0 and r["K"] == (n + 99) // 100 and "S7" not in r["seconds"], "K or S7"
        )
        require(
            set(h) == ARRAYS | {"timing"}
            and all(
                re.fullmatch("[0-9a-f]{64}", v)
                for v in [
                    *(h[k] for k in ARRAYS),
                    r["output_sha"],
                    r["input_sha"],
                    r["x_sha"],
                    r["shard"],
                ]
            ),
            "hash set",
        )
        if scores:
            check_npz(output / (sid + ".npz"), r, h)
    return [r["x_sha"] for r in scored.values()], Counter(
        a["status"] for a in audit.values()
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("roster", type=Path, help="A1 metadata directory at 6820217e")
    p.add_argument(
        "folders", type=Path, nargs="*", help="B1, B2, B3 folders as available"
    )
    p.add_argument(
        "--scores", action="store_true", help="also verify NPZ and each array"
    )
    args = p.parse_args()
    if args.scores and not args.folders:
        p.error("provide at least one batch directory to check scores")
    rows = schedule(args.roster)
    print("Schedule OK: 994 records, 2982 digests, 3 x 100 planned")
    seen = set()
    for folder in args.folders:
        before = [digest((folder / k).read_bytes()) for k in ("complete", "ready.json")]
        inputs, counts = check_batch(rows, folder, args.scores)
        require(
            before
            == [digest((folder / k).read_bytes()) for k in ("complete", "ready.json")],
            "index changed",
        )
        require(len(seen | set(inputs)) == len(seen) + len(inputs), "duplicate x")
        seen.update(inputs)
        print(
            folder.name,
            "NPZ+metadata" if args.scores else "metadata only",
            dict(counts),
            "complete SHA256",
            before[0],
            "ready SHA256",
            before[1],
        )


if __name__ == "__main__":
    main()
