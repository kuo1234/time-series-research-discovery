"""Verify an A1 delivery before locking. No event/annotation file handling."""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def check(ok, message):
    if not ok:
        raise ValueError(message)


def load(path):
    raw = path.read_bytes()
    check(b"header" not in raw.lower(), "unexpected header")
    return json.loads(raw)


def verify(batch, scores=None, build=False):
    base = Path(__file__).resolve().parent
    folder = base/"A1"/batch
    order = (folder.parent/"order.csv").read_bytes()
    check(sha(order) == "696056ceb1b60f68ea2d8daa655976fa8cbdbd8669715319b6a10b71f7c67356", "order")
    records = [r for r in csv.DictReader(io.StringIO(order.decode())) if r["batch"] == batch]
    complete = load(folder/"complete")
    check(set(complete) == {"audit.json", "manifest.json", "hashes.json"}, "completion keys")
    for name, digest in complete.items():
        check(sha((folder/name).read_bytes()) == digest, name)
        if scores:
            check(sha((scores/name).read_bytes()) == digest, f"remote {name}")
    audit, manifest, hashes = [load(folder/name) for name in ("audit.json", "manifest.json", "hashes.json")]
    check(len(records) == len(audit) == 100 and {r["id"] for r in records} == set(audit), "roster")
    check(manifest["code"]["encode_s7_tokens.py"] ==
          "8f02eb0209c4f5edf9c73649faf0afded65b4e31b856dbaf675d59f7c2673d67", "S7")
    for script in ("score_new.py", "windows.py"):
        check(sha((base/script).read_bytes()) == manifest["code"][script], script)
    accepted = {k for k, v in audit.items() if v["status"] == "ok"}
    check(accepted == set(manifest["rows"]) == set(hashes), "ID sets")
    host_counts, reasons = Counter(), Counter()
    table = io.StringIO()
    writer = csv.writer(table, lineterminator="\n")
    writer.writerow(["rank", "record", "id", "included", "reason", "T", "end", "train_end", "host"])
    fields = {"record", "status", "T", "end", "train_end", "channel", "gain", "baseline",
              "units", "input_sha", "x_sha", "hashes", "acquired"}
    for r in records:
        sid = r["id"]
        item = audit[sid]
        check(set(item) <= fields and item["record"] == r, sid)
        n = min(item["T"], 900000)
        check(n == item["end"] and item["train_end"] == 60*(n//600), sid)
        host = reason = ""
        if sid not in accepted:
            reason = item["status"]
            check(reason in ("missing_channel", "missing_value", "too_short"), sid)
            reasons[reason] += 1
        else:
            row = manifest["rows"][sid]
            timing = hashes[sid]["timing"]
            host = timing["host"]
            check(host in ("kuo", "lab", "lab2") and timing["code"] == 0, sid)
            host_counts[host] += 1
            check(row["unit"] == sid and row["T"] == n and row["train_end"] == item["train_end"]
                  and row["input_sha"] == timing["sha"] == item["input_sha"]
                  and row["x_sha"] == item["x_sha"] and row["shard"] in manifest["shards"]
                  and "S7" not in row["seconds"], sid)
            if scores:
                import numpy as np
                from windows import select
                raw = (scores/(sid+".npz")).read_bytes()
                check(sha(raw) == row["output_sha"], sid)
                with np.load(io.BytesIO(raw), allow_pickle=False) as f:
                    check(set(f.files) == {"B", "O", "B0", "R1", "Q1", "R1UR", "Q1UR", "train_end", "valid"}, sid)
                    check({k: sha(f[k].tobytes()) for k in f.files} == {
                        k:v for k, v in hashes[sid].items() if k != "timing"}, sid)
                    check(f["B"].shape == (n,) and int(f["train_end"]) == item["train_end"], sid)
                    picks, valid = select(f["B"], f["O"], item["train_end"])
                    check(np.array_equal(valid, f["valid"]) and row["K"] == len(picks["B0"])
                          and all(np.array_equal(v, f[k]) for k,v in picks.items()), sid)
        writer.writerow([r["rank"], r["record"], sid, int(sid in accepted), reason,
                         item["T"], n, item["train_end"], host])
    text = table.getvalue().encode()
    elapsed = max(v["timing"]["end"] for v in hashes.values()) - min(
        v["timing"]["start"] for v in hashes.values())
    info = dict(batch=batch, included=len(accepted), excluded=dict(reasons), hosts=dict(host_counts),
                elapsed_seconds=round(elapsed, 3), order_sha=sha(order), files=complete,
                lab_path=f"lab:~/explore_2612/S12_R1PRE/A1/{batch}/batch/", npz="<id>.npz",
                inclusion_sha=sha(text), hash_format="SHA-256 of ndarray.tobytes(order='C')")
    summary = (json.dumps(info, sort_keys=True, indent=2)+"\n").encode()
    for name, data in (("inclusion.csv", text), ("delivery_manifest.json", summary)):
        if build:
            with (folder/name).open("xb") as f:
                f.write(data)
        else:
            check((folder/name).read_bytes() == data, name)
    print(batch, "verified", len(accepted), host_counts, reasons, elapsed, complete["manifest.json"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("batch", choices=("B1", "B2", "B3"))
    p.add_argument("--scores", type=Path)
    p.add_argument("--build", action="store_true")
    args = p.parse_args()
    verify(args.batch, args.scores, args.build)
