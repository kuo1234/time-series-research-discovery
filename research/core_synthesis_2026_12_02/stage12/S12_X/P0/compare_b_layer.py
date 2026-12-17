#!/usr/bin/env python3
"""FP16 (S-B archive, 11 series) vs FP32 (S-LAYER replay) candidate-window means. Stdlib only.

Needs out/windows.f64.gz (lab artifact, not in git; SHA in out/windows_index.json) and
out_archive/b_windows.json (from replay_archives.py). Writes out/b_vs_layer.csv.
"""
import csv
import gzip
import hashlib
import json
import struct
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAIRS = [("B0", "B0"), ("L6h-U", "L6"), ("L6h-PERM", "W6")]


def rank(v, cut, K, a, b):
    starts = [cut + 60 * j for j in range(len(v))]
    order = sorted(range(len(v)), key=lambda i: (-v[i], i))
    kept = []
    for i in order:
        if all(abs(i - j) >= 2 for j in kept):
            kept.append(i)
    for p, i in enumerate(kept, 1):
        if starts[i] < b and starts[i] + 240 > a:
            return p
    return -1


def main():
    idx = json.loads((HERE / "out/windows_index.json").read_text())
    gz = (HERE / "out/windows.f64.gz").read_bytes()
    assert hashlib.sha256(gz).hexdigest() == idx["sha256_gz"], "windows gz sha"
    raw = gzip.decompress(gz)
    bw = json.loads((HERE / "out_archive/b_windows.json").read_text())
    out = []
    for sid, rec in sorted(bw.items()):
        for barm, larm in PAIRS:
            m = idx["records"][f"{sid}|{larm}"]
            assert m["cut"] == rec["cut"], sid
            lv = struct.unpack_from(f"<{m['n']}d", raw, m["offset"])
            fv = rec["arms"][barm]
            assert len(lv) == len(fv), (sid, larm, len(lv), len(fv))
            out.append({"id": sid, "arm": f"{barm}~{larm}", "n": len(lv),
                        "max_abs": max(abs(x - y) for x, y in zip(lv, fv)),
                        "post_fp16": rank(fv, rec["cut"], rec["K"], rec["a"], rec["b"]),
                        "post_fp32": rank(list(lv), rec["cut"], rec["K"], rec["a"], rec["b"])})
    with (HERE / "out/b_vs_layer.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    print(len(out), "rows")


if __name__ == "__main__":
    main()
