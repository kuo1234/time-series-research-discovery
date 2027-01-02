#!/usr/bin/env python3
"""Replay the archived 11-series B/E window means (standard library only).

1. Re-run the review-5 checks (reviews/pr123_vit_p0.py: inspect_e + factorial), which
   assert selection/rank parity against b_events.csv and E events.csv.
2. Dump, for each of the 11 IDs, the B-archive candidate-window means for the arms we
   compare with LAYER FP32 (B0, L6 U, L6 PERM, L6 IND, L6 FIX, L12h U/PERM/IND/FIX).
Output: out_archive/b_windows.json (id -> arm -> list), out_archive/b_ranks.csv.
"""
import contextlib
import csv
import gzip
import io
import json
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
S12 = HERE.parents[1]
sys.path.insert(0, str(S12 / "reviews"))
import pr123_vit_p0 as R  # noqa: E402

ARMS = {("W240", "B0"): "B0", ("W240-L12h", "B0"): "L12h-U", ("W240-L12h", "OM-PERM"): "L12h-PERM",
        ("W240-L12h", "OM-IND"): "L12h-IND", ("W240-L12h", "OM-FIX"): "L12h-FIX",
        ("W240-L6", "B0"): "L6h-U", ("W240-L6", "OM-PERM"): "L6h-PERM",
        ("W240-L6", "OM-IND"): "L6h-IND", ("W240-L6", "OM-FIX"): "L6h-FIX"}


def main():
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        events = R.inspect_e()
        R.factorial(events)
    out = HERE / "out_archive"
    out.mkdir(exist_ok=True)
    (out / "review_replay.txt").write_text(buf.getvalue())
    names = {r["id"].split("::")[1][:3]: r["id"] for r in R.rows(S12 / "S12_X/A/series.csv")
             if r["id"].split("::")[1][:3] in R.IDS}
    index = json.loads((R.B / "windows/index.json").read_text())
    dump, ranks = {}, []
    for sid in R.IDS:
        rec = events[sid, "B0"]
        dump[names[sid]] = {"cut": int(rec["cut"]), "K": int(rec["K"]), "a": int(rec["a"]), "b": int(rec["b"]),
                            "short": sid, "arms": {}}
        for (rep, arm), name in ARMS.items():
            idx = index[f"{sid}_{rep}"]
            block = gzip.decompress((R.B / "windows" / f"{sid}_{rep}.gz").read_bytes())
            R.check(R.sha(block) == idx["sha256"], (sid, rep))
            n = idx["n"]
            v = list(struct.unpack_from(f"<{n}d", block, 8 * n * idx["arms"].index(arm)))
            dump[names[sid]]["arms"][name] = v
            chosen, post, first, kth = R.rank(v, rec)
            ranks.append({"short": sid, "id_sha256": R.sha(names[sid].encode()), "arm": name, "K": rec["K"],
                          "post": post, "hit": int(0 < post <= int(rec["K"])),
                          "selected": " ".join(map(str, chosen))})
    (out / "b_windows.json").write_text(json.dumps(dump, sort_keys=True) + "\n")
    with (out / "b_ranks.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ranks[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(ranks)
    print("replayed", len(ranks), "rows; review checks passed")


if __name__ == "__main__":
    main()
