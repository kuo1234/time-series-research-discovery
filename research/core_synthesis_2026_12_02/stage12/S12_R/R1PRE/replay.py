"""Exposed DEV only. Never imported by scoring or opening."""
import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

import numpy as np
from readouts import check, estimates, evaluate, summarize, verified, write
from windows import select

HERE = Path(__file__).resolve().parent


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def replay(root):
    v1 = root/"stage12_pack_20261218"
    v2 = root/"stage12_pack_20261218_v2/owner_v2"
    verified(v1/"SHA256SUMS", "86cc2bb4dd266b915603405e1ded54bee3986517fe5dde3bbe542d152951ab7d")
    verified(v2/"SHA256SUMS", "23e9cb74e05a9a64467c09188f7f8a9f79f94ff67079e48f223bcc171e0a68c4")
    meta = {r["id"]: r for r in read(v1/"series_index.csv")}
    index = read(v2/"index.csv")
    folds = read(v2/"folds.csv")
    check(len(index) == len(meta) == len(set(r["id"] for r in index)) == 559, "DEV")
    check(len(folds) == len({r["group"] for r in index}) == 226 and
          {r["group"] for r in folds if r["arm"] == "2/4:L12OM"} ==
          {r["group"] for r in index}, "R01 folds")
    old = {(r["id"], r["arm"]): r for r in read(v2/"arms.csv")}
    q1 = {r["id"]: r for r in read(HERE.parent/"BUDGET/decisions.csv")
          if r["mode"] == "early" and r["arm"] == "floor.gap480"}
    for r in sorted(index, key=lambda x: (x["group"], x["id"])):
        sid, c = r["id"], int(r["train_end"])
        m = meta[sid]
        check(m["input_sha256"] == r["input_sha"] and m["group"] == r["group"]
              and m["pool"] == "E"+r["E"], sid)
        name = hashlib.sha256(sid.encode()).hexdigest()[:24]+".npz"
        path = (v1/"e0_scores" if r["E"] == "0" else v2/"e1")/name
        with np.load(io.BytesIO(verified(path, r["point_sha"]))) as f:
            check(f["id"].item() == sid, sid)
            B, O = f["L12_B0"], f["L12_OM-PERM"]
        picks, valid = select(B, O, c)
        check(valid.all() and valid.shape[1] == int(r["candidates"]), sid)
        with np.load(io.BytesIO(verified(v1/"series"/name, m["file_sha256"]))) as f:
            y = f["label"].ravel()
            check(len(y) == len(B) == int(r["T"]) and np.isin(y, [0, 1]).all(), sid)
        events = c + np.flatnonzero(np.diff(np.r_[0, y[c:], 0])).reshape(-1, 2)
        result = evaluate(B, O, c, picks, events)
        for key, arm in (("B0", "0/4:W6"), ("R1", "2/4:L12OM")):
            a = old[sid, arm]
            check(picks[key][:, 0].tolist() == json.loads(a["starts"]), sid)
            for new, prev in (("hit", "early"), ("assigned", "points"),
                              ("late", "late"), ("adverse", "adverse")):
                check(result[key+"_"+new] == int(a[prev]), (sid, key, new))
        check(picks["Q1"][:, 0].tolist() == list(map(int, q1[sid]["starts"].split()))
              and result["Q1_hit"] == int(q1[sid]["hits"]), sid)
        yield dict(id=sid, unit=r["group"], sha=r["input_sha"], pool=m["pool"],
                   stratum=r["stratum"], **result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("pack_root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    rows = list(replay(a.pack_root))
    counts = Counter(r["unit"] for r in rows if r["pool"] == "E1")
    g2 = sorted(counts, key=lambda g: (-counts[g], g))[1]
    check(counts[g2] == 25, "g2")
    summary = list(summarize(rows))
    subsets = {"ID": rows, "SHA": rows, "review9": rows,
               "E0": [r for r in rows if r["pool"] == "E0"],
               "no_g2": [r for r in rows if r["unit"] != g2]}
    for st in sorted({r["stratum"] for r in rows}):
        subsets[st] = [r for r in rows if r["stratum"] == st]
    for name, data in subsets.items():
        summary.extend(dict(subset=name, **item)
                       for item in estimates(data, name, name == "review9"))
    a.out.mkdir()
    write(a.out/"series.csv", rows)
    write(a.out/"estimates.csv", summary)
