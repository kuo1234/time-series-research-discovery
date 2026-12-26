"""Read-only audit of the eight previously selected historical cases.

Run from the private local2 CPU archive with its existing Python environment.
Arguments: OUTSIDE01, VP4, VP3, visual roster CSV. Output: pooled counts only.
"""
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from predict import digest
from score import U, Scorer
from pilot import select


def verified(path, expected):
    assert U.digest(path) == expected
    return json.loads(path.read_bytes())


def link(v, vp4, vp3, table):
    seal = verified(v/"seal.json", "5574c8d2b05190158a5de276bce4ab5ffe2bfb7ff11707b1765a199537d7b551")
    inp = verified(v/"inputs.json", seal["input"])
    mapping = verified(v/"mapping.json", inp["mapping"])
    maps = []
    for root, h in [(vp4, "ba66788e2be5a9b40c0c43b60abf764065791d93771d58d8dc5cd114719bf87f"),
                    (vp3, "391f9371c8cfcfd38c5b2401d558d93451256ceaecc730328a6ccfacb915c2ed")]:
        manifest = verified(root/"out/REAL_input.json", h)
        maps.append(verified(root/"private/REAL/mapping.json", manifest["mapping"]))
    idx = {maps[1][maps[0][k]]: i for i, (panel, k) in mapping.items() if panel == "REAL"}
    assert len(idx) == 870 and U.digest(table) == "438ecd9882273a2f7ea1946d029cd2f546dbe59bd05b26958f588384e8084cbe"
    with table.open() as f:
        rows = list(csv.DictReader(f))
    roster = U.BASE/"roster.csv"
    assert U.digest(roster) == "079af8f9d3cc85c5c96bbc619d41dc083a1f84cea5392f69a20a0e5fea13cd58"
    with roster.open() as f:
        meta = {r["key"]: r for r in csv.DictReader(f)}
    cpu = verified(Path("public/pred_seal.json"), "688201e1e080cc9f9b2168a89241ce982dee95428bf09298b85a9cf670e2bfda")
    keys = "u0058 u0137 u0162 u0150 u0072 u0037 u0131 u0109".split()
    assert U.sha(",".join(keys).encode()) == "05dd5cb595e5e3131ced29fd65c5c341f73ae6dd627357c9df0ca08923c70dc2"
    for key in keys:
        row, = [r for r in rows if r["input_sha"] == meta[key]["input_sha256"]]
        assert row["scope"] == "old"
        i = idx[row["key"]]
        pred = verified(v/"pred"/(i+".json"), seal["files"][i])
        path = Path("private")/(key+".json.gz")
        assert U.digest(path) == cpu["files"][key]
        with gzip.open(path) as f:
            old = json.load(f)
        rec, = [r for r in old["records"] if (r["smooth"], r["alpha"]) == ("Bi", "0.1")]
        assert [t["b"] for t in rec["parents"]] == [b+[p] for b, p in zip(pred["boxes"], pred["p0"], strict=True)]
        path = v/"blind"/(i+".npz")
        assert U.digest(path) == inp["files"][i]
        with np.load(path) as data:
            assert digest(data["d"], "<f8") == rec["hashes"]["d_hash"]
        arms, union = select(pred["out"], int(meta[key]["T"]), pred["boxes"])
        ev = [t for t in old["evidence"] if t["W"] == 60]
        asked = {t["j"] for t in ev if t["asked"]}
        assert len(ev) == len({t["j"] for t in ev})
        y = np.load(U.versus.U/f"private/truth/{key}.npy").astype(int)
        assert len(y) == int(meta[key]["T"]) and U.sha(y.astype("int8").tobytes()) == meta[key]["label_sha256"]
        yield Scorer(key, y), pred["boxes"], dict(arms, UNION=union), asked


def main(*paths):
    totals = defaultdict(Counter)
    for sc, boxes, arms, asked in link(*paths):
        miss = {i for i, (a, b) in enumerate(sc.events) if not any(a < r and l < b for l, r in boxes)}
        for arm, pts in arms.items():
            hit = sc.hits(pts) & miss
            windows = [sc.hits(list(range(p-2, p+3))) for p in pts]
            cells = {p//60 for p in pts}
            touched = set().union(*windows) & miss
            c = totals[arm]
            c.update(files=1, windows=len(pts), cells=len(cells), asked_cells=len(cells & asked),
                     asked=sum(p//60 in asked for p in pts), empty=sum(not w for w in windows),
                     normal_center=int((sc.ids[pts] < 0).sum()), files_touch=int(bool(touched)),
                     full_rescue=int(bool(hit) and len(miss) == len(sc.events)))
            for group in ("short", "long"):
                eligible = sc.groups[group] & miss
                graph = csr_matrix([[int(j in w) for j in sorted(eligible)] for w in windows], dtype=int)
                matches = maximum_bipartite_matching(graph, perm_type="column")
                c[group] += len(hit & eligible)
                c[group+"_touch"] += len(touched & eligible)
                c[group+"_ceiling"] += int((matches >= 0).sum())
    print(json.dumps(totals, sort_keys=True, indent=2))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    main(*map(Path, sys.argv[1:]))
