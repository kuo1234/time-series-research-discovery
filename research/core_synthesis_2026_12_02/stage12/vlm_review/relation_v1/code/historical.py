"""REL1 V1, REAL3 on the original machine. Uses the pinned MULTI1 modules.
Only 'score' may open labels. Output files are PRIVATE.
"""
from collections import Counter, defaultdict
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np

from protocol import best, digest, load, require, supply, write
from metrics import capacity, compare, events, protected_short, score

PINS = {
    "base": "447127dea5180f1942bb14d5b16a4e731c0d6d5169d9fe3a5a2355cabfa0955a",
    "roster": "079af8f9d3cc85c5c96bbc619d41dc083a1f84cea5392f69a20a0e5fea13cd58",
    "replies": "98c5cd666ca2d40e87e4a8ab6fb8055fb85142c589552057d6f5019f0db9ee5d"
}


def prepare(root, base, history, out):
    import multi1 as m  # original f187c8f0 on PYTHONPATH, not required by score
    sample, plan, queue = m.preassign(root, base, history/"q1")
    micro, slots, far = m.select(plan, base, history)
    windows = m.stages(root, history, queue, micro)
    needed = {h for qs in micro.values() for _, _, hs in qs for h in hs}
    require(len(needed) == 358, "MICRO receipt count")
    answers, _ = m.replies(history/"micro/answers.jsonl", PINS["replies"], needed)
    files = load(base/"out/pred_seal.json", PINS["base"])["files"]
    why = defaultdict(dict)
    with (history/"q1/queue.jsonl").open() as f:
        for q in map(json.loads, f):
            if q["key"] in plan:
                why[q["key"]][f'{q["W"]}/{q["j"]}'] = "asked" if q["views"] else q.get("why") or "unknown"
    saved = {}
    for t in sample:
        k = t["key"]
        npz = base/"private"/(k+".npz")
        require(digest(npz) == files[k], "score digest")
        with np.load(npz, allow_pickle=False) as arrays:
            d = arrays["M2_NONE"]
        parents = [list(v[0]) for v in plan[k]]
        fresh = supply(d, parents)
        grids = defaultdict(list)
        for s, i, _ in micro[k]:
            if i is not None and abs(parents[i][2]-s) > 2:
                grids[i].append(s-2)
        arms = {a: {} for a in ("first_peak", "first_center", "first_micro", "far_peak", "far_micro")}
        for tag, group in (("first", slots), ("far", far)):
            for i, (s, high, requests) in group.get(k, {}).items():
                offset = m.decode(*(answers[h] for h in requests))
                require(high == best(d, s-2), "grid maximum mismatch")
                arms[tag+"_peak"][i] = high
                arms[tag+"_micro"][i] = high if offset is None else s-2+offset
                if tag == "first":
                    arms["first_center"][i] = s
        saved[k] = dict(fresh=fresh, windows={a: sorted(v) for a, v in windows[k].items()},
                        why=why[k], grids=dict(grids), arms=arms)
    require(len(saved) == 53 and sum(len(v["grids"]) for v in saved.values()) == 73, "wrong panel")
    require(sum(len(v["fresh"]["parents"]) for v in saved.values()) == 279, "wrong parent count")
    require(sum(bool(v["grids"]) for v in saved.values()) == 41, "wrong active file count")
    require(sum(map(len, micro.values())) == 179, "wrong MICRO count")
    print("PRIVATE PREDICTION SHA256", write(out, saved))


def diagnostic(ids, parents, record):
    # Reproduce MULTI1's parent-local denominator, plus globally new events.
    primary = {ids[p] for _, _, p in parents} | {0}
    rows = []
    for i, (l, r, p) in enumerate(parents):
        if not ids[p]:
            continue
        other = set(ids[l:r]) - {0, ids[p]}
        if not other:
            continue
        seen = dict(outer=other)
        for name in ("asked", "positive", "first"):
            seen[name] = {e for j in record["windows"][name] if j*60 < r and j*60+60 > l
                          for e in ids[max(j*60, l):min(j*60+60, r)]} & other
        gs = record["grids"].get(str(i), [])
        seen["legal"] = {e for a in gs for e in ids[a:a+5]} & other
        seen["chosen"] = (set(ids[gs[0]:gs[0]+5]) & other) if gs else set()
        seen["point"] = ({ids[record["arms"]["first_micro"][str(i)]]} & other) if gs else set()
        names = list(seen)
        require(all(seen[b] <= seen[a] for a, b in zip(names, names[1:])), "non-nested stages")
        # Multi-label reasons; parent-specific and W60-specific, not attributed model errors.
        cells = {x//60 for x in range(l, r) if ids[x] in other}
        causes = {}
        for j in sorted(cells):
            reason = record["why"].get(f"60/{j}", "unscheduled")
            if reason == "unscheduled" and any(
                record["why"].get(f"{w}/{60*j//w}") == "asked" for w in (240, 960)
            ):
                reason = "only_coarse_asked"
            causes[j] = reason
        rows.append(dict(i=i, seen={a: sorted(es) for a, es in seen.items()},
                         unseen={a: sorted(es-primary) for a, es in seen.items()},
                         deepest=next(a for a in reversed(names) if seen[a]), cells=causes))
    return rows


def evaluate(pred, pin, base, truth, out):
    from hashlib import sha256
    records = load(pred, pin)
    roster = base/"out/roster.csv"
    require(digest(roster) == PINS["roster"], "roster digest")
    with roster.open() as f:
        hashes = {r["key"]: r["label_sha256"] for r in csv.DictReader(f)}
    counts, totals, files = Counter(), defaultdict(Counter), {}
    for k, rec in records.items():
        y = np.load(truth/(k+".npy"), allow_pickle=False)
        require(y.ndim == 1 and len(y) == rec["fresh"]["n"], "label dimensions")
        ids, lengths = events(y)
        require(sha256(y.astype(np.int8).tobytes()).hexdigest() == hashes[k], "label digest")
        plan, detail = rec["fresh"], {}
        parents = plan["parents"]
        stages = diagnostic(ids, parents, rec)
        for row in stages:
            counts.update(a for a, found in row["seen"].items() if found)
        old = {int(i): xs for i, xs in rec["grids"].items()}
        k0 = len(old)
        ref_old = {int(i): x for i, x in rec["arms"]["first_peak"].items()}
        ref_new = {v["i"]: v["hi"][v["base"]] for v in plan["pool"][:plan["k"]]}
        for label, windows, limit in [
            ("old_first", {i: xs[:1] for i, xs in old.items()}, k0), ("old_all", old, k0),
            ("fresh_fixed", {v["i"]: v["starts"] for v in plan["pool"][:plan["k"]]}, plan["k"]),
            ("fresh_pool", {v["i"]: v["starts"] for v in plan["pool"]}, plan["k"])
        ]:
            upper, edges = capacity(ids, lengths, parents, windows, limit)
            ref = ref_old if label.startswith("old_") else ref_new
            guard = protected_short(ids, lengths, parents, windows, ref)
            baseline, _, _ = score(ids, lengths, parents, ref)
            detail[label] = dict(limit=limit, upper=upper, protected=guard, reference=baseline,
                                 edges={i: sorted(v) for i, v in edges.items()})
        arms = {a: {int(i): x for i, x in pts.items()} for a, pts in rec["arms"].items()}
        for a, pts in arms.items():
            c, hits, guard = score(ids, lengths, parents, pts)
            delta = compare(ids, lengths, parents, arms["first_peak"], pts)
            totals[a].update(c)
            detail[a] = dict(summary=c, vs_first_peak=delta, hits=sorted(hits), long_guard=sorted(guard))
        files[k] = dict(stages=stages, detail=detail)
    expected = dict(outer=59, asked=30, positive=26, first=22, legal=13, chosen=8, point=6)
    require(dict(counts) == expected, "check REAL3 stage counts")
    require([totals[a]["hits"] for a in ("first_peak", "first_center", "first_micro", "far_micro")]
            == [144, 146, 150, 151], "check REAL3 event IDs")
    print("PRIVATE AUDIT SHA256", write(out, dict(prediction=pin, counts=counts, totals=totals, files=files)))


if __name__ == "__main__":
    os.umask(0o077)
    require(__debug__ and os.environ.get("CUDA_VISIBLE_DEVICES") == "", "use CPU, no python -O")
    if sys.argv[1] == "prepare":
        prepare(*map(Path, sys.argv[2:]))
    elif sys.argv[1] == "score":
        evaluate(Path(sys.argv[2]), sys.argv[3], *map(Path, sys.argv[4:]))
    else:
        raise SystemExit("prepare LOCAL2 BASE HISTORY PRIVATE.json | score PRIVATE.json PIN BASE TRUTH AUDIT.json")
