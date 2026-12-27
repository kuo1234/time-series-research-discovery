"""Read-only replay of two historical answer sets. All intervals are half open."""
from collections import Counter, defaultdict
import csv
import gzip
import json
import os
from pathlib import Path
import sys

import numpy as np

from overview_d_score import INPUTS, JOBS, load, save, sha, verify


def center(l, r, p, width):
    a = max(l, min(p-width//2, r-width))
    assert l <= a <= p < a+width <= r
    return a, a+width


def clipped(boxes, answers):
    candidates = defaultdict(list)
    for a, b in answers:
        matches = [(i, max(a, l), min(b+1, r)) for i, (l, r) in enumerate(boxes)
                   if a < r and b >= l]
        if len(matches) == 1:
            i, start, end = matches[0]
            candidates[i].append((start, end))
    return [candidates[i][0] if len(candidates[i]) == 1 else tuple(box)
            for i, box in enumerate(boxes)]


def sections(box, starts, d, protect):
    l, r, peak = box
    fixed = [center(l, r, peak, min(5, r-l))] if protect else []

    def eligible(a):
        return l <= a and a+5 <= r and all(a+5 <= x or a >= z for x, z in fixed)

    chosen = list(dict.fromkeys(a for a in starts if eligible(a)))[:2]
    if not chosen:
        return fixed, fixed, 0
    grid = [a for a in range(l+(-l)%5, r-4, 5) if eligible(a)]
    assert set(chosen) <= set(grid)
    ranked = sorted(grid, key=lambda a: -d[a:a+5].max())[:len(chosen)]
    return fixed+[(a, a+5) for a in chosen], fixed+[(a, a+5) for a in ranked], len(chosen)


def tally(y, rows):
    events = np.flatnonzero(np.diff(np.r_[0, y, 0])).reshape(-1, 2)
    ids = np.cumsum(np.diff(np.r_[0, y]) == 1)*y
    totals = Counter(files=1, parents=len(rows))
    hits = defaultdict(set)
    masks = defaultdict(lambda: np.zeros(len(y), bool))
    for (l, r), arms in rows:
        for name, spans in {"outer": [(l, r)], **arms}.items():
            seen = set()
            for a, b in spans:
                assert l <= a < b <= r and not masks[name][a:b].any()
                masks[name][a:b] = True
                seen.update(np.unique(ids[a:b]).tolist())
            seen.discard(0)
            totals[name+"_parents"] += int(bool(seen))
            hits[name].update(seen)
    assert masks["vlm"].sum() == masks["vit"].sum()
    for name, mask in masks.items():
        totals[name+"_samples"] = int(mask.sum())
        totals[name+"_normal"] = int((mask & (y == 0)).sum())
        assert hits[name] == {i for i, (l, r) in enumerate(events, 1) if mask[l:r].any()}
    for i, (l, r) in enumerate(events, 1):
        kind = "single" if r-l == 1 else "short" if r-l <= 60 else "long"
        for name in masks:
            totals[name+"_"+kind] += int(i in hits[name])
        if (i in hits["vit"]) != (i in hits["vlm"]):
            totals[("gain_" if i in hits["vlm"] else "loss_")+kind] += 1
    totals["net"] = len(hits["vlm"])-len(hits["vit"])
    totals["wins"] = int(totals["net"] > 0)
    totals["losses"] = int(totals["net"] < 0)
    return totals


def panorama(prev, data, peaks):
    cases = load(prev/"inputs.json", INPUTS)["cases"]
    answers, _, _ = verify("43dcb263bff56ad79b1e7043ea9627ad459cd15aacd49e1d02825056259ecc60", cases)
    jobs = {k: v for i, h in enumerate(JOBS)
            for k, v in load(data/"cpu"/f"job{i}.json", h)["jobs"].items()}
    total = Counter()
    for k, case in cases.items():
        boxes = case["boxes"]
        inner = clipped(boxes, answers[k])
        rows = []
        for (l, r), (a, b) in zip(boxes, inner, strict=True):
            total["modified"] += int((l, r) != (a, b))
            rows.append(((l, r), dict(vlm=[(a, b)], vit=[center(l, r, peaks[k][l, r], b-a)])))
        with np.load(data/"truth"/(k+".npz")) as f:
            y = f["y"].astype(np.int8)
        assert sha(y.tobytes()) == jobs[k]["label"]
        total.update(tally(y, rows))
    return total


def original_peaks(prev, outside, v4, v3):
    meta = load(prev/"inputs.json", INPUTS)
    seal = load(outside/"seal.json", "5574c8d2b05190158a5de276bce4ab5ffe2bfb7ff11707b1765a199537d7b551")
    maps = []
    for root, pin in ((v4, "ba66788e2be5a9b40c0c43b60abf764065791d93771d58d8dc5cd114719bf87f"),
                      (v3, "391f9371c8cfcfd38c5b2401d558d93451256ceaecc730328a6ccfacb915c2ed")):
        key = load(root/"out/REAL_input.json", pin)["mapping"]
        maps.append(load(root/"private/REAL/mapping.json", key))
    index = load(outside/"mapping.json", load(outside/"inputs.json", seal["input"])["mapping"])
    result = {}
    for i, (panel, key) in index.items():
        if panel != "REAL":
            continue
        k = maps[1][maps[0][key]]
        if k in meta["cases"]:
            rec = load(outside/"pred"/(i+".json"), seal["files"][i])
            assert rec["boxes"] == meta["cases"][k]["boxes"]
            result[k] = dict(zip(map(tuple, rec["boxes"]), rec["p0"], strict=True))
    return result


def local(root, base, truth):
    sample = load(root/"real3-v1/selection.json", "008e38ba9e049e83ddb4006c1fdae85edaac9290d2dafa3c069cba5b59e70019")
    sealed = load(root/"public/pred_seal.json", "688201e1e080cc9f9b2168a89241ce982dee95428bf09298b85a9cf670e2bfda")
    scores = load(base/"out/pred_seal.json", "447127dea5180f1942bb14d5b16a4e731c0d6d5169d9fe3a5a2355cabfa0955a")
    table = base/"out/roster.csv"
    assert sha(table.read_bytes()) == "079af8f9d3cc85c5c96bbc619d41dc083a1f84cea5392f69a20a0e5fea13cd58"
    with table.open() as f:
        labels = {r["key"]: r["label_sha256"] for r in csv.DictReader(f)}
    totals = defaultdict(Counter)
    for t in sample:
        k = t["key"]
        path = root/"private"/(k+".json.gz")
        assert sha(path.read_bytes()) == sealed["files"][k]
        with gzip.open(path) as f:
            rec = json.load(f)
        path = base/"private"/(k+".npz")
        assert sha(path.read_bytes()) == scores["files"][k]
        with np.load(path) as f:
            d = f["M2_NONE"]
        orig, = [r for r in rec["records"] if r["smooth"] == "Bi" and r["alpha"] == "0.1"]
        raw = np.ascontiguousarray(d, dtype="<f8")
        assert sha(f"{raw.shape}|{raw.dtype.str}|".encode()+raw.tobytes()) == orig["hashes"]["d_hash"]
        starts = [e["start"] for e in rec["evidence"] if e["W"] == 60 and e["asked"]
                  and e["sign"] == 1 and type(e["start"]) is int]
        for protect in (False, True):
            rows = []
            slots = active = 0
            for parent in orig["parents"]:
                l, r, p = parent["b"]
                a, b, count = sections((l, r, p), starts, d, protect)
                slots += count
                active += int(count > 0)
                if not a:
                    a = b = [(l, r)]
                arms = dict(vlm=a, vit=b)
                if protect:
                    arms["p0"] = a[:1]
                rows.append(((l, r), arms))
            y = np.load(truth/(k+".npy")).astype(np.int8)
            assert sha(y.tobytes()) == labels[k] and len(y) == len(d)
            stats = tally(y, rows)
            stats.update(slots=slots, active=active, active_files=int(active > 0))
            tag = "protect" if protect else "replace"
            totals[tag].update(stats)
            if t["domain"] not in ("Finance", "Environment"):
                totals[tag+"_other"].update(stats)
    return totals


if __name__ == "__main__":
    assert __debug__ and os.nice(0) == 19 and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    os.umask(0o077)
    prev, data, outside, v4, v3, root, base, truth = map(Path, sys.argv[1:])
    peaks = original_peaks(prev, outside, v4, v3)
    report = local(root, base, truth)
    report["panorama"] = panorama(prev, data, peaks)
    print("RESULT", save("inner1.json", report))
    for g, a in report.items():
        print(g, dict(a))
