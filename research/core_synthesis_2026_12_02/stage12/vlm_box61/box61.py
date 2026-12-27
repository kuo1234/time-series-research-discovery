"""BOX61: read-only historical diagnostics. No model calls. Half-open intervals."""
import csv
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
import sys
import time
import numpy as np


def safe(n, boxes):
    return [i for i in range(len(boxes))
            if (boxes[i+1][0] if i+1 < len(boxes) else n) -
               (boxes[i-1][1] if i else 0) < 61]


def move(d, boxes, i):
    a, b = boxes[i]
    width = b-a
    gaps = zip([0]+[r+1 for l, r in boxes], [l-1 for l, r in boxes]+[len(d)])
    off = (width-1)//2
    best = None
    for left, right in gaps:
        if right-left < width:
            continue
        start = left+off
        p = start+int(d[start:right-width+off+1].argmax())
        if best is None or d[p] > d[best]:
            best = p
    return None if best is None else [best-off, best-off+width]


def plan(d, boxes):
    eligible = safe(len(d), boxes)
    peaks = [d[a:b].max() for a, b in boxes]
    choices = {}
    for tag, pool in (("SAFE", eligible), ("WIDTH", eligible), ("FREE", range(len(boxes)))):
        choices[tag] = None
        if pool:
            i = min(pool, key=(lambda j: boxes[j][1]-boxes[j][0]) if tag == "WIDTH" else peaks.__getitem__)
            new = move(d, boxes, i)
            if new:
                choices[tag] = [i, new]
    return choices


def covered(boxes, events):
    return {i for i, (a, b) in enumerate(events) if any(l < b and a < r for l, r in boxes)}


def hash_file(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p, pin):
    assert hash_file(p) == pin
    return json.loads(p.read_bytes())


def save(p, data):
    with p.open("x") as f:
        json.dump(data, f, sort_keys=True, allow_nan=False)
    return hash_file(p)


def predict(outside, universe):
    outside, universe = Path(outside), Path(universe)
    seal = read(outside/"seal.json", "5574c8d2b05190158a5de276bce4ab5ffe2bfb7ff11707b1765a199537d7b551")
    data = read(outside/"inputs.json", seal["input"])
    ids = {k: i for i, (panel, k) in read(outside/"mapping.json", data["mapping"]).items() if panel == "REAL"}
    links = read(universe/"links.json", "d5301981b60f7d21f09b96cd5ff5e373b2595a9b94d2915009e06e8d37855f81")
    assert len(links) == 350 == len({v["u"] for v in links.values()})
    predictions = {}
    cpu = 0.
    for token, link in sorted(links.items()):
        key = ids[link["u"]]
        p = outside/"blind"/(key+".npz")
        assert hash_file(p) == data["files"][key]
        with np.load(p) as src:
            d = src["d"]
        assert np.isfinite(d).all() and d.ndim == 1
        base = read(outside/"pred"/(key+".json"), seal["files"][key])
        boxes = base["boxes"]
        assert [a+int(d[a:b].argmax()) for a, b in boxes] == base["p0"]
        start = time.process_time()
        actions = plan(d, boxes)
        cpu += time.process_time()-start
        predictions[token] = dict(n=len(d), boxes=boxes, actions=actions)
    pin = save(Path("pred.json"), dict(files=predictions, code=hash_file(Path(__file__))))
    print("SEALED", pin, "plan_cpu_seconds", round(cpu, 4))


def evidence(n, boxes):
    # Set of starts of all 61-point intervals touching an alarm.
    seen = np.zeros(n-60, bool)
    for a, b in boxes:
        seen[max(0, a-60):b] = True
    return seen


def evaluate(row, y):
    n, boxes = row["n"], row["boxes"]
    assert len(y) == n and n >= 61
    events = np.flatnonzero(np.diff(np.r_[0, y, 0])).reshape(-1, 2).tolist()
    groups = {name: {i for i, (a, b) in enumerate(events) if check(b-a)} for name, check in
              (("short", lambda w: w <= 60), ("single", lambda w: w == 1), ("long", lambda w: w > 60))}
    hits = [covered([box], events) for box in boxes]
    old = set().union(*hits)
    empty = {i for i, h in enumerate(hits) if not h}
    donors = set(safe(n, boxes))
    can = empty & donors
    missed = len(old) < len(events)
    # Oracle only: the shortest empty donor fits every gap that a longer
    # donor could use. Any point of a sufficiently large gap is reachable.
    reachable = set()
    if can:
        width = min(boxes[i][1]-boxes[i][0] for i in can)
        gaps = zip([0]+[r+1 for l, r in boxes], [l-1 for l, r in boxes]+[n])
        reachable = covered([(l, r) for l, r in gaps if r-l >= width], events)
    old61 = evidence(n, boxes)
    assert donors == {i for i in range(len(boxes)) if np.array_equal(
        old61, evidence(n, boxes[:i]+boxes[i+1:]))}
    s = "no_box" if not boxes else "all_empty" if not old else "mixed" if empty else "all_hit"
    counts = Counter(files=1, boxes=len(boxes), empty=len(empty), points=sum(b-a for a,b in boxes),
                     normal=sum(int((y[a:b] == 0).sum()) for a, b in boxes),
                     oracle_hit_files=int(bool(reachable)), oracle_new_files=int(bool(reachable-old)),
                     safe=len(donors), safe_empty=len(can), safe_files=int(bool(donors)),
                     safe_empty_files=int(bool(can)), safe_empty_miss_files=int(bool(can) and missed),
                     any_empty_miss_files=int(bool(empty) and missed))
    result = {"base": counts, s: counts.copy()}
    for name, change in row["actions"].items():
        c = result[name] = Counter(dict.fromkeys(["moves", "net", "normal_delta", "touch_new", "old_only"], 0))
        if not change:
            continue
        i, (a, b) = change
        l, r = boxes[i]
        assert 0 <= a < b <= n and b-a == r-l and all(b < left or a > right for left, right in boxes)
        after = sorted(boxes[:i]+boxes[i+1:]+[[a, b]])
        add = covered([[a, b]], events)
        now = covered(after, events)
        lost = old-now
        if name != "FREE":
            assert not (old61 & ~evidence(n, after)).any() and not lost & groups["long"]
        c.update(moves=1, out_hit=int(bool(hits[i])), in_hit=int(bool(add)),
                 donor_empty=int(i in empty), net=int(bool(add))-int(bool(hits[i])),
                 normal_delta=int(y[l:r].sum())-int(y[a:b].sum()),
                 touch_new=int(bool(add-old)), old_only=int(bool(add) and add <= old),
                 random_empty=len(empty)/len(boxes) if name == "FREE" else len(can)/len(donors))
        for label, group in groups.items():
            c[label+"_gain"] = len((now-old) & group)
            c[label+"_loss"] = len(lost & group)
    return result


def score(pin, universe, roster, truth):
    pred = read(Path("pred.json"), pin)
    assert pred["code"] == hash_file(Path(__file__))
    links = read(Path(universe)/"links.json", "d5301981b60f7d21f09b96cd5ff5e373b2595a9b94d2915009e06e8d37855f81")
    assert pred["files"].keys() == links.keys() and len(links) == 350
    save(Path("opened.json"), dict(pin=pin, at=time.time()))
    assert hash_file(Path(roster)) == "079af8f9d3cc85c5c96bbc619d41dc083a1f84cea5392f69a20a0e5fea13cd58"
    with open(roster) as f:
        meta = {r["key"]: r for r in csv.DictReader(f) if r["key"].startswith("u")}
    assert len(meta) == 350 and set(meta) == {r["key"] for r in links.values()}
    total = defaultdict(Counter)
    sources = defaultdict(Counter)
    for token, row in pred["files"].items():
        k = links[token]["key"]
        y = np.load(Path(truth)/(k+".npy")).astype(np.int8)
        assert hashlib.sha256(y.tobytes()).hexdigest() == meta[k]["label_sha256"]
        stats = evaluate(row, y)
        for tag, counts in stats.items():
            total[tag].update(counts)
        sources[meta[k]["source"]].update(stats["SAFE"])
    b = total["base"]
    assert (b["boxes"], b["points"], b["empty"], b["normal"]) == (1902, 1908840, 960, 1488905)
    a = total["SAFE"]
    worst = min(a["net"]-s["net"] for s in sources.values())
    ok = (a["net"] > 0 and not a["long_loss"] and a["short_gain"] > a["short_loss"]
          and a["single_gain"] >= a["single_loss"] and a["normal_delta"] <= 0 and worst > 0)
    summary = dict(totals=total, sources=len(sources), positive_sources=sum(s["net"] > 0 for s in sources.values()),
                   worst_without_source=worst, decision="EXPLORE" if ok else "STOP")
    print("SUMMARY", save(Path("summary.json"), summary), json.dumps(summary))


if __name__ == "__main__":
    if not __debug__ or os.nice(0) != 19 or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CPU only with checks enabled")
    os.umask(0o077)
    {"predict": predict, "score": score}[sys.argv[1]](*sys.argv[2:])
