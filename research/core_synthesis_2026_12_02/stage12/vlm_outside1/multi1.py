"""Historical MICRO visibility, paired Q1 readings, and fixed-slot point localization."""
from collections import Counter, defaultdict
import csv
import gzip
import json
import os
from pathlib import Path
import sys

import numpy as np

from pair1 import core, load, preassign, save, sha, tally


def decode(first, second):
    # The two slot permutations are checked against the archived queue below.
    letters = list("ABCDE")
    if first in letters and second in letters:
        i = letters.index(first)
        if i == (letters.index(second)+2) % 5:
            return i
    return None


def replies(path, pin, needed):
    assert sha(path.read_bytes()) == pin
    answers, tokens = {}, {}
    with path.open() as f:
        for r in map(json.loads, f):
            h = r["body"]
            if h in needed:
                assert h not in answers and (r["http"], r["finish"], r["attempts"]) == (200, "stop", 1)
                answers[h] = r["answer"]
                tokens[h] = r["prompt_tokens"] + r["completion_tokens"]
    assert answers.keys() == needed
    return answers, tokens


def select(plan, base, history):
    scores = load(base/"out/pred_seal.json", "447127dea5180f1942bb14d5b16a4e731c0d6d5169d9fe3a5a2355cabfa0955a")
    path = history/"micro/queue.jsonl"
    assert sha(path.read_bytes()) == "b60be71746bbe90888c404ad4746db5d8aac086c0e0d7b577dc438a9df7948e7"
    micro = defaultdict(list)
    with path.open() as f:
        for q in map(json.loads, f):
            k = q["key"]
            if k not in plan:
                continue
            s = q["seed"]
            assert q["W"] == 60 and s//60 == q["j"] and s % 5 == 2
            assert [v["slots"] for v in q["views"]] == [[0, 1, 2, 3, 4], [2, 3, 4, 0, 1]]
            ids = [i for i, ((l, r, p), _, _) in enumerate(plan[k]) if l <= s-2 and s+2 < r]
            assert len(ids) <= 1
            micro[k].append((s, ids[0] if ids else None, [v["body"] for v in q["views"]]))

    slots = defaultdict(dict)
    far = defaultdict(dict)
    for k in plan:
        path = base/"private"/(k+".npz")
        assert sha(path.read_bytes()) == scores["files"][k]
        with np.load(path) as f:
            d = f["M2_NONE"]
        for s, i, bodies in micro[k]:
            assert 6 <= s < len(d)-6
            if i is None:
                continue
            # Preserve empty entries for files whose in-box grids all contain P0.
            first_slots, far_slots = slots[k], far[k]
            p = plan[k][i][0][2]
            if abs(p-s) <= 2:
                continue
            best = s-2+int(np.argmax(d[s-2:s+3]))
            first_slots.setdefault(i, (s, best, bodies))
            if i not in far_slots or abs(p-s) > abs(p-far_slots[i][0]):
                far_slots[i] = (s, best, bodies)
    assert sha(json.dumps(slots, sort_keys=True).encode()) == "11e20d7d7f2961645308d6b8edb60ed73abe27ebe71e9f67f27252f4908020fa"
    assert slots.keys() == far.keys() and all(slots[k].keys() == far[k].keys() for k in slots)
    print("FAR", sha(json.dumps(far, sort_keys=True).encode()))
    return micro, slots, far


def confusion(c, name, predicted, actual):
    outcome = ("t" if predicted == actual else "f") + ("p" if predicted else "n")
    c[name+"_"+outcome] += 1


def stages(root, history, queue, micro):
    sealed = load(root/"public/pred_seal.json", "688201e1e080cc9f9b2168a89241ce982dee95428bf09298b85a9cf670e2bfda")
    path = history/"first/queue.jsonl"
    assert sha(path.read_bytes()) == "16f052048dd30277ab907d8f3b0823b1cbda17aea8744cdac47270076eb85e40"
    first = defaultdict(set)
    with path.open() as f:
        for q in map(json.loads, f):
            if q["key"] in queue and q["W"] == 60 and q["views"]:
                first[q["key"]].add(q["j"])
    out = {}
    for k in queue:
        path = root/"private"/(k+".json.gz")
        assert sha(path.read_bytes()) == sealed["files"][k]
        with gzip.open(path) as f:
            evidence = json.load(f)["evidence"]
        asked = {e["j"]: e for e in evidence if e["W"] == 60 and e["asked"]}
        assert list(asked) == list(queue[k])
        positive = {j for j, e in asked.items() if e["sign"] == 1}
        assert {s//60 for s, _, _ in micro[k]} <= first[k] <= positive
        assert all(asked[s//60]["start"] == s-2 for s, _, _ in micro[k])
        out[k] = dict(asked=set(asked), positive=positive, first=first[k])
    return out


def funnel(ids, parents, questions, chosen, answers, windows):
    """Condition on a correct primary point; count a second event only inside its parent."""
    stages = ("outer", "asked", "positive", "first", "visible", "central", "legal", "chosen", "point")
    seen = {name: set() for name in stages}
    primary = {ids[box[2]] for box, _, _ in parents}
    c = Counter()
    for i, ((l, r, p), _, _) in enumerate(parents):
        if ids[p] == 0:
            continue
        spans = dict(outer=[(l, r)], visible=[], central=[], legal=[], chosen=[], point=[])
        for name, js in windows.items():
            spans[name] = [(60*j, 60*j+60) for j in js]
        for s, parent, _ in questions:
            start = s//60*60
            spans["visible"].append((max(s-6, start), min(s+7, start+60)))
            spans["central"].append((s-2, s+3))
            if parent == i and abs(s-p) > 2:
                spans["legal"].append((s-2, s+3))
        if i in chosen:
            s, best, bodies = chosen[i]
            offset = decode(*(answers[h] for h in bodies))
            point = s-2+offset if offset is not None else best
            spans["chosen"].append((s-2, s+3))
            spans["point"].append((point, point+1))
        prior = None
        for name in stages:
            found = {e for a, b in spans[name] if l < b and r > a
                     for e in np.unique(ids[max(l, a):min(r, b)]) if e and e != ids[p]}
            assert prior is None or found <= prior
            c[name+"_boxes"] += int(bool(found))
            seen[name].update(found)
            prior = found
    for name, found in seen.items():
        c[name+"_events"] = len(found)
        c[name+"_unseen"] = len(found-primary)
    return c


def score_file(y, parents, questions, chosen, far, answers, dual, windows):
    ids = np.cumsum(np.diff(np.r_[0, y]) == 1)*y
    lengths = np.bincount(ids)

    def events(l, r):
        return set(np.unique(ids[l:r]))-{0}

    c = Counter()
    for s, i, bodies in questions:
        multiple = all(answers[h] == "MULTIPLE" for h in bodies)
        for name, radius in (("visible", 6), ("central", 2)):
            seen = events(s-radius, s+radius+1)
            confusion(c, name, multiple, len(seen) >= 2)
            c[name+"_multi_single"] += int(sum(lengths[e] == 1 for e in seen) >= 2)
            c[name+"_one_long"] += int(len(seen) == 1 and lengths[next(iter(seen))] > 60)
            if multiple:
                c[name+"_flagged_"+str(min(len(seen), 2))] += 1
        if i is not None:
            l, r, _ = parents[i][0]
            confusion(c, "parent_by_question", multiple, len(events(l, r)) >= 2)

    rows = []
    for i, ((l, r, p), _, pair) in enumerate(parents):
        parent_ids = events(l, r)
        c["multi_parents"] += int(len(parent_ids) >= 2)
        if len(pair) == 2:
            first, second = [events(x, x+5) for _, x, _ in pair]
            different = bool(first and second and len(first | second) >= 2)
            confusion(c, "pair_parent", dual[i], len(parent_ids) >= 2)
            confusion(c, "pair_distinct", dual[i], different)
            if dual[i]:
                c["pair_same_only"] += int(bool(first and second) and not different)
                c["pair_missing"] += int(not first or not second)
        arms = {name: [(p, p+1)] for name in ("p0", "vit", "middle", "vlm", "far_best", "far_micro")}
        if i in chosen:
            s, best, bodies = chosen[i]
            offset = decode(*(answers[h] for h in bodies))
            point = s-2+offset if offset is not None else best
            c["slots"] += 1
            c["resolved"] += int(offset is not None)
            c["moved"] += int(point != best)
            c["eligible_multi"] += int(len(parent_ids) >= 2)
            visible = events(s-2, s+3)-{ids[p]}
            c["available_new"] += int(bool(visible))
            c["available_second"] += int(ids[p] != 0 and bool(visible))
            fs, fb, fviews = far[i]
            fo = decode(*(answers[h] for h in fviews))
            c["far_changed"] += int(fs != s)
            c["far_available_second"] += int(ids[p] != 0 and bool(events(fs-2, fs+3)-{ids[p]}))
            points = dict(vit=best, middle=s, vlm=point, far_best=fb, far_micro=fs-2+fo if fo is not None else fb)
            for name, x in points.items():
                assert x != p and l <= x < r
                arms[name].append((x, x+1))
                role = ("normal_extra" if not ids[x] else "repeat" if ids[p] == ids[x]
                        else "second" if ids[p] else "first_hit")
                c[name+"_"+role] += 1
        rows.append(((l, r), arms))
    c.update(tally(y, rows))
    for name, old in (("far_best", "vit"), ("far_micro", "vlm")):
        hits = tally(y, [(box, dict(vit=arms[old], vlm=arms[name])) for box, arms in rows])
        for field in ("gain_single", "loss_single", "gain_short", "loss_short", "gain_long", "loss_long"):
            c[name+"_"+field] = hits[field]
    assert c["vlm_samples"] == c["middle_samples"] == len(parents)+len(chosen)
    for name in ("vit", "vlm", "middle", "far_best", "far_micro"):
        assert sum(c[name+"_"+r] for r in ("normal_extra", "repeat", "second", "first_hit")) == len(chosen)
    track = funnel(ids, parents, questions, chosen, answers, windows)
    assert track["point_boxes"] == c["vlm_second"] and track["chosen_boxes"] == c["available_second"]
    return c, track


def replay(root, base, truth, history):
    sample, plan, queue = preassign(root, base, history/"q1")
    micro, slots, far = select(plan, base, history)
    windows = stages(root, history, queue, micro)
    bodies = {h for qs in micro.values() for _, _, hs in qs for h in hs}
    used = {h for chosen in slots.values() for _, _, hs in chosen.values() for h in hs}
    far_used = {h for chosen in far.values() for _, _, hs in chosen.values() for h in hs}
    assert len(bodies) == 358
    answers, tokens = replies(history/"micro/answers.jsonl",
                              "98c5cd666ca2d40e87e4a8ab6fb8055fb85142c589552057d6f5019f0db9ee5d", bodies)
    q1 = {k: {i: [queue[k][j] for j, _, _ in pair]
              for i, (_, _, pair) in enumerate(plan[k]) if len(pair) == 2} for k in plan}
    targets = {v["body"] for pairs in q1.values() for pair in pairs.values() for vs in pair for v in vs}
    votes, cost = replies(history/"q1/answers.jsonl",
                          "a332fc3808a666036a8eb0604c1f5b35239c9ba7bde53cee69e6c642d170be37", targets)
    dual = {k: {i: all(core.row_reading(vs, votes) == "D" for vs in pair)
                for i, pair in pairs.items()} for k, pairs in q1.items()}
    assert sum(sum(d.values()) for d in dual.values()) == 51
    table = base/"out/roster.csv"
    assert sha(table.read_bytes()) == "079af8f9d3cc85c5c96bbc619d41dc083a1f84cea5392f69a20a0e5fea13cd58"
    with table.open() as f:
        labels = {r["key"]: r["label_sha256"] for r in csv.DictReader(f)}
    totals = defaultdict(Counter)
    sources = Counter()
    for t in sample:
        k = t["key"]
        y = np.load(truth/(k+".npy")).astype(np.int8)
        assert sha(y.tobytes()) == labels[k]
        c, track = score_file(y, plan[k], micro[k], slots[k], far[k], answers, dual[k], windows[k])
        c["active_files"] = int(bool(slots[k]))
        totals["all"].update(c)
        totals["track"].update(track)
        sources[t["source"]] += c["net"]
        if t["domain"] not in ("Finance", "Environment"):
            totals["other"].update(c)
            totals["track_other"].update(track)
    totals["source_deltas"] = sorted(sources.values())
    totals["costs"] = dict(micro=len(bodies), micro_tokens=sum(tokens.values()),
                           selected=len(used), selected_tokens=sum(tokens[h] for h in used),
                           far=len(far_used), far_tokens=sum(tokens[h] for h in far_used),
                           q1=len(targets), q1_tokens=sum(cost.values()))
    return totals


if __name__ == "__main__":
    assert __debug__ and os.nice(0) == 19 and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    os.umask(0o077)
    result = replay(*map(Path, sys.argv[1:]))
    print("RESULT", save("multi1.json", result))
    for name in ("costs", "source_deltas", "all", "other", "track", "track_other"):
        print(name, result[name])
