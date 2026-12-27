"""PAIR1: choose between two preassigned W60 windows, then diagnose FIRST at fixed B."""
from collections import Counter, defaultdict
import csv
import gzip
import json
from math import comb
import os
from pathlib import Path
import sys

import numpy as np

import core
from inner1 import center, load, save, sha, tally


def decide(a, b):
    return dict(vlm=int(b == "D" and a != "D"), strict=int(b == "D" and a == "S"),
                only_b=int(b == "D"))


def candidates(box, queue, d):
    l, r, p = box
    fixed = center(l, r, p, min(5, r-l))
    pair = []
    for j in queue:
        grid = [x for x in range(j*60, j*60+60, 5)
                if l <= x and x+5 <= r and (x+5 <= fixed[0] or x >= fixed[1])]
        if grid:
            x = max(grid, key=lambda x: d[x:x+5].max())
            pair.append((j, x, float(d[x:x+5].max())))
            if len(pair) == 2:
                break
    return fixed, pair


def preassign(root, base, q1):
    assert sha(Path(core.__file__).read_bytes()) == "06ec46b964b2eb124c05430b082279b03b2b573d18534773cc839561f85cf955"
    sample = load(root/"real3-v1/selection.json", "008e38ba9e049e83ddb4006c1fdae85edaac9290d2dafa3c069cba5b59e70019")
    sealed = load(root/"public/pred_seal.json", "688201e1e080cc9f9b2168a89241ce982dee95428bf09298b85a9cf670e2bfda")
    scores = load(base/"out/pred_seal.json", "447127dea5180f1942bb14d5b16a4e731c0d6d5169d9fe3a5a2355cabfa0955a")
    queue = {t["key"]: {} for t in sample}
    path = q1/"queue.jsonl"
    assert sha(path.read_bytes()) == "d35253087725d66c995684486dcc55c69e5a126213c9d01a0ba18f75fd61fbe3"
    with path.open() as f:
        for q in map(json.loads, f):
            k = q["key"]
            if k in queue and q["W"] == 60 and q["views"]:
                assert q["j"] not in queue[k] and len(q["views"]) == 2
                queue[k][q["j"]] = q["views"]

    plan = {}
    sizes = Counter()
    for k in queue:
        path = base/"private"/(k+".npz")
        assert sha(path.read_bytes()) == scores["files"][k]
        with np.load(path) as f:
            d = f["M2_NONE"]
        path = root/"private"/(k+".json.gz")
        assert sha(path.read_bytes()) == sealed["files"][k]
        with gzip.open(path) as f:
            orig, = [r for r in json.load(f)["records"] if r["smooth"] == "Bi" and r["alpha"] == "0.1"]
        raw = np.ascontiguousarray(d, dtype="<f8")
        assert sha(f"{raw.shape}|{raw.dtype.str}|".encode()+raw.tobytes()) == orig["hashes"]["d_hash"]
        plan[k] = [(p["b"], *candidates(p["b"], queue[k], d)) for p in orig["parents"]]
        sizes.update(len(pair) for _, _, pair in plan[k])
    assert sizes == {0: 53, 1: 54, 2: 172}
    assert sha(json.dumps(plan, sort_keys=True).encode()) == "a177b65aeab55fc750e0b5c9d6f472090eebed3272ac71a9021ef2c16f04e83a"
    return sample, plan, queue


def compare_pair(plan, queue, q1):
    bodies = {v["body"] for k in plan for _, _, pair in plan[k] if len(pair) == 2
              for j, _, _ in pair for v in queue[k][j]}
    path = q1/"answers.jsonl"
    assert sha(path.read_bytes()) == "a332fc3808a666036a8eb0604c1f5b35239c9ba7bde53cee69e6c642d170be37"
    answers, tokens = {}, {}
    with path.open() as f:
        for rec in map(json.loads, f):
            h = rec["body"]
            if h in bodies:
                assert h not in answers and (rec["http"], rec["finish"], rec["attempts"]) == (200, "stop", 1)
                answers[h] = rec["answer"]
                tokens[h] = rec["prompt_tokens"] + rec["completion_tokens"]
    assert answers.keys() == bodies
    use = defaultdict(set)
    decisions = defaultdict(list)
    counts = Counter()
    for k, parents in plan.items():
        for (l, r, p), fixed, pair in parents:
            arms = {name: [fixed] for name in ("vit", "second", "high", "away", "vlm",
                                               "only_b", "strict", "both", "p0")}
            if len(pair) == 2:
                (i, x, u), (j, z, v) = pair
                left, right = queue[k][i], queue[k][j]
                a, b = (core.row_reading(views, answers) for views in (left, right))
                assert {a, b} <= {"D", "S", "mixed", "unknown", "ref_odd"}
                counts["votes_"+a+"_"+b] += 1
                use["only_b"].update(view["body"] for view in right)
                use["lazy"].update(view["body"] for view in (right+left if b == "D" else right))
                choices = dict(vit=0, second=1, high=int(v > u or (v == u and j < i)),
                               away=int(i == p//60), **decide(a, b))
                for name, idx in choices.items():
                    start = (x, z)[idx]
                    arms[name].append((start, start+5))
                    counts[name+"_changes"] += idx
                arms["both"].extend([(x, x+5), (z, z+5)])
            decisions[k].append(((l, r), arms))
    use["pair"] = bodies
    for name, subset in use.items():
        counts[name+"_requests"] = len(subset)
        counts[name+"_tokens"] = sum(tokens[h] for h in subset)
    assert sha(json.dumps(decisions, sort_keys=True).encode()) == "cf7c42e19026c109098fcad096bee064d174bfccdf82b9d170b7aae6ce256d6e"
    half = prioritize(plan, queue, answers, tokens)
    return (decisions, counts), half


def inclusion(n, m):
    """Chance of hitting at least one of m qualifying boxes when drawing ceil(n/2)."""
    k = (n+1)//2
    return 1-comb(n-m, k)/comb(n, k)


def prioritize(plan, queue, answers, tokens):
    decisions = defaultdict(list)
    counts = Counter()
    needed = set()
    for k, parents in plan.items():
        order = {j: i for i, j in enumerate(queue[k])}
        keys = {}
        for i, ((l, r, p), fixed, pair) in enumerate(parents):
            if len(pair) < 2:
                continue
            j, x, height = pair[1]
            views = queue[k][j]
            positive = core.row_reading(views, answers) == "D"
            keys[i] = dict(vit=(-height, x), vlm=(not positive, -height, x),
                           away=(j == p//60, -height, x), ordered=(order[j], x))
        n = len(keys)
        budget = (n+1)//2
        selected = {name: set(sorted(keys, key=lambda i: keys[i][name])[:budget])
                    for name in ("vit", "vlm", "away", "ordered")}
        counts.update(slots=budget, active_files=int(n > 0), eligible_files=int(n > 1),
                      switched_files=int(selected["vit"] != selected["vlm"]),
                      switched_boxes=len(selected["vlm"]-selected["vit"]))
        for i, ((l, r, p), fixed, pair) in enumerate(parents):
            arms = {name: [fixed] for name in (*selected, "p0", "pool")}
            if i in keys:
                j, x, _ = pair[1]
                if n > 1:
                    needed.update(v["body"] for v in queue[k][j])
                arms["pool"].append((x, x+5))
                for name, ids in selected.items():
                    if i in ids:
                        arms[name].append((x, x+5))
            decisions[k].append(((l, r), arms))
    counts.update(requests=len(needed), tokens=sum(tokens[h] for h in needed))
    print("HALF", sha(json.dumps(decisions, sort_keys=True).encode()))
    return decisions, counts


def first_grid(votes):
    letters = list("ABCDEFGHIJKL")
    if len(votes) == 2 and votes[0] == votes[1] and votes[0] in letters:
        return 5*letters.index(votes[0])
    return None


def fixed_b(plan, queue, q1):
    targets = {(k, pair[1][0]) for k in plan for _, _, pair in plan[k] if len(pair) == 2}
    counts = Counter(targets=len(targets))
    pins = {
        "q1": (None, "a332fc3808a666036a8eb0604c1f5b35239c9ba7bde53cee69e6c642d170be37"),
        "retry": ("9704e78edf0d356ca3d9c462a4fc42b8ab2b7ede4cdde2f0ce93370076742db9",
                  "d9b9f91159abfd91466c4a0bb97cb177e81b1d1107ace089133a90493289df2c"),
        "center": ("05226781a112f13de2220bea849b323b2abcfa613d26b5e920615348ba53f67d",
                   "942c9f6186efffedd6adada34d889d55ca61ee59d5c0a15354820ae80a575c7e"),
        "first": ("16f052048dd30277ab907d8f3b0823b1cbda17aea8744cdac47270076eb85e40",
                  "1659c90c9d1d0fcfeded62f9eb613b9f0b0dbae4b991dc1f971f7c0eef94f204"),
    }
    offsets = {}
    for stage, (qp, ap) in pins.items():
        path = q1.parent/stage
        if stage == "q1":
            views = {(k, j): queue[k][j] for k, j in targets}
        else:
            assert sha((path/"queue.jsonl").read_bytes()) == qp
            with (path/"queue.jsonl").open() as f:
                views = {(r["key"], r["j"]): r["views"] for r in map(json.loads, f)
                         if r["W"] == 60 and (r["key"], r["j"]) in targets}
        bodies = {v["body"] for vs in views.values() for v in vs}
        assert sha((path/"answers.jsonl").read_bytes()) == ap
        replies = {}
        with (path/"answers.jsonl").open() as f:
            for r in map(json.loads, f):
                if r["body"] in bodies:
                    assert (r["http"], r["finish"], r["attempts"]) == (200, "stop", 1)
                    assert r["body"] not in replies
                    replies[r["body"]] = r["answer"]
                    counts[stage+"_tokens"] += r["prompt_tokens"] + r["completion_tokens"]
        assert replies.keys() == bodies
        counts[stage+"_requests"] = len(bodies)
        if stage == "first":
            offsets = {kj: first_grid([replies[v["body"]] for v in vs])
                       for kj, vs in views.items() if vs}

    decisions = defaultdict(list)
    for k, parents in plan.items():
        for (l, r, p), fixed, pair in parents:
            arms = {name: [fixed] for name in ("vit", "vlm", "far", "p0")}
            if len(pair) == 2:
                j, best, _ = pair[1]
                legal = [x for x in range(j*60, (j+1)*60, 5)
                         if l <= x and x+5 <= r and (x+5 <= fixed[0] or x >= fixed[1])]
                assert best in legal
                far = max(legal, key=lambda x: abs(x+2-p))
                offset = offsets.get((k, j))
                pick = j*60+offset if offset is not None else None
                if (k, j) not in offsets:
                    counts["absent"] += 1
                elif pick is None:
                    counts["unresolved"] += 1
                elif pick not in legal:
                    counts["illegal"] += 1
                else:
                    counts["same" if pick == best else "changed"] += 1
                for name, x in dict(vit=best, far=far, vlm=pick if pick in legal else best).items():
                    arms[name].append((x, x+5))
            decisions[k].append(((l, r), arms))
    assert sum(counts[k] for k in ("absent", "unresolved", "illegal", "same", "changed")) == 172
    print("FIXED B", sha(json.dumps(decisions, sort_keys=True).encode()))
    return decisions, counts


def score(sample, decisions, counts, base, truth, controls):
    table = base/"out/roster.csv"
    assert sha(table.read_bytes()) == "079af8f9d3cc85c5c96bbc619d41dc083a1f84cea5392f69a20a0e5fea13cd58"
    with table.open() as f:
        labels = {r["key"]: r["label_sha256"] for r in csv.DictReader(f)}
    totals, sources = defaultdict(Counter), Counter()
    for t in sample:
        k = t["key"]
        y = np.load(truth/(k+".npy")).astype(np.int8)
        assert sha(y.tobytes()) == labels[k]
        rows = decisions[k]
        c = tally(y, rows)
        if "ordered" in controls:
            pool = [arms["pool"][1] for _, arms in rows if len(arms["pool"]) == 2]
            c["random_normal"] = c["p0_normal"]
            if pool:
                c["random_normal"] += inclusion(len(pool), 1)*(c["pool_normal"]-c["p0_normal"])
        for name in controls:
            assert c[name+"_samples"] == c["vit_samples"]
        events = np.flatnonzero(np.diff(np.r_[0, y, 0])).reshape(-1, 2)
        for a, b in events:
            found = {name for _, arms in rows for name, spans in arms.items()
                     if any(l < b and r > a for l, r in spans)}
            if "second" in controls:
                assert not found or "both" in found
            tag = "single" if b-a == 1 else "short" if b-a <= 60 else "long"
            if "ordered" in controls:
                m = sum(l < b and r > a for l, r in pool)
                c["random_"+tag] += 1 if "p0" in found else inclusion(len(pool), m)
            for name in ("vit", *controls):
                c[name+"_gained_"+tag] += int("vlm" in found and name not in found)
                c[name+"_lost_"+tag] += int("vlm" not in found and name in found)
        for tag in ("single", "short", "long"):
            assert c["vit_gained_"+tag] == c["gain_"+tag] and c["vit_lost_"+tag] == c["loss_"+tag]
        sources[t["source"]] += c["net"]
        totals["all"].update(c)
        if t["domain"] not in ("Finance", "Environment"):
            totals["other"].update(c)
    assert totals["all"]["vit_samples"] == 1393+counts.get("slots", 172)*5
    totals["counts"] = counts
    totals["source_deltas"] = sorted(sources.values())
    return totals


if __name__ == "__main__":
    assert __debug__ and os.nice(0) == 19 and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    os.umask(0o077)
    root, base, truth, q1 = map(Path, sys.argv[1:])
    sample, plan, queue = preassign(root, base, q1)
    paired, half = compare_pair(plan, queue, q1)
    fixed = fixed_b(plan, queue, q1)
    result = score(sample, *paired, base, truth, ("second", "high", "away", "only_b", "strict"))
    follow = score(sample, *fixed, base, truth, ("far",))
    reduced = score(sample, *half, base, truth, ("ordered", "away"))
    for group in ("all", "other"):
        for field in ("single", "short", "long", "normal", "parents", "samples"):
            assert result[group]["second_"+field] == follow[group]["vit_"+field]
            assert result[group]["second_"+field] == reduced[group]["pool_"+field]
    print("RESULT", save("pair1.json", result))
    print("FOLLOW", save("fixed_b.json", follow))
    print("REDUCED", save("half.json", reduced))
    print(result["counts"], result["source_deltas"])
    for group in ("all", "other"):
        c = result[group]
        print(group, c["files"], c["wins"], c["losses"])
        for arm in ("p0", "vit", "second", "high", "away", "only_b", "strict", "vlm", "both"):
            print(arm, *[c[arm+"_"+s] for s in ("single", "short", "long", "normal", "parents", "samples")],
                  *[c[arm+"_"+op+"_"+s] for op in ("gained", "lost") for s in ("single", "short", "long")])
    for study in (follow, reduced):
        print(study["counts"], study["source_deltas"])
        for group in ("all", "other"):
            print(group, dict(study[group]))
