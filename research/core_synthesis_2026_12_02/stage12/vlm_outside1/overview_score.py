"""Score sealed global region choices separately from C's five-point decisions."""
from collections import Counter, defaultdict
from math import comb
from pathlib import Path
import json
import os
import sys
import time

import numpy as np

from overview import MODEL, ZONES, load, save, select, sha


INPUTS = "96efc6179c935efaf45f7342a70ca9bd6f8165064f30ebb8438127a80c115f9f"
JOBS = ("6711957f4456a17d73b68c91995284b72fe9067f8b3f36b1b63d59fd3f70c664",
        "1f4ad3bf711680ca35a3eed3e2d994267a8473f6292b85b4e0dade6fef796613")


def regions(answer, single, boxed, n):
    picks = [answer[k] for k in ("first", "second", "third") if answer[k] != "NONE"]
    assert all(v in list(ZONES) for v in picks)
    chosen = {ZONES.index(v) for v in picks}
    correct = {x*20//n for x in single}
    outside = {x*20//n for x in single if not boxed[x]}
    k, m = len(chosen), len(correct)
    return Counter(files=1, selected=k, repeated=len(picks)-k, abstain=int(not k),
                   target_zones=m, correct=len(chosen & correct), wrong=len(chosen-correct),
                   hit=int(bool(chosen & correct)), outside_hit=int(bool(chosen & outside)),
                   outside_zones=len(chosen & outside), outside_available=len(outside),
                   outside_chance=k*len(outside)/20, chance_zones=k*m/20,
                   chance_files=1-comb(20-m, k)/comb(20, k))


def zoom(answer, points, single, y):
    c = Counter()
    for i, p in enumerate(points, 1):
        result = answer[f"zoom{i}"]
        assert result in [*"12345", "MULTIPLE", "NONE"]
        target = single.intersection(range(p-2, p+3))
        exact = result in list("12345")
        x = p-3+int(result) if exact else None
        c.update(views=1, available=len(target), eligible=int(bool(target)),
                 exact_calls=int(exact), exact_hits=int(x in target),
                 exact_normal=int(exact and not y[x]), other_event=int(exact and y[x] and x not in target),
                 center_hits=int(p in target), multiple_calls=int(result == "MULTIPLE"),
                 multiple_hits=int(result == "MULTIPLE" and len(target) > 1),
                 none=int(result == "NONE"), any_call_hit=int(result != "NONE" and bool(target)),
                 false_call=int(result != "NONE" and not target))
    return c


def verify(pin):
    pred = load("pred.json", pin)
    assert pred["inputs"] == INPUTS
    meta = load("inputs.json", INPUTS)
    assert meta["code"] == sha(Path("overview.py").read_bytes())
    answers, ids, starts = {}, set(), []
    cost = defaultdict(Counter)
    for q, rec in zip(meta["queue"], pred["rows"], strict=True):
        assert all(q[k] == rec[k] for k in q)
        receipt = load(Path("receipts")/q["body"], rec["receipt"])
        body = load(Path("requests")/q["body"], q["body"])
        res = receipt["result"]
        assert receipt["start"] <= receipt["end"] <= pred["end"] and res["model"] == MODEL
        starts.append(receipt["start"])
        ids.add(res["id"])
        ch, = res["choices"]
        assert ch["finish_reason"] == "stop"
        a = json.loads(ch["message"]["content"])
        fields = body["response_format"]["json_schema"]["schema"]["properties"]
        assert a.keys() == fields.keys() and all(a[k] in fields[k]["enum"] for k in a)
        answers[q["key"], q["arm"]] = a
        cost[q["arm"]].update({k: res["usage"][k] for k in ("prompt_tokens", "completion_tokens")})
    assert len(ids) == len(answers) == len(pred["rows"]) == 27
    assert set(answers) == {(k, arm) for k in meta["cases"] for arm in "ABC"}
    return meta["cases"], answers, cost, round(pred["end"]-min(starts), 1)


def score(pin, data):
    cases, answers, cost, seconds = verify(pin)
    assert cases.keys() == {r["key"] for r in select(data/"list.csv")}
    save("scoring.json", dict(predictions=pin, at=time.time(), code=sha(Path(__file__).read_bytes())))
    jobs = {}
    for i, h in enumerate(JOBS):
        jobs.update(load(data/"cpu"/f"job{i}.json", h)["jobs"])
    totals = defaultdict(lambda: defaultdict(Counter))
    for k, case in cases.items():
        with np.load(data/"truth"/(k+".npz")) as f:
            y = f["y"].astype(np.int8)
        assert sha(y.tobytes()) == jobs[k]["label"] and len(y) == case["n"]
        starts, ends = np.flatnonzero(np.diff(np.r_[0, y, 0])).reshape(-1, 2).T
        single = set(starts[ends-starts == 1].tolist())
        group = "control" if not single else "sparse" if len(single) <= 5 else "dense"
        boxed = np.zeros(len(y), bool)
        for l, r in case["boxes"]:
            boxed[l:r] = True
        for part in ("all", group):
            totals[part]["base"].update(single=len(single), outside=sum(int(not boxed[p]) for p in single))
            for arm in "ABC":
                totals[part][arm].update(regions(answers[k, arm], single, boxed, len(y)))
            totals[part]["zoom"].update(zoom(answers[k, "C"], case["points"], single, y))
    assert all(totals[g]["A"]["files"] == 3 for g in ("control", "sparse", "dense"))
    report = dict(totals=totals, tokens=cost, seconds=seconds)
    print("RESULT", save("result.json", report), seconds, dict(cost))
    for part, stats in totals.items():
        print(part, dict(stats["base"]), dict(stats["zoom"]))
        for arm in "ABC":
            print(arm, *(round(stats[arm][k], 3) for k in (
                "selected", "correct", "hit", "wrong", "target_zones", "chance_zones", "chance_files",
                "outside_hit", "outside_zones", "outside_available", "outside_chance", "abstain", "repeated")))


if __name__ == "__main__":
    assert __debug__ and os.nice(0) == 19 and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    os.umask(0o077)
    score(sys.argv[1], Path(sys.argv[2]))
