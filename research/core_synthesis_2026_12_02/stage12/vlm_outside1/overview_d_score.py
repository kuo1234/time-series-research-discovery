"""Compare all returned intervals to the original proposals, counting each event once."""
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

from overview_d import INPUTS, MODEL, PROMPT_SHA, inclusive, load, save, sha
from overview_score import JOBS

REQUESTS = "09a7fc16b04cd79cdeab262571d3f989ea1248bf3456470e29173a35ac22bb69"


def compare(y, before, after):
    events = np.flatnonzero(np.diff(np.r_[0, y, 0])).reshape(-1, 2)
    groups = {"single": set(), "short": set(), "long": set()}
    for l, r in events.tolist():
        groups["single" if r-l == 1 else "short" if r-l <= 60 else "long"].add((l, r))
    out = Counter(files=1)
    old = set(map(tuple, before))
    new = set(map(tuple, after))
    out.update(same=len(old & new), dropped=len(old-new), changed_or_new=len(new-old),
               unchanged_files=int(old == new), duplicate=len(after)-len(new))
    masks = {}
    for arm, pairs in (("M2", before), ("D", after)):
        mask = np.zeros(len(y), bool)
        exact = set()
        for l, r in pairs:
            assert type(l) == type(r) == int and 0 <= l <= r < len(y)
            mask[l:r+1] = True
            if l == r:
                exact.add((l, r+1))
            out[arm+"_false"] += int(not y[l:r+1].any())
        masks[arm] = mask
        out[arm+"_boxes"] = len(pairs)
        out[arm+"_normal"] = int((mask & (y == 0)).sum())
        out[arm+"_points"] = int(mask.sum())
        out[arm+"_exact"] = len(exact)
        out[arm+"_exact_hit"] = len(exact & groups["single"])
        out[arm+"_false_files"] = int(out[arm+"_false"] > 0)
    for name, truths in groups.items():
        out[name] = len(truths)
        hits = {arm: {(l, r) for l, r in truths if m[l:r].any()} for arm, m in masks.items()}
        for arm, found in hits.items():
            out[arm+"_"+name] = len(found)
            out[arm+"_"+name+"_files"] = int(bool(found))
        out["gain_"+name] = len(hits["D"] - hits["M2"])
        out["lost_"+name] = len(hits["M2"] - hits["D"])
    return out


def verify(pin, cases):
    pred = load("pred.json", pin)
    assert pred["inputs"] == REQUESTS
    meta = load("inputs.json", REQUESTS)
    assert meta["parent"] == INPUTS and meta["prompt"] == PROMPT_SHA
    assert meta["code"] == sha(Path("overview_d.py").read_bytes())
    ids, starts, answers, usage = set(), [], {}, Counter()
    for q, r in zip(meta["queue"], pred["rows"], strict=True):
        assert all(q[k] == r[k] for k in q)
        load(Path("requests")/q["body"], q["body"])
        rec = load(Path("receipts")/q["body"], r["receipt"])
        assert rec["start"] <= rec["end"] <= pred["end"]
        starts.append(rec["start"])
        res = rec["result"]
        ids.add(res["id"])
        ch, = res["choices"]
        assert res["model"] == MODEL and ch["finish_reason"] == "stop"
        text = ch["message"]["content"]
        obj = json.loads(text[text.index("{"):text.rindex("}")+1])
        pairs = obj["interval_index"]
        assert isinstance(pairs, list) and len(obj["confidence"]) == len(pairs)
        assert all(x in (1, 2, 3) for x in obj["confidence"])
        answers[q["key"]] = pairs
        usage.update({k: res["usage"][k] for k in ("prompt_tokens", "completion_tokens")})
    assert len(ids) == len(pred["rows"]) == 9 and cases.keys() == answers.keys()
    return answers, usage, round(pred["end"]-min(starts), 1)


def score(pin, previous, data):
    cases = load(previous/"inputs.json", INPUTS)["cases"]
    answers, tokens, seconds = verify(pin, cases)
    save("scoring.json", dict(predictions=pin, at=time.time(), code=sha(Path(__file__).read_bytes())))
    jobs = {}
    for i, h in enumerate(JOBS):
        jobs.update(load(data/"cpu"/f"job{i}.json", h)["jobs"])
    totals = defaultdict(Counter)
    for k, c in cases.items():
        with np.load(data/"truth"/(k+".npz")) as f:
            y = f["y"].astype(np.int8)
        assert len(y) == c["n"] and sha(y.tobytes()) == jobs[k]["label"]
        counts = compare(y, inclusive(c["boxes"], len(y)), answers[k])
        group = "control" if not counts["single"] else "sparse" if counts["single"] <= 5 else "dense"
        totals[group].update(counts)
        totals["all"].update(counts)
    assert [totals[g]["single"] for g in ("control", "sparse", "dense")] == [0, 5, 3029]
    assert totals["all"]["M2_boxes"] == 43 and totals["all"]["M2_single"] == 307
    print("RESULT", save("result.json", dict(totals=totals, tokens=tokens, seconds=seconds)), tokens, seconds)
    for g, t in totals.items():
        print(g, "unchanged/dropped/new/files/duplicates", *[t[k] for k in
              ("same", "dropped", "changed_or_new", "unchanged_files", "duplicate")])
        for key in ("single", "short", "long"):
            print(key, t[key], t["M2_"+key], t["D_"+key], t["gain_"+key], t["lost_"+key])
        for arm in ("M2", "D"):
            print(arm, "boxes/false/normal/points/exact/hit", *[t[arm+"_"+k] for k in
                  ("boxes", "false", "normal", "points", "exact", "exact_hit")])


if __name__ == "__main__":
    assert __debug__ and os.nice(0) == 19 and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    os.umask(0o077)
    score(sys.argv[1], *map(Path, sys.argv[2:]))
