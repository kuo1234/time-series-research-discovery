"""Recount against the literal prompt coordinates and raw answers, using set overlap."""
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import re
import sys

import numpy as np

from overview_d_score import INPUTS, JOBS, REQUESTS, load, save, sha


def audit(pin, result, previous, data):
    cases = load(previous/"inputs.json", INPUTS)["cases"]
    expected = load("result.json", result)["totals"]
    pred = load("pred.json", pin)
    assert pred["inputs"] == REQUESTS
    jobs = {k: v for i, h in enumerate(JOBS)
            for k, v in load(data/"cpu"/f"job{i}.json", h)["jobs"].items()}
    totals = defaultdict(Counter)
    for row in pred["rows"]:
        key = row["key"]
        req = load(Path("requests")/row["body"], row["body"])
        prompt = req["messages"][0]["content"][0]["text"]
        before = json.loads(prompt.splitlines()[-1].split(": ", 1)[1])
        assert [[a, b+1] for a, b in before] == cases[key]["boxes"]
        res = load(Path("receipts")/row["body"], row["receipt"])["result"]
        text = res["choices"][0]["message"]["content"]
        after = json.JSONDecoder().raw_decode(text, text.index("{"))[0]["interval_index"]
        with np.load(data/"truth"/(key+".npz")) as f:
            y = f["y"].astype("i1").tobytes()
        assert sha(y) == jobs[key]["label"]
        events = [set(range(*m.span())) for m in re.finditer(b"\x01+", y)]
        truth = set().union(*events)
        group = {"YAHOO": "sparse", "Stock": "dense", "TAO": "dense"}.get(cases[key]["source"], "control")
        c = Counter()
        masks = {}
        for arm, pairs in (("M2", before), ("D", after)):
            spans = [set(range(a, b+1)) for a, b in pairs]
            masks[arm] = set().union(*spans)
            c[arm+"_normal"] = len(masks[arm]-truth)
            c[arm+"_false"] = sum(not (s & truth) for s in spans)
            c[arm+"_exact_hit"] = sum(len(e) == 1 and e in spans for e in events)
        for e in events:
            name = "single" if len(e) == 1 else "long" if len(e) > 60 else "short"
            a, b = (bool(e & masks[t]) for t in ("M2", "D"))
            c["M2_"+name] += a
            c["D_"+name] += b
            c["gain_"+name] += b and not a
            c["lost_"+name] += a and not b
        for part in (group, "all"):
            totals[part].update(c)
    assert totals.keys() == expected.keys()
    for g, counts in totals.items():
        assert all(v == expected[g][k] for k, v in counts.items())
    print("AUDIT", sum(map(len, totals.values())), save("audit.json", totals))


if __name__ == "__main__":
    assert __debug__ and os.nice(0) == 19 and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    os.umask(0o077)
    audit(sys.argv[1], sys.argv[2], *map(Path, sys.argv[3:]))
