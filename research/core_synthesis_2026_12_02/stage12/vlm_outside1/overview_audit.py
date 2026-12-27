"""Independent recount using singleton masks and equal-count M2 regions."""
from collections import Counter, defaultdict
import os
from pathlib import Path
import sys

import numpy as np

from overview import ZONES, load, save, sha
from overview_score import INPUTS, JOBS, verify


def baseline(outside, v4, v3):
    cases = load("inputs.json", INPUTS)["cases"]
    seal = load(outside/"seal.json", "5574c8d2b05190158a5de276bce4ab5ffe2bfb7ff11707b1765a199537d7b551")
    data = load(outside/"inputs.json", seal["input"])
    index = load(outside/"mapping.json", data["mapping"])
    maps = []
    for root, pin in ((v4, "ba66788e2be5a9b40c0c43b60abf764065791d93771d58d8dc5cd114719bf87f"),
                      (v3, "391f9371c8cfcfd38c5b2401d558d93451256ceaecc730328a6ccfacb915c2ed")):
        meta = load(root/"out/REAL_input.json", pin)
        maps.append(load(root/"private/REAL/mapping.json", meta["mapping"]))
    ids = {maps[1][maps[0][k]]: i for i, (panel, k) in index.items() if panel == "REAL"}
    ranks = {}
    for k, case in cases.items():
        i = ids[k]
        path = outside/"blind"/(i+".npz")
        assert sha(path.read_bytes()) == data["files"][i]
        with np.load(path) as f:
            d = f["d"]
        assert len(d) == case["n"]
        starts = (np.arange(20)*len(d)+19)//20
        ranks[k] = np.argsort(-np.maximum.reduceat(d, starts), kind="stable").tolist()
    return ranks


def audit(pin, result_pin, data):
    cases, answers, _, _ = verify(pin)
    reported = load("result.json", result_pin)["totals"]
    ranks = load("m2rank.json", "e47ff7af936dc3eca0498f0fb046c7dc7e760f1fd26c327cd80ad18d3588246c")
    jobs = {}
    for i, h in enumerate(JOBS):
        jobs.update(load(data/"cpu"/f"job{i}.json", h)["jobs"])
    rows = defaultdict(lambda: defaultdict(Counter))
    for k, case in cases.items():
        with np.load(data/"truth"/(k+".npz")) as f:
            y = f["y"].astype(np.int8)
        assert sha(y.tobytes()) == jobs[k]["label"]
        padded = np.pad(y, 1)
        single = (y == 1) & (padded[:-2] == 0) & (padded[2:] == 0)
        group = {"YAHOO": "sparse", "Stock": "dense", "TAO": "dense"}.get(case["source"], "control")
        assert (group == "control") == (not single.any())
        unboxed = single.copy()
        for a, b in case["boxes"]:
            unboxed[a:b] = False
        bounds = [(j*len(y)+19)//20 for j in range(21)]

        def targets(mask):
            return {j for j in range(20) if mask[bounds[j]:bounds[j+1]].any()}

        truth, outside = targets(single), targets(unboxed)
        for arm in "ABC":
            answer = answers[k, arm]
            picks = {ZONES.index(answer[j]) for j in ("first", "second", "third") if answer[j] != "NONE"}
            ref = set(ranks[k][:len(picks)])
            for category in (group, "all"):
                rows[category][arm].update(correct=len(picks & truth), selected=len(picks),
                    hit=int(bool(picks & truth)), outside_zones=len(picks & outside),
                    target_zones=len(truth), m2_correct=len(ref & truth), m2_files=int(bool(ref & truth)),
                    m2_outside=len(ref & outside))
        for i, p in enumerate(case["points"], 1):
            r = answers[k, "C"][f"zoom{i}"]
            marked = single[p-2:p+3]
            exact = r.isdigit() and marked[int(r)-1]
            for category in (group, "all"):
                rows[category]["zoom"].update(eligible=int(marked.any()), available=int(marked.sum()),
                    exact_hits=int(exact), exact_calls=int(r.isdigit()), center_hits=int(marked[2]),
                    false_call=int(not marked.any() and r != "NONE"))
    for category, arms in rows.items():
        for arm, counts in arms.items():
            for key, count in counts.items():
                if not key.startswith("m2_"):
                    assert count == reported[category][arm][key]
        print(category, {arm: [v["m2_correct"], v["m2_files"], v["m2_outside"]]
                         for arm, v in arms.items() if arm != "zoom"})
    print("AUDIT", save("audit.json", rows))


if __name__ == "__main__":
    assert __debug__ and os.nice(0) == 19 and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    os.umask(0o077)
    if sys.argv[1] == "baseline":
        ranks = baseline(*map(Path, sys.argv[2:]))
        if Path("m2rank.json").exists():
            assert ranks == load("m2rank.json", "e47ff7af936dc3eca0498f0fb046c7dc7e760f1fd26c327cd80ad18d3588246c")
            print("M2 ranks verified")
        else:
            print(save("m2rank.json", ranks))
    else:
        audit(sys.argv[1], sys.argv[2], Path(sys.argv[3]))
