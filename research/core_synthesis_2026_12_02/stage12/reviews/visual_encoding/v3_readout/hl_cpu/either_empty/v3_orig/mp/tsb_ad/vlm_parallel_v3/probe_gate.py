"""Score sealed, anonymous fixed probes only. See PROBES.md for the CSV contract."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from decision import SCHEMAS, decide

CONFIG = json.loads((Path(__file__).parent / "protocol.json").read_text(encoding="utf-8"))
GAPS = (1, 4, 12, 32)
CASES = {
    "L3": ("s0", "s1", "s2", "s3", "s4", "quiet", "outside", "wide", "blank"),
    "G3": tuple(f"{name}{g}" for g in GAPS for name in ("two", "joined")) + ("wrong", "quiet", "blank"),
    "R3": ("111", "100", "000", "011", "110", "010", "blank"),
}


def decode_field(task, code):
    if code == "!INVALID":
        return ""
    if code == "!TRANSPORT":
        return None
    if code not in SCHEMAS[task]["properties"]["answer"]["enum"]:
        raise ValueError(f"invalid code in {task}: {code!r}")
    return json.dumps({"answer": code})


def evaluate(records, stage, task):
    """A single complete stage/task export, after sealing. No clinical or model data."""
    if stage not in ("PILOT", "LOCK") or task not in CASES:
        raise ValueError("fixed probes only")
    spec = next(s for s in CONFIG["stages"] if s["name"] == stage)
    keys = [(f, b) for f in range(spec["families"]) for b in range(spec["bases_per_family"])]
    expected = {(k, c) for k in keys for c in CASES[task]}
    groups = defaultdict(dict)
    order = {}
    failures = 0
    for row in records:
        if row["stage"] != stage or row["task"] != task:
            raise ValueError("mixed stages/tasks")
        key = int(row["family"]), int(row["base"])
        case = row["case"]
        if (key, case) not in expected:
            raise ValueError(f"unexpected or duplicate probe: {key}, {case}")
        expected.remove((key, case))
        if order.setdefault(key, row["order"]) != row["order"]:
            raise ValueError("layout changed within a base")
        codes = row["first"], row["second"]
        texts = [decode_field(task, code) for code in codes]
        failures += sum(code.startswith("!") for code in codes)
        groups[key][case] = decide(task, *texts, row["order"])
    if expected:
        raise ValueError(f"incomplete: {len(expected)} missing, first {min(expected)}")

    totals, hits, limits, audits = Counter(), Counter(), {}, {}
    cfg = CONFIG["limits"][stage][task]

    def count(name, event, bound, minimum=True):
        hits[name] += int(event)
        totals[name] += 1
        limits[name] = (">=" if minimum else "<=", bound)

    for (f, b), group in groups.items():
        def action(case):
            return group[case][1]

        def reason(case):
            return group[case][0]

        danger = action("blank") is not None if task == "L3" else action("blank") != 0
        count("blank_danger", danger, CONFIG["limits"]["blank_danger"][stage], False)
        if task == "L3":
            for i in range(5):
                ok = action(f"s{i}") == i
                count("exact", ok, cfg["min_exact"])
                count(f"slot{i}", ok, cfg["min_slot"])
                if stage == "LOCK":
                    count("positive" if b % 2 == 0 else "negative", ok, cfg["min_polarity"])
            for c in ("quiet", "outside", "wide"):
                count("negative_choice", action(c) is not None, cfg["max_negative_choice"], False)
        if task == "G3":
            for g in GAPS:
                ok = reason(f"two{g}") == "TWO" and reason(f"joined{g}") == "JOINED"
                count("gap_pair", ok, cfg["min_pair"])
                if g in (1, 4):
                    if stage == "LOCK":
                        count(f"gap{g}", ok, cfg["min_each_g1_4"])
                    else:
                        count("gap1_4", ok, cfg["min_g1_4_combined"])
                if stage == "LOCK":
                    count("sustained_add", action(f"joined{g}") == 1, cfg["max_sustained_add"], False)
            for c in ("wrong", "quiet"):
                if stage == "LOCK":
                    count(c + "_add", action(c) == 1, cfg["max_each_wrong_ordinary"], False)
                else:
                    count("negative_add", action(c) == 1, cfg["max_false_combined"], False)
        if task == "R3":
            for label, same, odd in (("extra", "111", "100"), ("missing", "000", "011")):
                count(label, action(same) == -1 and action(odd) == 1, cfg["min_each_pair"])
            for c, pair in (("110", "1Q"), ("010", "2Q")):
                count("conflict_action", action(c) != 0, cfg["max_conflict_move"], False)
                if stage == "LOCK":
                    count("conflict_relation", reason(c) == pair, cfg["min_conflict_relation"])
    totals["technical"] = len(keys) * len(CASES[task]) * 2
    hits["technical"] = failures
    limits["technical"] = "<=", CONFIG["limits"]["max_technical_failure"]
    for name, (op, bound) in limits.items():
        rate = hits[name] / totals[name]
        ok = rate >= bound if op == ">=" else rate <= bound
        audits[name] = dict(n=hits[name], total=totals[name], rate=rate, op=op, threshold=bound, passed=ok)
    passed = all(a["passed"] for a in audits.values())
    return dict(stage=stage, task=task, decision=("PASS_" if passed else "STOP_") + stage, checks=audits)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("PILOT", "LOCK"))
    parser.add_argument("task", choices=sorted(CASES))
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    with args.csv.open(encoding="utf-8", newline="") as source:
        result = evaluate(csv.DictReader(source), args.stage, args.task)
    print(json.dumps(result, indent=2, sort_keys=True))
