"""REL6 host helpers. Local model adapter and private renderer intentionally not imported."""
from hashlib import sha256
from itertools import product
from math import comb
from collections import Counter
import json

OPTIONS = {
    "A": ("X_ONLY", "Y_ONLY", "BOTH", "NEITHER", "UNSURE"),
    "B": ("EVENT", "NORMAL", "UNSURE"),
    "C": ("SAME", "DISTINCT", "X_ONLY", "Y_ONLY", "NEITHER", "UNSURE"),
    "Z": ("A", "B", "C", "D", "E", "BROAD", "NONE", "UNSURE"),
}


def require(ok, name):
    if not ok:
        raise ValueError(name)


def object_schema(props):
    return dict(type="object", properties=props, required=list(props), additionalProperties=False)


def fixed(task, rows=1, array=False):
    """T0/T1/real. Reuse A for A0 and Z for Z0. Historical array only on request."""
    require(task in OPTIONS and rows in (1, 2) and (task != "B" or rows == 1), "format")
    item = dict(type="string", enum=list(OPTIONS[task]))
    if array:
        return object_schema({"answers": dict(type="array", minItems=rows, maxItems=rows, items=item)})
    keys = ["answer"] if rows == 1 else ["row_1", "row_2"]
    return object_schema({k: item.copy() for k in keys})


def history():
    """Same kind/ids vocabulary as H. Decoder handles syntax. Validate semantics after generation."""
    return object_schema({"kind": dict(type="string", enum=["points", "none", "uncertain"]),
                          "ids": dict(type="array", minItems=0, maxItems=2,
                                      items=dict(type="integer", enum=list(range(61))))})


def parse(text, finish, fence=False):
    def unique(entries):
        require(len(dict(entries)) == len(entries), "duplicate key")
        return dict(entries)

    require(type(text) is str and finish == "stop", "failed response")
    if fence:
        for prefix in ("```json\n", "```\n"):
            if text.startswith(prefix) and text.endswith("\n```"):
                text = text[len(prefix):-4]
                break
    obj = json.loads(text, object_pairs_hook=unique)
    require(type(obj) is dict, "expected object")
    return obj


def restore_h(text, finish, start, reverse, fence=True):
    require(type(start) is int and start >= 0 and type(reverse) is bool, "axis")
    obj = parse(text, finish, fence)
    require(set(obj) == {"kind", "ids"}, "keys")
    kind, ids = obj["kind"], obj["ids"]
    require(type(ids) is list and all(type(x) is int and 0 <= x < 61 for x in ids), "ids")
    require((kind == "points" and 1 <= len(ids) <= 2 and len(set(ids)) == len(ids)) or
            (kind in ("none", "uncertain") and not ids), "inconsistent kind/ids")
    return kind, tuple(start+(60-i if reverse else i) for i in ids)


def read_fixed(text, finish, task, rows=1, array=False, fence=False):
    obj = parse(text, finish, fence)
    keys = fixed(task, rows, array)["required"]
    require(set(obj) == set(keys), "keys")
    answers = obj["answers"] if array else [obj[k] for k in keys]
    require(type(answers) is list and len(answers) == rows and
            all(v in OPTIONS[task] for v in answers), "options or count")
    return tuple(answers)


def by_slot(values, mapping):
    """Input mapping in DISPLAY order: (stable slot, displayed code -> original meaning).
    A/C map role names, Z maps A..E to absolute indices. Blank cells map to None.
    """
    require(len(values) == len(mapping) and len(values) in (1, 2), "rows")
    result = {}
    for answer, (slot, codes) in zip(values, mapping):
        require(slot not in result and answer in codes and codes[answer] is not None, "slot")
        result[slot] = codes[answer]
    return result


def consensus(front, reverse):
    require(front.keys() == reverse.keys(), "different slots")
    return {k: x if x == reverse[k] else None for k, x in front.items()}


def pair_counts(old, new):
    """Paired binary outcomes for unique base IDs. No row/view pseudoreplication."""
    require(old and old.keys() == new.keys() and all(
        type(x) is bool for d in (old, new) for x in d.values()), "paired keys")
    c = Counter((old[k], new[k]) for k in old)
    gain, loss = c[False, True], c[True, False]
    n = gain+loss
    p = min(1., (2*sum(comb(n, i) for i in range(min(gain, loss)+1)))/(2**n))
    return dict(n=len(old), gain=gain, loss=loss, both=c[True, True],
                neither=c[False, False], p=p)


def ticket(*args):
    return sha256(json.dumps(args, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()


def schedule():
    """Full factorial per task. Renderer generates the actual curves privately.
    Row tokens 0,1 always address the physical rows BEFORE orientation.
    """
    rows = []
    for task in ("A", "C"):
        for base in range(120):
            # 8 states of row-0 letter, letter parity, row-0 side, 15 replicates.
            block, k = divmod(base, 8)
            letter = (k >> 2) & 1
            same = bool(k & 2)
            side = k & 1
            other = side ^ (block & 1) ^ letter
            letters = ("XY"[letter], "XY"[letter if same else 1-letter])
            sides = ("LR"[side], "LR"[other])
            for reverse in (False, True):
                order = (1, 0) if reverse else (0, 1)
                for arm in ("R0","R1","R2","R3"):
                    for target in ([None] if arm == "R0" else order):
                        rid = ticket("REL6", task, base, reverse, arm, target)
                        rows.append(dict(rid=rid, task=task, base=base, reverse=reverse,
                                         arm=arm, physical_target=target, display_order=order,
                                         front_letters=letters, front_sides=sides))
    require(len(rows) == len({r["rid"] for r in rows}) == 3360, "T0 A/C roster")
    return sorted(rows, key=lambda row: row["rid"])


def historical_pairs(requests, *, h=True):
    """A schedule hash never substitutes for a full request/cache digest."""
    keys = tuple(requests)
    require(len(set(keys)) == len(keys) == 960 and all(type(k) is str and k for k in keys),
            "960 original directed keys")
    arms = ("OFF", "ON", "OFF_REPEAT") if h else ("OFF", "ON")
    return sorted((ticket("REL6", "H" if h else "T0", k, a), k, a)
                  for k, a in product(keys, arms))


def paired_bases(ledger, task, arm):
    """Ledger is an iterable of (request id, {physical_row: bool}) for ONE task/arm.
    Include failures as explicit False on every required row. No missing pairs.
    """
    expected = {r["rid"]: r for r in schedule() if r["task"] == task and r["arm"] == arm}
    require(expected, "task/arm")
    counts, hit = Counter(), Counter()
    for rid, outcomes in ledger:
        require(rid in expected, "missing, unexpected or duplicate receipt")
        r = expected.pop(rid)
        target = r["physical_target"]
        need = {0, 1} if target is None else {target}
        require(set(outcomes) == need and all(type(v) is bool for v in outcomes.values()), "rows")
        counts[r["base"]] += len(outcomes)
        hit[r["base"]] += sum(outcomes.values())
    require(not expected and len(counts) == 120 and set(counts.values()) == {4}, "incomplete")
    return {k: hit[k] == 4 for k in counts}


if __name__ == "__main__":
    print(json.dumps({"history": history(), "fixed": {k: fixed(k) for k in OPTIONS},
                      "schedule_sha256": ticket(schedule())}, sort_keys=True))
