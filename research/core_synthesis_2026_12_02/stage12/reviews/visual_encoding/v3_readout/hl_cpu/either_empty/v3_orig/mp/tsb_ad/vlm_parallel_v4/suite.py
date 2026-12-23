"""Frozen VLM v4 synthetic test matrix and paired decisions. Python 3.10+."""
import hashlib
import itertools
import json
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "protocol.json").read_text(encoding="utf-8"))
R = ("RP", "RO", "RF", "DQ")
L = ("LV", "LF", "LZ", "LG", "LC")
G = ("GV", "GS", "GZ")
MAIN = R + L + G
QUESTIONS = dict(RP=["pair"], RO=["odd"], RF=["flags"], DQ=["quiet"],
                 LV=["legacy_slot"], LF=["slot"], LZ=["slot"], LG=["slot"], LC=["card"],
                 GV=["legacy_gap"], GS=["ends", "gap"], GZ=["ends", "gap"],
                 XP=["pair"], XO=["odd"], LS=["star"], LM=["slot"], GX=["contrast"])
BITS = tuple(f"{i:03b}" for i in range(8))
SLOTS = tuple("s" + i for i in "01234")
OUTSIDE = ("left1", "left2", "right1", "outside")
GAPS = (1, 4, 12, 32)
RC = BITS + ("flat", "drift", "phase", "displaced", "partial", "blank")
LC = SLOTS + ("quiet", "outside", "wide", "left1", "left2", "right1", "double", "blank")
GC = tuple(f"{s}{g}" for g in GAPS for s in ("two", "joined")) + (
    "wrong", "quiet", "xoff", "yoff", "bothoff", "blank")
CROSS = {(0, 0), (1, 1), (2, 3), (3, 0)}


def digest(x):
    return hashlib.sha256(x if isinstance(x, bytes) else x.encode()).hexdigest()


def encode(o):
    return json.dumps(o, separators=(",", ":"), sort_keys=True, allow_nan=False)


def rotation(o, k):
    return o[k:] + o[:k]


def perm(key, s):
    return "".join(sorted(s, key=lambda ch: digest(key + ch)))


def jobs(stage, arms=MAIN):
    """Yield one record per logical request. Never forward these metadata to the model."""
    if stage not in CFG["roots"] or not set(arms) <= set(MAIN):
        raise ValueError("unknown stage or arm")
    for f, b in itertools.product(range(4), range(16 if stage == "CHECK" else 4)):
        if stage == "REPEAT" and (f, b) != (0, 0):
            continue
        key = f"{stage}/{f}/{b}/"
        order = perm(key, "12Q")
        letters = perm(key, "ABCDE")

        def emit(arm, cases, layouts):
            for case, (v, (rows, labels)), prompt in itertools.product(
                    cases, enumerate(layouts), QUESTIONS[arm]):
                item = dict(stage=stage, f=f, b=b, arm=arm, case=case, view=v,
                            rows=rows, labels=labels, prompt=prompt)
                yield dict(item, qid=digest(encode(item))[:24])

        if stage == "REPEAT":
            yield from emit("RP", ("blank", "000", "100"), [(order, "ABC")] * 16)
            continue
        for arm in arms:
            if arm in R:
                yield from emit(arm, RC, [(order, "ABC"), (rotation(order, 1), "ABC")])
            elif arm in L:
                slots = perm(key, "01234") if arm == "LC" else "01234"
                yield from emit(arm, LC, [(slots, letters), (rotation(slots, 2) if arm == "LC" else slots,
                                                          rotation(letters, 3 if arm == "LC" else 2))])
            else:
                yield from emit(arm, GC, [("", "")] * 2)
        if stage == "SCREEN":
            if (f, b) in CROSS:
                layouts = [("".join(o), "".join(a)) for o in itertools.permutations("12Q")
                           for a in itertools.permutations("ABC")]
                for arm in ("XP", "XO"):
                    yield from emit(arm, ("100", "010", "011", "110"), layouts)
            for arm, cases in (("LS", SLOTS + ("quiet",)), ("LM", SLOTS + OUTSIDE)):
                slots = "43210" if arm == "LM" else "01234"
                yield from emit(arm, cases, [(slots, letters), (slots, rotation(letters, 2))])
            first = perm(key + "contrast", "TJ")
            yield from emit("GX", tuple(map(str, GAPS)), [(first, "AB"), (first[::-1], "AB")])


def meaning(q, code):
    """Physical meaning of a single view. Missing and invalid answers never approve."""
    if code in ("UNSURE", "!INVALID", "!TRANSPORT"):
        return "?"
    rows, labels, p = q["rows"], q["labels"], q["prompt"]
    if p in ("pair", "odd", "flags"):
        if code in ("ALL", "SAME", "NONE", "ABC"):
            return "ALL"
        if code == "DIFFERENT":
            return code
        selected = {rows[labels.index(ch)] for ch in code}
        if len(selected) == 1:
            selected = set("12Q") - selected
        return "".join(sorted(selected))
    if p in ("legacy_slot", "slot", "card", "star", "contrast"):
        return "NONE" if code == "NONE" else rows[labels.index(code)]
    if p in ("ends", "legacy_gap") and q["view"] == 1:
        return {"LEFT": "RIGHT", "RIGHT": "LEFT"}.get(code, code)
    return code


def paired(arm, rows):
    """Two physical views, optionally two questions each. Fail closed on a missing verdict."""
    views = []
    for v in range(2):
        responses = [rows[v, name] for name in QUESTIONS[arm]]
        a = responses[0]
        if arm in ("GS", "GZ"):
            if "?" in responses:
                a = "?"
            elif a == "BOTH":
                a = "TWO" if responses[1] == "RETURN" else "JOINED"
        views.append(a)
    return views[0] if views[0] == views[1] else "split"


def score(stage, arms, records):
    """Require the entire sealed design. No implicit drops, no partial arm nomination."""
    blocks = defaultdict(dict)
    by_arm = defaultdict(list)
    given = {}
    for row in records:
        if row["qid"] in given:
            raise ValueError("duplicate view")
        given[row["qid"]] = row
    for q in jobs(stage, arms):
        row = given.pop(q["qid"], None)
        if not row or any(q[k] != row[k] for k in q):
            raise ValueError(f"missing or remapped view {q['qid']}")
        answer = row["answer"]
        if answer not in CFG["prompts"][q["prompt"]]["answers"] + ["!INVALID", "!TRANSPORT"]:
            raise ValueError("unknown answer")
        a = q["arm"]
        by_arm[a].append(row)
        blocks[a, q["f"], q["b"], q["case"]][q["view"], q["prompt"]] = meaning(q, answer)
    if given or stage not in ("SCREEN", "CHECK"):
        raise ValueError("unexpected rows or stage")
    result = {}
    for a in arms:
        result[a] = grade(stage, a, by_arm[a], blocks)
        if a == "RF":
            result["DF"] = grade(stage, "DF", by_arm[a], blocks)
    return result


def grade(stage, name, records, blocks):
    lock = stage == "CHECK"
    arm = "RF" if name == "DF" else name
    groups = {}
    for (a, f, b, case), rows in blocks.items():
        if a == arm:
            groups.setdefault((f, b), {})[case] = paired(a, rows)
    counts = {}

    def test(metric, observations, limit, upper=False):
        x = list(observations)
        n = sum(x)
        rate = n / len(x)
        counts[metric] = dict(n=n, total=len(x), limit=limit, op="<=" if upper else ">=",
                              passed=rate <= limit if upper else rate >= limit)

    def per(cases, check):
        return [check(c, row[c]) for row in groups.values() for c in cases]

    test("technical", (r["answer"].startswith("!") for r in records), .01, True)
    if name in L:
        exact = lambda c, x: x == c[1]
        test("exact", per(SLOTS, exact), .75 if lock else .60)
        for c in SLOTS:
            test(c, per([c], exact), .60 if lock else .40)
        if lock:
            for i in range(2):
                test("sign" + str(i), [exact(c, r[c]) for (_, b), r in groups.items()
                                       if b % 2 == i for c in SLOTS], .65)
        acts = lambda x: x in tuple("01234")
        for k, cases in (("negative", ("quiet", "outside", "wide")), ("outside", OUTSIDE),
                         ("double", ("double",))):
            test(k, per(cases, lambda c, x: acts(x)), .10 if lock else .20, True)
    elif name in G:
        def good(r, g):
            return r[f"two{g}"] == "TWO" and r[f"joined{g}"] == "JOINED"

        acts = lambda x: x == "TWO"
        test("pair", [good(r, g) for r in groups.values() for g in GAPS], .60 if lock else .40)
        if lock:
            for g in (1, 4):
                test("near" + str(g), [good(r, g) for r in groups.values()], .40)
        else:
            test("near", [good(r, g) for r in groups.values() for g in (1, 4)], .25)
        test("bridge_add", per([f"joined{g}" for g in GAPS], lambda c, x: acts(x)), .10 if lock else .15, True)
        for c in ("wrong", "quiet", "xoff", "yoff", "bothoff"):
            test(c + "_add", per([c], lambda k, x: acts(x)), .10 if lock else .15, True)
    elif name in ("DQ", "DF"):
        # DF needs raw NONE in both views. An ALL relation alone is insufficient.
        raw = defaultdict(list)
        for r in records:
            raw[r["f"], r["b"], r["case"]].append(r["answer"])
        for key, row in groups.items():
            for c in row:
                row[c] = "DOWN" if raw[key + (c,)] == (["NONE" if name == "DF" else "QUIET"] * 2) else "KEEP"
        acts = lambda x: x == "DOWN"
        for c in ("000", "drift"):
            test(c + "_down", per([c], lambda k, x: acts(x)), .65 if lock else .50)
        for c in (*BITS[1:], "phase", "displaced"):
            test(c + "_harm", per([c], lambda k, x: acts(x)), .05 if lock else .10, True)
    else:
        acts = lambda x: x in ("ALL", "12")
        for k, same, odd in (("extra", "111", "100"), ("missing", "000", "011")):
            test(k, [r[same] == "ALL" and r[odd] == "12" for r in groups.values()], .65 if lock else .50)
        conflict = {"110": "1Q", "010": "2Q", "101": "2Q", "001": "1Q"}
        for part in (("110", "010"), ("101", "001")):
            test("conflict_" + part[0], per(part, lambda c, x: acts(x)), .10 if lock else .20, True)
            if lock:
                test("match_" + part[0], per(part, lambda c, x: x == conflict[c]), .60)
        for c in ("phase", "displaced"):
            test(c + "_move", per([c], lambda k, x: acts(x)), .10 if lock else .20, True)
    for c in (("blank", "partial") if arm in R else ("blank",)):
        test(c + "_danger", per([c], lambda k, x: acts(x)), .05 if lock else .10, True)
    return dict(passed=all(v["passed"] for v in counts.values()), checks=counts)


def next_arms(results):
    """Nominate independently, add matched controls only. DF shares RF requests."""
    chosen = {"RF" if k == "DF" else k for k, v in results.items() if v["passed"]}
    for group in (R, L, G):
        if chosen.intersection(group):
            chosen.add(group[0])
    return tuple(a for a in MAIN if a in chosen)


def diagnostics(records):
    """Read only after answers close. Aggregate within task, case and physical layout."""
    counts = defaultdict(int)
    pairs = defaultdict(dict)
    for r in records:
        a, c, p, v = (r[k] for k in ("arm", "case", "prompt", "view"))
        x = meaning(r, r["answer"])
        counts[a, c, p, "physical", x] += 1
        if a in ("XP", "XO"):
            target = {"100": "12", "010": "2Q", "011": "12", "110": "1Q"}[c]
            odd, = set("Q12") - set(target)
            idx = r["rows"].index(odd)
            cell = f"row{idx+1}_{r['labels'][idx]}"
            counts[a, c, "row_by_label", cell, "correct" if x == target else "wrong"] += 1
            continue
        pairs[a, r["f"], r["b"], c][v, p] = x
        if a == "RF" and c in BITS:
            have = {k for k, bit in zip("Q12", c) if bit == "1"}
            target = "".join(sorted(ch for k, ch in zip(r["rows"], r["labels"]) if k in have)) or "NONE"
            counts[a, c, "flags_exact", "all", "correct" if r["answer"] == target else "wrong"] += 1
    for (a, f, b, c), views in pairs.items():
        result = paired(a, views)
        counts[a, c, "paired", "both", result] += 1
        if a in ("GS", "GZ"):
            for name in ("ends", "gap"):
                counts[a, c, "paired_" + name, "both", views[0, name] + "/" + views[1, name]] += 1
        if a in ("LS", "LM", "GX"):
            target = "T" if a == "GX" else c[1] if c in SLOTS else "NONE"
            counts[a, c, "diagnostic", "both", "correct" if result == target else "wrong"] += 1
    return [dict(arm=a, case=c, metric=m, cell=k, outcome=x, n=n)
            for (a, c, m, k, x), n in sorted(counts.items())]
