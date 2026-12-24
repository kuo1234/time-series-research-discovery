"""Audit the published VLM v3 PILOT. Standard library, no model or archive code."""
import argparse
import csv
import gzip
import hashlib
import io
import itertools
import json
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

PLAN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PLAN))
import probe_gate  # pinned repository reference, never imported from the ZIP

DIGEST = "a0933d81826b489b846c498f73650616fa1d8367781ee9c772a9e2f009ed9f6b"
TASKS = ("L3", "G3", "R3")
BASES = tuple(itertools.product("0123", repeat=2))
GAPS = (1, 4, 12, 32)


def sha(b):
    return hashlib.sha256(b if isinstance(b, bytes) else b.encode()).hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def unique(rows, *keys):
    out = {tuple(r[k] for k in keys): r for r in rows}
    assert len(out) == len(rows), keys
    return out


def table(data, name):
    b = data[name]
    if name.endswith(".gz"):
        b = gzip.decompress(b)
    return list(csv.DictReader(io.StringIO(b.decode())))


def package(path):
    raw = path.read_bytes()
    if sha(raw) != DIGEST:
        raise ValueError("not the published VLM v3 pilot ZIP")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        d = {n: z.read(n) for n in z.namelist()}
        assert len(d) == len(z.namelist()) == 79
    sums = d.pop("SHA256SUMS").decode().splitlines()
    assert len(sums) == len(d)
    assert set(sums) == {sha(b) + "  " + n for n, b in d.items()}
    freeze = json.loads(d["freeze.json"])
    manifest = table(d, "code/MANIFEST.csv")
    for m in manifest:
        path = m["file"]
        b = d[path]
        assert sha(b) == m["public_sha256"]
        b = b.replace(b"~V3~s", b"/").replace(b"~V3~d", b".")
        assert sha(b) == m["original_sha256"]
        key = path.removeprefix("code/")
        pinned = freeze["files"].get(key)
        assert (pinned == sha(b)) == (m["sealed_before_first_request"] == "1")
        if key == "DECISIONS.md":
            assert sha(b[:b.rindex(b"\n", 0, -1) + 1]) == pinned
    assert set(freeze["files"]) <= {m["file"].removeprefix("code/") for m in manifest}
    for name, digest in freeze["prompts"].items():
        assert digest == sha(d["prompts/" + name])
    for name in ("decision.py", "probe_gate.py", "protocol.json", *("prompts/" + f for f in freeze["prompts"])):
        assert (PLAN / name).read_bytes() == d["code/" + name]
        if name in d:
            assert d[name] == d["code/" + name]
    rec = {r["item"]: r["sha256"] for r in table(d, "receipts.csv")}
    sealed = json.loads(d["probes/PILOT_decision.json"])
    assert freeze["list_sha256"] == rec["code list"]
    assert sealed["queue"] == freeze["queues"]["PILOT"] == rec["queue:PILOT:SEAL.json"]
    assert sha(d["probes/PILOT_decision.json"]) == rec["truth opened and scored"]
    for t in TASKS:
        assert sealed["answers"][t] == rec[f"answers:PILOT:{t}.SEAL.json"]
    return d, freeze


def cache_key(q, freeze, schema):
    m, p, t = freeze["model"], freeze["prompts"], q["task"]
    descriptor = dict(stage="PILOT", task=t, view=int(q["view"]), prompt_version="vlm_parallel_v3@013f3092",
                      system_sha256=p["system.txt"], user_sha256=p[t + ".txt"],
                      schema_sha256=sha(canonical(schema[t])), image_sha256=q["image_sha256"],
                      layout=q["layout"], map_sha256=sha("" if t == "G3" else q["order"]),
                      model="qwen4-35b-a3b-fp8", revision=m["revision"], model_files=m["files"],
                      settings=m["settings"])
    return sha(canonical(descriptor))


def physical(t, order, v, label):
    if t == "L3" and label in set("ABCDE"):
        return str((order.index(label) - 2 * v) % 5)
    if t == "G3" and v:
        return {"LEFT": "RIGHT", "RIGHT": "LEFT"}.get(label, label)
    if t == "R3" and label in ("AB", "AC", "BC"):
        return "".join(sorted(order[("ABC".index(a) + v) % 3] for a in label))
    return label


def decode(t, xy):
    a, b = xy
    if "UNSURE" in xy:
        reason = "/".join("abstain" if x == "UNSURE" else "ok" for x in xy)
    elif a != b:
        reason = "disagree"
    elif t == "L3":
        return ("none", "") if a == "NONE" else ("slot", a)
    else:
        reason = a
    if t == "L3":
        return reason, ""
    return reason, {"ALL": "-1", "12": "1", "TWO": "1"}.get(reason, "0")


def audit(d, freeze, emit):
    schema = json.loads(d["prompts/schemas.json"])
    design = unique(table(d, "probes/design.csv"), "probe")
    actions = unique(table(d, "actions.csv.gz"), "probe")
    queue = table(d, "queue.csv.gz")
    answers = unique(table(d, "probes/answers.csv"), "question")
    pairs = unique(table(d, "probes/pairs.csv"), "task", "family", "base", "case")
    assert len(design) == len(pairs) == 432 and design.keys() == actions.keys()
    assert len(answers) == len(queue) == 864 and answers.keys() == unique(queue, "question").keys()
    assert unique(queue, "probe", "view").keys() == {(p, v) for p, in design for v in "12"}
    by_key, by_image, views = defaultdict(list), defaultdict(list), {}
    groups = {}
    for q in queue:
        t, v, p = q["task"], q["view"], q["probe"]
        r, ans = design[p,], answers[q["question"],]
        assert q["stage"] == r["stage"] == ans["stage"] == "PILOT"
        assert ans["probe"] == p and ans["view"] == v and ans["task"] == r["task"] == t
        assert q["order"] == (r["order"] or "NA")
        assert q["cache_key"] == cache_key(q, freeze, schema)
        assert ans["answer"] in schema[t]["properties"]["answer"]["enum"]
        assert ans["status"] == ("abstain" if ans["answer"] == "UNSURE" else "ok")
        assert (ans["finish"], ans["attempts"], q["sent"]) == ("stop", "1", "1")
        by_key[q["cache_key"]].append(q)
        by_image[q["image_sha256"]].append(q)
        views[p, v] = ans["answer"]
    for qs in by_key.values():
        assert sum(q["shared_answer"] == "0" for q in qs) == 1
        assert len({views[q["probe"], q["view"]] for q in qs}) == 1
    examples = table(d, "probes/examples.csv")
    assert len(examples) == 12
    for e in examples:
        q, = by_image[sha(d[e["file"]])]
        r = design[q["probe"],]
        assert r["group"] == "16e349f6d48188e7d893"
        assert all(r[k] == e[k] for k in ("task", "case", "expected"))
        assert e["order"] == q["order"]
        assert e["view"] == q["view"] and e["answer"] == views[q["probe"], q["view"]]
    for t in TASKS:
        cost, = [c for c in table(d, "cost.csv") if c["stage"] == "PILOT" and c["task"] == t]
        task = [q for q in queue if q["task"] == t]
        assert len(task) == int(cost["questions"])
        assert len({q["cache_key"] for q in task}) == int(cost["unique_requests"]) == int(cost["attempts"])
        for blank in (False, True):
            sub = [q for q in task if (design[q["probe"],]["case"] == "blank") == blank]
            sent = [q for q in sub if q["shared_answer"] == "0"]
            labels = Counter(views[q["probe"], q["view"]] for q in sent)
            emit("requests", task=t, subset="blank" if blank else "signal", views=len(sub),
                 png=len({q["image_sha256"] for q in sub}), calls=len(sent), responses=canonical(labels))
    out = {t: defaultdict(dict) for t in TASKS}
    for (pid,), r in design.items():
        t, c, f, b, order = (r[k] for k in ("task", "case", "family", "base", "order"))
        assert groups.setdefault((f, b), r["group"]) == r["group"]
        if t != "G3":
            perm = list(itertools.permutations("ABCDE" if t == "L3" else "12Q"))
            h = sha(f"v3|PILOT|{r['group']}|{t}|0|6233101")
            assert order == "".join(perm[int(h, 16) % len(perm)])
        assert int(r["polarity"]) == (-1) ** int(b)
        if t == "R3":
            assert int(r["width"]) == (1, 5, 11, 19)[(int(f) + int(b)) % 4]
        pair, action = pairs[t, f, b, c], actions[pid,]
        raw = views[pid, "1"], views[pid, "2"]
        xy = tuple(physical(t, order, v, label) for v, label in enumerate(raw))
        reason, move = decode(t, xy)
        assert pair["order"] == order and action["task"] == t
        assert (pair["first"], pair["second"]) == raw == (action["first"], action["second"])
        assert (pair["relation"], pair["action"]) == (reason, move) == (action["reason"], action["action"])
        out[t][f, b][c] = xy
    assert len(set(groups.values())) == 16
    assert all(set(x) == set(BASES) for x in out.values())
    decision = json.loads(d["decision.json"])
    assert decision["plan"] == "013f309225a7dc586c8edf5d79e261b5beffa1ff"
    assert decision["implementation"] == "9f1fdc4c49a797800a63abf0fb204e9568c88cb4"
    assert all(s.startswith("NOT_RUN") for s in decision["next_stage"].values())
    for t in TASKS:
        rows = table(d, f"probes/PILOT_{t}.csv")
        for row in rows:
            key = tuple(row[x] for x in ("task", "family", "base", "case"))
            assert all(pairs[key][k] == v for k, v in row.items())
        gate = probe_gate.evaluate(rows, "PILOT", t)
        assert gate == json.loads(d[f"probes/PILOT_{t}.json"])
        assert gate["decision"] == decision["decisions"][t] == "STOP_PILOT"
        assert gate["checks"] == decision["gates"][t]
    print(f"Verified {len(views)} views / {len(by_key)} keys / {len(by_image)} PNGs, 432 actions, 3 STOP_PILOT")
    return out, list(design.values())


def localization(data, emit):
    positive = [("s" + str(i), str(i)) for i in range(5)]
    negative = ("quiet", "outside", "wide")
    choose = {"consensus": lambda a, b: a if a == b else "", "first": lambda a, b: a,
              "second": lambda a, b: b}
    cases = [k for k, _ in positive] + list(negative)
    for c in cases:
        rows = [data[b][c] for b in BASES]
        for xy, count in sorted(Counter(rows).items()):
            emit("L3_pairs", case=c, first=xy[0], second=xy[1], bases=count)
    for name, rule in choose.items():
        hits = Counter()
        wrong = within = 0
        for b in BASES:
            for c, target in positive:
                slot = rule(*data[b][c])
                hits[target] += slot == target
                wrong += slot.isdigit() and slot != target
                within += slot.isdigit() and abs(int(slot) - int(target)) <= 1
        neg = {c: sum(rule(*data[b][c]).isdigit() for b in BASES) for c in negative}
        emit("L3_readout", rule=name, exact=sum(hits.values()), within1=within, wrong=wrong,
             **{"s" + i: x for i, x in hits.items()}, **neg)
    patterns = defaultdict(Counter)
    for b in BASES:
        for c, target in positive:
            patterns[data[b][c]][target] += 1
    oracle = [sum(i in data[b][c] for b in BASES) for c, i in positive]
    print("L3 either-view oracle", oracle, sum(oracle), "modal upper bound",
          sum(max(x.values()) for x in patterns.values()))
    print("L3 all five exact", sum(all(r[c] == (i, i) for c, i in positive) for r in data.values()))
    print("L3 both extremes mapped to center", sum(r["s0"] == r["s4"] == ("2", "2") for r in data.values()))
    print("L3 exact by polarity", [sum(data[b][c] == (i, i) for b in BASES if int(b[1]) % 2 == k
                                         for c, i in positive) for k in (0, 1)])
    # Hypothetical anchor only. The fixed probes contain no upstream predictions.
    for p in range(5):
        def apply(xy):
            a, b = xy
            return int(a) if a == b and a.isdigit() and abs(int(a) - p) <= 2 else p

        outputs = [(int(i), apply(data[b][c])) for b in BASES for c, i in positive]
        emit("L3_anchor", assumed=p, initial_exact=16, final_exact=sum(i == j for i, j in outputs),
             gained=sum(i == j != p for i, j in outputs), lost=sum(i == p != j for i, j in outputs),
             within1=sum(abs(i - j) <= 1 for i, j in outputs),
             negative_moves=sum(apply(data[b][c]) != p for b in BASES for c in negative))


def separation(data, emit):
    gaps = [(r[f"two{g}"], r[f"joined{g}"]) for r in data.values() for g in GAPS]
    neg = [r[c] for r in data.values() for c in ("quiet", "wrong")]
    for g in GAPS:
        sub = [(r[f"two{g}"], r[f"joined{g}"]) for r in data.values()]
        for (a, b), n in sorted(Counter(sub).items()):
            emit("G3_pairs", gap=g, recovered="/".join(a), sustained="/".join(b), bases=n)
    print("G3 matched signatures", sum(a == b for a, b in gaps))
    # All Boolean functions on (JJ, JT, TJ, TT). For non-J/T signatures use no addition.
    patterns = list(itertools.product(("JOINED", "TWO"), repeat=2))
    for bits in itertools.product((0, 1), repeat=4):
        allow = {pair for pair, bit in zip(patterns, bits) if bit}
        emit("G3_rules", rule="b" + "".join(map(str, bits)),
             recovered=sum(a in allow for a, _ in gaps), sustained=sum(b in allow for _, b in gaps),
             correct_action_pair=sum(a in allow and b not in allow for a, b in gaps),
             reversed_action_pair=sum(a not in allow and b in allow for a, b in gaps),
             false_add=sum(x in allow for x in neg))
    for k in (0, 1):
        print("G3 view", k + 1, "semantic pairs", sum(a[k] == "TWO" and b[k] == "JOINED" for a, b in gaps))
    print("G3 NEITHER consensus", {c: sum(r[c] == ("NEITHER",) * 2 for r in data.values())
                                   for c in ("quiet", "wrong")})


def matching(data, design, emit):
    cases = {"100": "12", "011": "12", "110": "1Q", "010": "2Q"}
    pos = defaultdict(list)
    swaps = defaultdict(Counter)
    for c, correct in cases.items():
        rows = [data[b][c] for b in BASES]
        emit("R3_relation", case="c" + c, first=sum(a == correct for a, _ in rows),
             second=sum(b == correct for _, b in rows), either=sum(correct in x for x in rows),
             both=rows.count((correct, correct)), split=sum(a != b for a, b in rows))
    for r in design:
        c = r["case"]
        if r["task"] != "R3" or c not in cases:
            continue
        odd, = set("Q12") - set(cases[c])
        row = r["order"].index(odd)
        xy = data[r["family"], r["base"]][c]
        per_view = {"ABC"[(row - v) % 3]: int(x == cases[c]) for v, x in enumerate(xy)}
        for letter, ok in per_view.items():
            pos[c, letter].append(ok)
        if "A" in per_view:
            top = per_view.pop("A")
            swaps[c][top, sum(per_view.values())] += 1
    for (c, letter), values in sorted(pos.items()):
        emit("R3_display", case="c" + c, odd_row=letter, correct=sum(values), views=len(values))
    print("R3 matched A vs other", dict(swaps))
    print("R3 extra odd by width", [sum(data[r["family"], r["base"]]["100"] == ("12", "12")
          for r in design if r["task"] == "R3" and r["case"] == "100" and r["width"] == w)
          for w in ("1", "5", "11", "19")])

    def move(x):
        return {"ALL": -1, "12": 1}.get(x, 0)

    def consensus(a, b):
        return move(a) if a == b else 0

    def allow_positive(a, b):
        return 1 if "12" in (a, b) else consensus(a, b)

    def allow_different(a, b):
        return 1 if {a, b} == {"12", "DIFFERENT"} else consensus(a, b)

    rules = {"consensus": consensus, "first": lambda a, b: move(a), "second": lambda a, b: move(b),
             "either_12": allow_positive, "12_plus_different": allow_different,
             "down_only": lambda a, b: min(0, consensus(a, b)), "keep": lambda a, b: 0}
    def report(name, moves):
        emit("R3_actions", rule=name, extra=sum(r["111"] == -1 and r["100"] == 1 for r in moves),
             missing=sum(r["000"] == -1 and r["011"] == 1 for r in moves),
             same_down=sum(r[c] == -1 for r in moves for c in ("111", "000")),
             odd_down=sum(r[c] == -1 for r in moves for c in ("100", "011")),
             conflict_move=sum(r[c] != 0 for r in moves for c in ("110", "010")),
             blank_move=sum(r["blank"] != 0 for r in moves))

    for name, rule in rules.items():
        report(name, [{c: rule(*xy) for c, xy in r.items()} for r in data.values()])
    # Sensitivity only. Privileging a display row violates the original symmetric decision.
    orders = {(r["family"], r["base"]): r["order"] for r in design if r["task"] == "R3"}
    for priority in itertools.permutations("ABC"):
        moves = []
        for key, r in data.items():
            q = orders[key].index("Q")
            v = min((0, 1), key=lambda view: priority.index("ABC"[(q - view) % 3]))
            moves.append({case: move(xy[v]) for case, xy in r.items()})
        report("prefer_" + "".join(priority), moves)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip", type=Path)
    parser.add_argument("--out", type=Path, help="new directory for diagnostic CSVs, otherwise compare to evidence/")
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit("assertions required, run without -O")
    outputs = defaultdict(list)

    def emit(name, **row):
        outputs[name].append(row)

    data, design = audit(*package(args.zip), emit)
    localization(data["L3"], emit)
    separation(data["G3"], emit)
    matching(data["R3"], design, emit)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
    for name, rows in outputs.items():
        buf = io.StringIO()
        writer = csv.DictWriter(buf, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        expected = buf.getvalue().encode()
        if args.out:
            (args.out / (name + ".csv")).write_bytes(expected)
        else:
            assert (Path(__file__).parent / "evidence" / (name + ".csv")).read_bytes() == expected, name
    print("OK", len(outputs), "diagnostic tables")


if __name__ == "__main__":
    main()
