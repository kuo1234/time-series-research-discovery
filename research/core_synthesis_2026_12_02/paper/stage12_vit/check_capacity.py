"""Post-hoc E6 capacity audit. Python 3.10+, standard library, aggregates only."""
import argparse
from collections import Counter, defaultdict, deque
import csv
import gzip
import hashlib
import io
from itertools import combinations, product
from pathlib import Path
import sys
import zipfile


SHA256 = "56e8f5ca0ae7d830a95a26c5aa57b87d793b3a59d8d65ed987bbd18b4654ccb0"
ARMS = {"DONLY_RAW": "A", "L4_RAW": "B", "DONLY_LOCK2": "C_lock", "L4_LOCK2": "D"}
CODES = dict(zip(ARMS, "ABCD"))
START = "<!-- E6-CAPACITY-BEGIN -->"
END = "<!-- E6-CAPACITY-END -->"


class AuditError(Exception):
    """Only static descriptions, never records or file names."""


def require(ok, reason):
    if not ok:
        raise AuditError(reason)


def maximum(domains, targets, required=()):
    """Max distinct targets, first saturating all mandatory events. None if impossible.

    One set of adjacent event IDs per slot. This routine ONLY solves the graph.
    Iterative augmenting paths keep previously covered events matched.
    """
    targets, required = set(targets), set(required)
    require(targets.isdisjoint(required), "overlapping objectives")
    adjacent = defaultdict(list)
    for i, domain in enumerate(domains):
        for event in domain:
            adjacent[event].append(i)
    owner = {}

    def augment(root):
        prev = {root: None}
        todo = deque([root])
        while todo:
            e = todo.popleft()
            for i in adjacent[e]:
                if i not in owner:
                    while True:
                        owner[i] = e
                        if e == root:
                            return True
                        e, i = prev[e]
                other = owner[i]
                if other not in prev:
                    prev[other] = (e, i)
                    todo.append(other)
        return False

    if not all(augment(e) for e in required):
        return None
    return sum(augment(e) for e in targets)


def capacity(edges, quotas, targets, fixed=None):
    """Box adjacency and quotas in the same order. Optional one fixed point per box."""
    require(len(edges) == len(quotas) and all(k >= 1 for k in quotas), "quota")
    locked = fixed is not None
    if locked:
        require(len(fixed) == len(edges), "primary roster")
    keep = set(targets).intersection(fixed or ())
    domains = (row for row, k in zip(edges, quotas) for _ in range(k - int(locked)))
    return len(keep) + maximum(domains, set(targets) - keep)


def outer(quotas, s, p, m, long_covered, witnessed, window, locked):
    """Per-file enclosures. m = maximum 1:1 matching on ALL covered events."""
    lo1 = max(p, m - long_covered, witnessed, int(s > 0))
    hi1 = min(s, m)
    top = sorted(quotas, reverse=True)[:hi1]
    free = max(lo1, window, locked), min(s, sum(top))
    lock = locked, min(free[1], p + sum(k - 1 for k in top))
    return (lo1, hi1), free, lock


def subsets(seq):
    seq = tuple(seq)
    for n in range(len(seq) + 1):
        yield from map(set, combinations(seq, n))


def tests():
    # Independent direct enumeration of distinct point sets, including filler slots.
    boxes = ((0, 1), (3, 4))
    cases = 0
    for mask in product((0, 1), repeat=5):
        event = {}
        for i, flag in enumerate(mask):
            if flag:
                event[i] = event.get(i - 1, i)
        ids = set(event.values())
        edges = [{event[t] for t in b if t in event} for b in boxes]
        covered = set.union(*edges)
        m = maximum(edges, ids)
        for target in subsets(ids):
            def hits(points):
                return {event[t] for t in points if t in event} & target

            one = max(len(hits(v)) for v in product(*boxes))
            for quotas in product((1, 2), repeat=2):
                choices = list(product(*(combinations(b, k) for b, k in zip(boxes, quotas))))
                free = max(len(hits(a + b)) for a, b in choices)
                require(capacity(edges, quotas, target) == free, "free vs enumeration")
                for primary in product(*boxes):
                    locked = max(len(hits(a + b)) for a, b in choices
                                 if primary[0] in a and primary[1] in b)
                    fixed = [event.get(t) for t in primary]
                    p = len(hits(primary))
                    require(capacity(edges, quotas, target, fixed) == locked, "fixed vs enumeration")
                    if quotas == (1, 1):
                        require((free, locked) == (one, p), "unit quotas")
                    bounds = outer(quotas, len(covered & target), p, m,
                                   len(covered - target), p, 0, p)
                    for (lo, hi), exact in zip(bounds, (one, free, locked)):
                        require(lo <= exact <= hi, "outer bound")
                    cases += 1
    # One point per disjoint domain. None denotes an available normal point.
    for d in product(list(subsets(range(3))), repeat=2):
        outcomes = [set(v) for v in product(*(x or {None} for x in d))]
        for target in subsets(range(3)):
            for protect in subsets(set(range(3)) - target):
                best = max((len(target & v) for v in outcomes if protect <= v), default=None)
                require(maximum(d, target, protect) == best, "protected vs enumeration")
    require(capacity([{0}, {0}], [1, 1], {0}) == 1, "duplicate across boxes")
    require(capacity([set()], [2], {0}) == capacity([], [], {0}) == 0, "no coverage")
    require([capacity([{0, 1}, set()], k, {0, 1}) for k in [(2, 1), (1, 2)]] == [2, 1],
            "redistribution")
    # Same projected summaries, different true capacities (see note).
    worlds = [({0, 1, 2}, {3}), ({0, 1}, {2, 3}), ({3}, {0, 1, 2})]
    for rows, expected in zip(worlds, [(1, 2, 1), (2, 3, 1), (1, 1, 0)]):
        require(sum(map(len, rows)) == 4 and maximum(rows, range(4)) == 2, "projection")
        require((capacity(rows, [1, 1], range(3)), capacity(rows, [2, 1], range(3)),
                 capacity(rows, [2, 1], range(3), [None, None])) == expected, "ambiguity")
    # A graph matching can demand an impossible physical order.
    domains = (range(5), (1, 2))
    require(maximum(domains, {4}) == 1 and
            max(int(4 in v) for v in product(*domains) if v[0] < v[1]) == 0, "order")
    # A full-population maximum can leave an attainable short event unassigned.
    require(maximum([{"long", "short"}], {"short"}) == 1 and
            maximum([{"long", "short"}], {"short"}, {"long"}) == 0, "group first")
    # Matched event edge alone leaves no distinct filler in an overlapping domain.
    require(maximum([{0}, {0}], {0}) == 1 and
            not any(i != j for i, j in product({0}, {0})), "collision")
    return cases


def rows(z, name, keys=None, **filters):
    """Consume all gzip members. Never unpack or execute archive content."""
    with z.open(name) as raw:
        stream = gzip.GzipFile(fileobj=raw) if name.endswith(".gz") else raw
        with io.TextIOWrapper(stream, encoding="utf-8", newline="") as src:
            data = csv.reader(src)
            header = next(data)
            tests = [(header.index(k), v) for k, v in filters.items()]
            if keys is not None:
                tests.insert(0, (header.index("key"), keys))
            for row in data:
                if all(row[i] in allowed for i, allowed in tests):
                    require(len(row) == len(header), "row length")
                    yield dict(zip(header, row))


def put(d, key, value):
    require(key not in d, "duplicate record")
    d[key] = value


def load(z):
    roster = {}
    for r in rows(z, "roster.csv", split={"REAL", "CHECK2", "SHIFT2"}):
        panels = set(r["panel"].split("|"))
        if r["split"] == "REAL":
            require(("U279" in panels) == ("U350" in panels and r["overlap"] == "0"), "panel")
            if "U350" not in panels:
                continue
            require(r["source"] not in ("", "NA"), "source")
        put(roster, r["key"], r)
    members = {p: {k for k, r in roster.items() if p in r["panel"].split("|")}
               for p in ("U350", "U279", "CHECK2", "SHIFT2")}
    require(list(map(len, members.values())) == [350, 279, 1280, 640], "roster")
    keys = members["U350"]
    events, alarms, windows, slots, near = (defaultdict(dict) for _ in range(5))
    for r in rows(z, "alarm/events.csv.gz", roster):
        k = r["key"]
        require(r["split"] == roster[k]["split"] and r["eid"] not in {"NORMAL", "", "NA"}
                and r["length_bin"] in {"one", "2_5", "6_60", "long"}, "event")
        require(all(r[f] in {"0", "1"} for f in ("C", "P", *ARMS.values())), "event flags")
        put(events[k], r["eid"], r)
    base = dict(split={"REAL"}, smooth={"Bi"}, alpha={"0.1"})
    for r in rows(z, "alarm/alarms.csv.gz", keys, **base, arm={"M2"}):
        put(alarms, r["key"], r)
    for r in rows(z, "local/windows.csv.gz", keys, **base, budget={"K"}, arm=ARMS):
        put(windows[r["key"]], CODES[r["arm"]], r)
    for r in rows(z, "local/slots.csv.gz", keys, split={"REAL"}, arm=ARMS):
        require(r["box"] not in {"", "NA"}, "box")
        put(slots[r["key"]].setdefault(CODES[r["arm"]], {}),
            (r["box"], int(r["seed_order"])), r)
    for r in rows(z, "local/near.csv.gz", keys, split={"REAL"}, arm=ARMS):
        require(all(r[f] in {"0", "1"} for f in ("reachable11", "near2", "window11")), "near flags")
        put(near[r["key"]].setdefault(CODES[r["arm"]], {}), r["eid"], r)
    require(alarms.keys() == windows.keys() == keys, "missing summaries")
    files = {k: audit(events[k], alarms[k], windows[k], slots[k], near[k]) for k in keys}
    counts = {}
    for r in rows(z, "stats/counts.csv", panel=members):
        put(counts, r["panel"], r)
    effects = {}
    for r in rows(z, "stats/effects.csv", panel={"U350", "U279"}, endpoint={"loc_S"}):
        pair = CODES.get(r["left"], "") + CODES.get(r["right"], "")
        if pair in ("AC", "BD"):
            put(effects, (r["panel"], r["source"], pair),
                tuple(float(r[f]) for f in ("left_sum", "right_sum", "denominator")))
    return roster, members, events, files, counts, effects


def marked(rows, field):
    return {e for e, r in rows.items() if r[field] == "1"}


def enclose(out, name, lo, hi):
    require(0 <= lo <= hi, "invalid enclosure " + name)
    out[name + "lo"] = lo
    out[name + "hi"] = hi
    out[name + "open"] = int(lo < hi)


def audit(ev, alarm, windows, slots, near):
    short = {e for e, r in ev.items() if r["length_bin"] != "long"}
    long = ev.keys() - short
    cover, primary = marked(ev, "C"), marked(ev, "P")
    s, p = len(cover & short), len(primary & short)
    m, edge_count = int(alarm["tp11"]), int(alarm["tp"])
    require(primary <= cover and len(primary) <= m <= len(cover) <= edge_count, "coverage")
    expected = dict(N=len(ev), short=len(short), long=len(long), shortC=s, shortP=p,
                    longC=len(cover & long), longP=len(primary & long),
                    fn=len(ev) - len(cover), fn11=len(ev) - m)
    require(all(int(alarm[f]) == v for f, v in expected.items()), "alarm vs events")
    require(set(windows) == set("ABCD"), "arm coverage")
    for a in "ABCD":
        slots.setdefault(a, {})
        near.setdefault(a, {})
        require(slots[a].keys() == slots["A"].keys() and near[a].keys() == ev.keys(), "rosters")

    sizes = {b: int(r["K"]) for (b, j), r in slots["A"].items() if j == 0}
    require(len(sizes) == m + int(alarm["fp11"]) and 0 <= int(alarm["fp"]) <= len(sizes) - m,
            "box count")
    require(all(1 <= k <= 4 for k in sizes.values()) and
            slots["A"].keys() == {(b, j) for b, k in sizes.items() for j in range(k)}, "slot count")
    x = Counter(files=1, boxes=len(sizes), slots=sum(sizes.values()), no_box=int(not sizes),
                no_short=int(not short), no_cover=int(bool(short) and not s),
                edges=edge_count, m=m, **expected)
    x.update("k" + str(k) for k in sizes.values())
    seen_edges = {b: set() for b in sizes}
    hits = {}
    for arm, a in CODES.items():
        group, w = slots[a], windows[a]
        order = defaultdict(list)
        for (b, j), r in group.items():
            require(int(r["K"]) == sizes[b] and abs(int(r["displacement"])) <= 2
                    and 1 <= int(r["feasible"]) <= min(4, int(r["responsibility"])), "slot")
            order[b].append(int(r["adopted_time_order"]))
            require(int(r["normal"]) == int(r["after"] == "NORMAL") and
                    sum(int(r[f]) for f in ("normal", "repeat", "first")) == 1, "partition")
            if j == 0:
                require(r["before"] == r["after"] == slots["A"][b, j]["after"]
                        and int(r["displacement"]) == 0, "primary")
            if a in "AB":
                require(r["before"] == r["after"] and int(r["displacement"]) == 0, "raw")
            else:
                raw = slots[{"C": "A", "D": "B"}[a]][b, j]
                require(all(r[f] == raw[f] for f in ("before", "phase", "responsibility",
                                                      "feasible", "adopted_time_order")), "pair")
            if r["after"] != "NORMAL":
                seen_edges[b].add(r["after"])
        require(all(sorted(order[b]) == list(range(k)) for b, k in sizes.items()), "order")
        hit = {r["after"] for r in group.values()} - {"NORMAL"}
        main = {r["after"] for (_, j), r in group.items() if j == 0} - {"NORMAL"}
        require(main == primary <= hit == marked(ev, ARMS[arm]) <= cover, "hits")
        hits[a] = hit
        normal = sum(int(r["normal"]) for r in group.values())
        values = dict(slots=len(group), short=len(hit & short), long=len(hit & long),
                      normal=normal, repeat=len(group) - len(hit) - normal,
                      all_match=len(marked(near[a], "window11")))
        require(all(int(w[f]) == v for f, v in values.items()), "windows vs slots")
        require(sum(int(r["repeat"]) for r in group.values()) == values["repeat"], "repeats")
        x.update({a + f: v for f, v in values.items()})

    observed = sum(map(len, seen_edges.values()))
    require(observed <= edge_count, "observed edges")
    x["observed"] = observed
    x["gap"] = int(observed < edge_count)
    x["missing_events"] = len(cover - set().union(*hits.values()))
    locked = 0
    for a, b in ("AC", "BD"):
        # This is the event set of ONE maximum all-event assignment, not adjacency.
        reach = marked(near[a], "reachable11")
        require(reach == marked(near[b], "reachable11") and primary <= reach <= cover
                and len(reach) <= int(windows[a]["feasible"]), "reach")
        raw = hits[a] & long
        rshort = len(reach & short)
        lost = len(raw - hits[b])
        x[a + "lost"] = lost
        x[a + "gain"] = len((hits[b] - hits[a]) & long)
        x[a + "newS"] = len((hits[b] - hits[a]) & short)
        x[a + "lostS"] = len((hits[a] - hits[b]) & short)
        require(raw <= reach, "raw long not in reach " + a)
        if a == "B":
            require(raw == reach & long, "unaccounted long in B")
        x[a + "reach"] = len(reach)
        x[a + "rshort"] = rshort
        # The union here is per slot, same seeds and same disjoint legal domains.
        partial = [{r["after"], slots[b][i]["after"]} - {"NORMAL"} for i, r in slots[a].items()]
        lo = max(rshort, maximum(partial, short))
        hi = min(len(reach) - len(primary & long), len(short & cover & marked(near[a], "near2")))
        safe_lo = max(maximum(partial, short, raw), rshort)
        safe_hi = min(hi, len(reach) - len(raw))
        require(lo >= safe_lo >= x[a + "short"] and lo >= x[b + "short"], "witness")
        enclose(x, a + "legal", lo, hi)
        enclose(x, a + "safe", safe_lo, safe_hi)
        locked = max(locked, lo)

    bounds = outer(list(sizes.values()), s, p, m, len(cover & long),
                   maximum(seen_edges.values(), short),
                   max(int(w["short_match"]) for w in windows.values()), locked)
    for name, (lo, hi) in zip(("one", "free", "lock"), bounds):
        enclose(x, name, lo, hi)
    # Paired differences on nested feasible sets. Do not subtract panel endpoints.
    for a, b in ("AC", "BD"):
        require(x[a+"lost"] == 0, "unprotected REAL output")
        levels = [(s, s), bounds[1], bounds[2],
                  (x[a+"legallo"], x[a+"legalhi"]), (x[a+"safelo"], x[a+"safehi"]),
                  (x[b+"short"], x[b+"short"])]
        for i, ((low, high), (next_low, next_high)) in enumerate(zip(levels, levels[1:])):
            enclose(x, b + str(i), max(0, low - next_high), high - next_low)
        require(sum(x[b+str(i)+"lo"] for i in range(5)) <= s - x[b+"short"] <=
                sum(x[b+str(i)+"hi"] for i in range(5)), "nested differences")
    return x


def report(roster, members, events, files, counts, effects):
    lines = [START]

    def row(*cells):
        lines.append("|" + "|".join(map(str, cells)) + "|")

    def table(title, header):
        lines.extend(["", "**" + title + "**", ""])
        row(*header)
        row(*(["---"] * len(header)))

    def total(keys):
        x = Counter()
        for k in keys:
            x.update(files[k])
        return x

    def bounds(x, key):
        lo, hi = x[key + "lo"], x[key + "hi"]
        return str(lo) if lo == hi else f"[{lo}, {hi}]"

    def change(x, a, b):
        return (f"{x[a+'short']}→{x[b+'short']} "
                f"(+{x[a+'newS']}/−{x[a+'lostS']})")

    panel = {p: total(members[p]) for p in ("U350", "U279")}
    sources = {p: sorted({roster[k]["source"] for k in members[p]}) for p in panel}
    for p, x in panel.items():
        expected = {"N": x["N"], "S": x["short"], "long": x["long"]}
        for arm, a in CODES.items():
            for col, key in [("slots", "slots"), ("S", "short"), ("long", "long"),
                             ("repeat", "repeat"), ("normal", "normal"), ("window", "all_match")]:
                expected[arm + "_" + col] = x[a + key]
        require(all(int(counts[p][f]) == v for f, v in expected.items()), "panel totals")

    table("表 A　檔案、事件與名額", ["面板", "檔 / 來源", "無框檔", "無短件檔", "有短件但覆蓋為零的檔",
                              "短 / 長", "母框", "名額為 1 / 2 / 3 / 4 的框數", "總名額"])
    for p, x in panel.items():
        row(p, f"{x['files']} / {len(sources[p])}", x["no_box"], x["no_short"], x["no_cover"],
            f"{x['short']} / {x['long']}", x["boxes"], " / ".join(str(x[f"k{i}"]) for i in range(1, 5)),
            x["slots"])
    table("表 B　所有長度的相交資料", ["面板", "覆蓋件數", "相交邊數", "四臂直接見證邊數",
                            "未見證邊數", "有邊差額的檔", "覆蓋但四臂皆未中的件數", "全體一對一 m"])
    for p, x in panel.items():
        row(p, x["N"] - x["fn"], x["edges"], x["observed"], x["edges"] - x["observed"],
            x["gap"], x["missing_events"], x["m"])
    table("表 C　逐檔先界定再加總，目標為短事件", ["面板", "分母", "覆蓋", "主峰", "U₁", "U_K", "鎖主峰",
                                     "兩界未合的檔數（依左三欄）", "D 減 U₁ 上界"])
    for p, x in panel.items():
        names = ("one", "free", "lock")
        row(p, x["short"], x["shortC"], x["shortP"], *(bounds(x, n) for n in names),
            " / ".join(str(x[n + "open"]) for n in names), x["Dshort"] - x["onehi"])
    table("表 D　固定名額實際去向", ["面板", "臂", "短命中", "長命中", "正常峰", "重複峰", "總名額"])
    for p, x in panel.items():
        for a in "ABCD":
            row(p, a, *(x[a + key] for key in ("short", "long", "normal", "repeat", "slots")))
    table("表 E　按種子限制可移動位置，目標為短事件", ["面板", "對照", "實際短命中（新增 / 失去）",
                                      "原長命中（新增 / 失去）", "全體匹配 / 其中短件", "合法位移",
                                      "加保舊長件", "兩界未合的檔數（合法 / 加保）"])
    for p, x in panel.items():
        for a, b in ("AC", "BD"):
            row(p, f"{a}→{b}", change(x, a, b), f"{x[a+'long']} (+{x[a+'gain']}/−{x[a+'lost']})",
                f"{x[a+'reach']} / {x[a+'rshort']}", bounds(x, a+"legal"), bounds(x, a+"safe"),
                f"{x[a+'legalopen']} / {x[a+'safeopen']}")
    table("表 F　A→C 原長事件保護反例", ["面板", "檔", "長事件", "A", "C", "新增", "失去", "有失去的檔"])
    for p in ("CHECK2", "SHIFT2"):
        x = Counter()
        for k in members[p]:
            ev = events[k]
            long = {e for e, r in ev.items() if r["length_bin"] == "long"}
            a, c = (marked(ev, col) & long for col in ("A", "C_lock"))
            x.update(N=len(ev), long=len(long), DONLY_RAW_long=len(a), DONLY_LOCK2_long=len(c),
                     new=len(c-a), lost=len(a-c), harmed=int(bool(a-c)))
        keys = ("long", "DONLY_RAW_long", "DONLY_LOCK2_long")
        require(all(int(counts[p][f]) == x[f] for f in ("N", *keys)), "protection counts")
        row(p, len(members[p]), *(x[f] for f in (*keys, "new", "lost", "harmed")))
    table("表 G　來源內加總，目標為短事件", ["面板", "來源", "檔", "短 / 覆蓋 / 主峰", "A→C（+ / −）",
                                    "B→D（+ / −）", "U₁", "U_K", "鎖主峰"])
    for p in panel:
        for src in sources[p]:
            x = total(k for k in members[p] if roster[k]["source"] == src)
            for a, b in ("AC", "BD"):
                require(effects.pop((p, src, a+b), None) == (x[a+"short"], x[b+"short"], x["short"]),
                        "source totals")

            def if_short(value):
                return value if x["short"] else "NA"
            row(p, src, x["files"], f"{x['short']} / {x['shortC']} / {x['shortP']}",
                if_short(change(x, "A", "C")), if_short(change(x, "B", "D")),
                *(if_short(bounds(x, n)) for n in ("one", "free", "lock")))
    require(not effects, "unexpected sources")
    table("表 H　逐檔相鄰限制的短件差額", ["面板", "實際臂", "已覆蓋但未命中",
                               "逐框名額", "鎖主峰", "種子及位移", "保留舊長件", "合法保長上限至實際"])
    for p, x in panel.items():
        for b in "CD":
            row(p, b, x["shortC"] - x[b+"short"], *(bounds(x, b + str(i)) for i in range(5)))
    return "\n".join([*lines, "", END])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sealed", type=Path, help="E6 vit_parallel2_results.zip")
    parser.add_argument("--check", action="store_true", help="compare generated tables to the note")
    args = parser.parse_args()
    if args.check and not args.sealed:
        parser.error("--check requires --sealed")
    cases = tests()
    if not args.sealed:
        print(f"PASS: {cases} box cases, protected matching and counterexamples. E6 not read.")
        return
    with args.sealed.open("rb") as src:
        digest = hashlib.sha256()
        for chunk in iter(lambda: src.read(1 << 20), b""):
            digest.update(chunk)
        require(digest.hexdigest() == SHA256, "E6 SHA-256")
        src.seek(0)
        with zipfile.ZipFile(src) as z:
            tables = report(*load(z))
    if args.check:
        note = Path(__file__).with_name("CAPACITY_AUDIT.md").read_text(encoding="utf-8")
        require(note.count(START) == note.count(END) == 1 and tables in note, "note mismatch")
        print("PASS: examples, E6 SHA-256, records, panel totals and tables A-H.")
    else:
        print(tables)


if __name__ == "__main__":
    try:
        main()
    except AuditError as exc:
        print("FAIL:", exc, file=sys.stderr)
        sys.exit(1)
    except Exception as exc:
        print("FAIL:", type(exc).__name__, file=sys.stderr)
        sys.exit(1)
