"""Lab CPU helper for fixed N2/Bi/0.1 intervals. No model or TSB-AD scoring."""
import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path

BASE = ("N2", "U", "L", "G", "D000")
BINS = ("one", "two60", "long", "short", "all")
OVERLAP = {"YAHOO": 30, "NAB": 18, "SMAP": 16, "MSL": 7}
KEYS = [f"u{i:04d}" for i in range(1, 351)]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def unique_fields(pairs):
    check(len(pairs) == len(dict(pairs)), "duplicate JSON field")
    return dict(pairs)


def load(line):
    return json.loads(line, object_pairs_hook=unique_fields)


def payload(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def manifest(path, fields):
    with path.open(encoding="utf-8") as stream:
        for k, line in zip(KEYS, stream, strict=True):
            row = load(line)
            check(set(row) == {"key", "T", *fields} and row["key"] == k, k)
            check(type(row["T"]) is int and row["T"] > 0, k)
            yield row


def validate_intervals(items, length, sources=None):
    check(type(items) is list, "interval list")
    last = -1
    for raw in items:
        check(type(raw) is list and len(raw) == (3 if sources else 2), "interval format")
        a, b = raw[:2]
        check(type(a) is int and type(b) is int and last < a < b <= length,
              "expected sorted maximal disjoint half-open intervals")
        last = b
        if sources:
            points = raw[2]
            check(type(points) is dict and set(points) == set(sources), "locator set")
            check(all(type(t) is int and a <= t < b for t in points.values()), "peak out of bounds")


def vote(points):
    count = Counter(points.values())
    return min(count, key=lambda t: (-count[t], t != points["N2"], t))


def lock(rows, sources, limit):
    check(limit is None or (type(limit) is int and limit >= 0), "invalid call cap")
    candidates = []
    for row in rows:
        validate_intervals(row["alarms"], row["T"], sources)
        for j, (_, _, points) in enumerate(row["alarms"]):
            if len(set(points.values())) > 1:
                key = row["key"]
                priority = sha256(f"{key}|{j}|26011".encode("ascii")).hexdigest()
                candidates.append((priority, key, j))
    sent = {(k, j) for _, k, j in sorted(candidates)[:limit]}
    return {"version": "u-final-v1", "sources": list(sources), "cap": limit,
            "eligible": len(candidates), "selected": sorted([k, j] for k, j in sent),
            "rows": rows}


def event_ids(points, starts, ends):
    found = set()
    for t in points:
        i = bisect_right(starts, t) - 1
        if i >= 0 and t < ends[i]:
            found.add(i)
    return found


def matching(edges):
    # Both interval lists are ordered and disjoint. Edges cannot cross.
    # Take the earliest remaining event, which cannot block a later smaller one.
    last, count = -1, 0
    for edge in edges:
        i = min((j for j in edge if j > last), default=None)
        if i is not None:
            last, count = i, count + 1
    return count


def per_bin(alarms, events, sources, selected):
    starts = [a for a, _ in events]
    ends = [b for _, b in events]
    methods = (*sources, "vote")
    peaks = {m: set() for m in methods}
    any_edges, pool_edges, allowed_edges = [], [], []
    covered = set()
    multi = 0
    for j, (a, b, points) in enumerate(alarms):
        intersect = range(bisect_right(ends, a), bisect_left(starts, b))
        any_edges.append(intersect)
        covered.update(intersect)
        multi += len(set(points.values())) > 1
        possible = event_ids(points.values(), starts, ends)
        pool_edges.append(possible)
        allowed_edges.append(possible if j in selected else event_ids([points["N2"]], starts, ends))
        for m, t in {**points, "vote": vote(points)}.items():
            peaks[m].update(event_ids([t], starts, ends))
    result = Counter(files=1, alarms=len(alarms), multi=multi, send=len(selected),
                     N=len(events), C=len(covered), K_any=matching(any_edges),
                     K_pool=matching(pool_edges), K_cand=matching(allowed_edges))
    check(0 <= len(peaks["N2"]) <= result["K_cand"] <= result["K_pool"]
          <= result["K_any"] <= result["C"] <= result["N"], "inconsistent matching")
    for m, hit in peaks.items():
        check(len(hit) <= result["K_pool"], m)
        result["P_" + m] = len(hit)
        result["new_" + m] = len(hit - peaks["N2"])
        result["lost_" + m] = len(peaks["N2"] - hit)
    return result


def event_bins(events):
    return dict(one=[e for e in events if e[1] - e[0] == 1],
                two60=[e for e in events if 2 <= e[1] - e[0] <= 60],
                long=[e for e in events if e[1] - e[0] > 60],
                short=[e for e in events if e[1] - e[0] <= 60],
                all=events)


def summary(c, sources):
    n = c["N"]
    hits = {m: c["P_" + m] for m in (*sources, "vote")}
    best = max(hits.values())
    gap = c["K_cand"] - best
    return dict(**c, P_best=best, ties="|".join(m for m, v in hits.items() if v == best),
                gap=gap, needed=(2 * n + 99) // 100 if n else None,
                gap_pp=100 * gap / n if n else None,
                room=("PASS" if 100 * gap >= 2 * n else "FAIL") if n else "INSUFFICIENT")


def audit(bundle, truth):
    sources = tuple(bundle["sources"])
    check(sources in (BASE, BASE + ("p7",)), "sources")
    check(payload(bundle) == payload(lock(bundle["rows"], sources, bundle["cap"])), "freeze parity")
    sent = defaultdict(set)
    for k, j in bundle["selected"]:
        sent[k].add(j)
    totals = defaultdict(Counter)
    overlaps, groups = Counter(), set()
    for key, row, label in zip(KEYS, bundle["rows"], truth, strict=True):
        check(key == row["key"] == label["key"] and row["T"] == label["T"], "alignment")
        g, overlap = label["dataset"], label["overlap"]
        check(type(g) is str and g and g != "ALL" and g.isascii() and g.isalnum(), "dataset")
        check(type(overlap) is int and overlap in (0, 1), "overlap")
        groups.add(g)
        if overlap:
            overlaps[g] += 1
        validate_intervals(label["events"], label["T"])
        for width, events in event_bins(label["events"]).items():
            record = per_bin(row["alarms"], events, sources, sent[key])
            for scope in (("U350",) if overlap else ("U350", "U279")):
                for group in ("ALL", g):
                    totals[scope, group, width].update(record)
    check(len(groups) == 23 and dict(overlaps) == OVERLAP, "dataset or overlap roster")
    rows, gates = [], []
    for scope, size in (("U350", 350), ("U279", 279)):
        for group in sorted({g for s, g, _ in totals if s == scope}):
            for width in BINS:
                c = totals[scope, group, width]
                rows.append(dict(scope=scope, dataset=group, width=width, **summary(c, sources)))
        short = summary(totals[scope, "ALL", "short"], sources)
        check(short["files"] == size, "scope size")
        # Necessary bound if all long-event hits of N2 must be preserved in count.
        protected = min(short["K_cand"], totals[scope, "ALL", "all"]["K_cand"]
                        - totals[scope, "ALL", "long"]["P_N2"])
        check(protected >= short["P_N2"], "long-event protection")
        required = short["needed"] if scope == "U350" else 1
        conflict = protected - short["P_best"] < required if short["N"] else None
        gates.append(dict(scope=scope, **short, K_long_guard_bound=protected,
                          long_conflict=conflict))
    return rows, gates


def write_table(dest, rows):
    with dest.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    freeze = sub.add_parser("freeze")
    freeze.add_argument("predictions", type=Path)
    freeze.add_argument("private_lock", type=Path)
    freeze.add_argument("--p7", action="store_true")
    freeze.add_argument("--limit", type=int)
    score = sub.add_parser("score")
    score.add_argument("private_lock", type=Path)
    score.add_argument("expected_sha256")
    score.add_argument("truth", type=Path)
    score.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.action == "freeze":
        sources = BASE + (("p7",) if args.p7 else ())
        rows = list(manifest(args.predictions, ["alarms"]))
        blob = payload(lock(rows, sources, args.limit))
        with args.private_lock.open("xb") as stream:
            stream.write(blob)
        print(sha256(blob).hexdigest())
    else:
        blob = args.private_lock.read_bytes()
        check(sha256(blob).hexdigest() == args.expected_sha256, "seal mismatch")
        rows, gates = audit(load(blob), manifest(args.truth, ["dataset", "overlap", "events"]))
        args.out.mkdir(parents=True, exist_ok=False)
        write_table(args.out / "ceiling.csv", rows)
        write_table(args.out / "short_room.csv", gates)
        print("CPU room only. Check detector and inventory separately.")


if __name__ == "__main__":
    main()
