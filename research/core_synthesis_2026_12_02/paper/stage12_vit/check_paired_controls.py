"""Check Appendix D and the panel-length constraint. Python 3.10+, read only."""
import argparse
from collections import defaultdict
import csv
import gzip
import math
from pathlib import Path
import sys
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from check_appendices import CPU_DIGEST, document
from check_subgroups import encode
from check_tables import DIGESTS, one, read, require

PANELS = ("U350", "U279")
ARMS = dict(A="DONLY_RAW", B="L4_RAW", C="DONLY_LOCK2", D="L4_LOCK2")
CONTRASTS = ("AC", "BD", "AB", "CD")
SMOOTHING = ("Bi", "CAP240")
RULES = ("author", "match")


def select(row, fields):
    return {k: row[k] for k in fields.split()}


def check_alarm_counts(cpu, scores):
    """Trace D.1 to the sealed per-file counts, without fitting new thresholds."""
    alphas = ("0.1", "0.01", "0.001")
    files = defaultdict(set)
    totals = defaultdict(lambda: [0, 0, 0])
    multiple = False
    with ZipFile(cpu) as archive, archive.open("alarms.csv.gz") as raw, gzip.open(raw, "rt") as f:
        for r in csv.DictReader(f):
            if (r["smooth"] not in SMOOTHING or r["method"] not in ("M2", "N0")
                    or r["rule"] != "fixed" or r["merged"] != "0"):
                continue
            key = (r["smooth"], r["method"], r["alpha"])
            require(r["alpha"] in alphas and r["key"] not in files[key], key)
            files[key].add(r["key"])
            degrees = [int(x) for x in r["events_per_alarm"].split(";") if x]
            n, count = int(r["alerts"]), int(r["events"])
            require(len(degrees) == n and all(0 <= d <= count for d in degrees), key)
            # Each edge counts, including subsequent hits by the same box.
            author = (sum(degrees), degrees.count(0), count - int(r["covered"]))
            multiple |= author[0] > n - author[1]
            m = int(r["tp11"])
            match = (m, n - m, count - m)
            require(author == tuple(int(r[k]) for k in ("TP", "FP", "FN")), key)
            require(match == tuple(int(r[k]) for k in ("tp11", "fp11", "fn11")), key)
            for panel in PANELS:
                if panel == "U279" and r["overlap"] != "0":
                    continue
                for rule, counts in (("author", author), ("match", match)):
                    t = totals[(panel, *key, rule, r["source"])]
                    for i, value in enumerate(counts):
                        t[i] += value
    require(multiple and len(files) == len(SMOOTHING) * 2 * len(alphas)
            and all(len(keys) == 350 for keys in files.values()), "Incomplete alarm controls")
    grouped = defaultdict(dict)
    for (panel, sm, method, alpha, rule, source), (tp, fp, fn) in totals.items():
        den = 2 * tp + fp + fn
        grouped[panel, sm, method, rule, source][alpha] = 2 * tp / den if den else 0.0
    for row in scores:
        for side, method in (("left", "M2"), ("right", "N0")):
            prefix = (row["scope"], row["smooth"], method, row["type"])
            values = []
            for key, group in grouped.items():
                if key[:-1] == prefix:
                    require(group.keys() == set(alphas), key)
                    values.append(max(group.values()) if row["alpha"] == "max" else group[row["alpha"]])
            require(values and math.isclose(math.fsum(values) / len(values), float(row[side]),
                                            abs_tol=1e-12, rel_tol=0), prefix)
    print("D.1: alarm intersections, 1:1 counts and source-level F1 match sealed pairs")


def extract(cpu, second):
    pairs, dense, swaps = read(cpu, CPU_DIGEST, ["direct_pairs.csv", "dense.csv", "peak_swap.csv"])
    fixed = dict(source="ALL", rule="fixed", merged="0")
    scores, peaks = [], []
    for panel in PANELS:
        for sm in SMOOTHING:
            for rule in RULES:
                for alpha in ("0.1", "max"):
                    r = one(pairs, scope=panel, left_method="M2", right_method="N0",
                            smooth=sm, metric="F1", type=rule, alpha=alpha, **dict(fixed, merged="0.0"))
                    require(r["weight"] == "source" and r["unit"] == "pp"
                            and r["seed"] == "4218402" and r["n_valid"] == "10000", r)
                    scores.append(select(r, "scope smooth type alpha analysis right left delta lo hi drop_min status"))
        for method in ("N0", "M2"):
            key = dict(scope=panel, method=method, smooth="Bi", alpha="0.1", **fixed)
            d = one(dense, **key)
            row = select(d, "scope method N C P capacity uncovered shared_loss peak_gap pairs both_C both_P")
            for src in ("N0", "M2"):
                r = one(swaps, width="short", peak_source=src, **key)
                require((r["N"], r["C"]) == (d["N"], d["C"]), key)
                row[src] = r["P"]
            peaks.append(row)

    check_alarm_counts(cpu, scores)
    paired, roster, cache = read(second, DIGESTS[1], ["stats/paired.csv", "roster.csv", "cache.csv"])
    real = [r for r in cache if r["split"] == "REAL"]
    lengths = {r["key"]: int(r["T"]) for r in real}
    require(len(real) == len(lengths) == 870, "REAL cache key collision or missing file")
    members = [r for r in roster if "U279" in r["panel"].split("|")]
    require(len(members) == len({r["key"] for r in members}) == 279, "U279 membership")
    require(sum("Old129" in r["panel"].split("|") for r in members) == 129, "Old129 count")
    for r in members:
        group = set(r["panel"].split("|")) & {"Old129", "REST150"}
        require(group == ({"Old129"} if lengths[r["key"]] <= 20000 else {"REST150"}), r["key"])
    print("Sealed roster and cache: Old129 / REST150 separated at T = 20,000")
    positions = []
    for a, b in CONTRASTS:
        for endpoint in ("loc_S", "loc_one", "loc_pair", "loc_normal"):
            r = one(paired, panel="U350", endpoint=endpoint, left=ARMS[a], right=ARMS[b])
            positions.append(select(r, "endpoint left right delta_num denominator delta lower upper valid min_leave_one status"))
    return {"f1_controls": scores, "peak_controls": peaks, "position_controls": positions}


def local(name):
    with (HERE / "tables" / (name + ".csv")).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def table(text, label, expected):
    start = "**表 D." + label + "　"
    require(text.count(start) == 1, start)
    body = text.split(start)[1].split("\n\n")[1].splitlines()[2:]
    require(body == expected, f"Appendix D.{label} differs from paired controls")


def interval(row, scale=1):
    a, b, c = (float(row[k]) * scale for k in ("delta", "lo", "hi"))
    return f"{a:+.3f}［{b:.3f}, {c:.3f}］".replace("-", "−")


def f1_rows(scores):
    require(len(scores) == 16, "F1 controls")
    for panel in PANELS:
        for smooth in SMOOTHING:
            for rule, label in zip(RULES, ("作者程式版全相交 F1", "最大一對一 F1")):
                cells = []
                for alpha in ("0.1", "max"):
                    r = one(scores, scope=panel, smooth=smooth, type=rule, alpha=alpha)
                    require(r["analysis"] == ("planned" if smooth == "Bi" else "diagnostic"), r)
                    d = 100 * (float(r["left"]) - float(r["right"]))
                    require(math.isclose(d, float(r["delta"]), abs_tol=1e-10), r)
                    stable = min(d, float(r["lo"]), float(r["drop_min"])) > 0
                    require(r["status"] == ("STABLE_GAIN" if stable else "INCONCLUSIVE"), r)
                    cells.append(interval(r))
                yield f"|{panel}|{smooth}|{label}|{cells[0]}|{cells[1]}|"


def peak_rows(peaks):
    require(len(peaks) == 4, "Peak swap controls")
    for panel in PANELS:
        for method in ("N0", "M2"):
            r = one(peaks, scope=panel, method=method)
            n, c, p, cap = (int(r[k]) for k in ("N", "C", "P", "capacity"))
            require(r[method] == r["P"] and 0 <= p <= cap <= c <= n, r)
            require(max(int(r["M2"]), int(r["N0"])) <= cap, r)
            require((n-c, c-cap, cap-p) == tuple(int(r[k]) for k in
                    ("uncovered", "shared_loss", "peak_gap")), r)
            cells = [f"{int(r[k]):,}" for k in ("N", "C", "N0", "M2", "capacity")]
            yield f"|{panel}|{method}|" + "|".join(cells) + "|"


def position_rows(positions):
    require(len(positions) == 16, "Position controls")
    loc = local("localization")
    for a, b in CONTRASTS:
        key = dict(left=ARMS[a], right=ARMS[b])
        before, after = (one(loc, panel="U350", arm=ARMS[k]) for k in (a, b))
        require(before["slots"] == after["slots"] == "5551", key)
        endpoints = ("loc_S", "loc_one", "loc_pair", "loc_normal")
        short, single, pair, normal = [one(positions, endpoint=ep, **key) for ep in endpoints]
        for r, field in ((short, "short_hits"), (single, "single_hits"), (normal, "normal_peaks")):
            require(int(after[field]) - int(before[field]) == float(r["delta_num"]), key)
        for r in (short, single, pair, normal):
            require(math.isclose(float(r["delta_num"]) / float(r["denominator"]), float(r["delta"])), r)
        require(short["valid"] == "10000" and float(short["denominator"]) == 13640, key)
        stable = all(float(short[k]) > 0 for k in ("delta", "lower", "min_leave_one"))
        require(short["status"] == ("STABLE_UP" if stable else "RISK_UNCERTAIN"), key)
        require((single["valid"], pair["valid"]) == ("9995", "9998"), key)
        require(all(r["status"] == "INSUFFICIENT" and int(r["valid"]) < 10000 for r in (single, pair)), key)
        diff = interval(dict(short, lo=short["lower"], hi=short["upper"]), 100)
        change = int(float(normal["delta_num"]))
        yield f"|{a} → {b}|{float(short['delta_num']):+.0f}|{diff}|{change:+,}|".replace("-", "−")


def check():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sealed", nargs=2, type=Path, metavar=("M2_CPU_ZIP", "VP2_ZIP"))
    args = parser.parse_args()
    if args.sealed:
        for name, records in extract(*args.sealed).items():
            require(encode(records).encode() == (HERE / "tables" / (name + ".csv")).read_bytes(), name)
            print(f"{name}: {len(records)} sealed rows OK")
    body = document("PAIRED_CONTROLS")
    require(body in document("MANUSCRIPT"), "Appendix D out of sync")
    table(body, "1", list(f1_rows(local("f1_controls"))))
    table(body, "2", list(peak_rows(local("peak_controls"))))
    table(body, "3", list(position_rows(local("position_controls"))))
    subgroup = local("u279_paired")
    for op in ("fixed", "max"):
        bi, cap = [one(subgroup, panel="Old129", endpoint=f"{sm}_F1_{op}") for sm in SMOOTHING]
        require(all(bi[k] == cap[k] for k in bi if k != "endpoint"), "Old129 smoothing identity")
    print("D.1–D.3, matched budgets, Old129 F1 identity OK")


if __name__ == "__main__":
    check()
