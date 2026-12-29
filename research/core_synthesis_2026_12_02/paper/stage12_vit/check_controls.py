"""Independent, read-only check for b170cbcf. Python 3.10+, no archive imports."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import re
import sys
import zipfile


HERE = Path(__file__).resolve().parent
PANELS = {"U350": (350, 23), "U279": (279, 21)}
PINS = {
    "capacity01": "213aa8c004f06214b552e7f8ac6c064f254f20066d07043971ea609a072a41b5",
    "readout01": "72b5cebc7028705849e62111ccbf552e8d00b164d768c8074a6edf9ccd3a776a",
}
E6 = "56e8f5ca0ae7d830a95a26c5aa57b87d793b3a59d8d65ed987bbd18b4654ccb0"
METRIC = "1fcddedf5ada1d5221f39ee568c7fddb9e7181bd7e1c19636c2cbecf40c97707"
SEAL = "65509b4b36fecd320f3eed834b5c09afb259a72d5114b41de452601f317a27dd"
START, END = "<!-- CONTROLS-BEGIN -->", "<!-- CONTROLS-END -->"


class CheckError(Exception):
    pass


def check(condition, stage):
    if not condition:
        raise CheckError(stage)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def pinned(path, expected):
    data = path.read_bytes()
    check(sha(data) == expected, "anchor SHA-256")
    return data


def bundle(folder, name):
    path = folder / (name + "_results.zip")
    check(Path(str(path) + ".sha256").read_text().split() == [PINS[name], path.name],
          name + " sidecar")
    with zipfile.ZipFile(io.BytesIO(pinned(path, PINS[name]))) as z:
        members = z.namelist()
        manifest = json.loads(z.read("manifest.json"))
        check(len(members) == len(set(members)) and set(members) == set(manifest) | {"manifest.json"},
              name + " members")
        data = {key: z.read(key) for key in manifest}
        check({k: sha(v) for k, v in data.items()} == manifest, name + " manifest")
        return data


def delta(a, b):
    return 100 * (a - b)


def close(x, y, tolerance=1e-10):
    check(math.isfinite(x) and abs(x - y) <= tolerance, "numerical mismatch")


def readout(data):
    summary, freeze, native, audit = (json.loads(data[k + ".json"])
                                      for k in ("summary", "freeze", "native_ok", "audit"))
    check(set(freeze["code"]) - data.keys() == {"run.sh"}, "freeze coverage")
    for name, digest in freeze["code"].items():
        if name != "run.sh":
            check(sha(data[name]) == digest, "frozen member")
    check(summary["pin"] == sha(data["freeze.json"]) and
          summary["seal"] == native["seal"] == SEAL, "seal references")
    check(native["script"] == sha(data["native.py"]) and native["upstream"] == METRIC and
          audit["verifier"] == sha(data["audit.py"]), "native and audit scripts")
    check(b"arms={'M_keep':3,'T_clip':2}" in data["native.py"] and
          b"tsb.generate_curve(y,z,w,'opt',250)[-1]" in data["native.py"], "native call")
    check(sha(data["summary.json"]).encode() in data["native.py"] and
          all(h.encode() in data["audit.py"] for h in
              (SEAL, summary["pin"], sha(data["summary.json"]), sha(data["native_ok.json"]))),
          "static receipt links")
    check(freeze["time"] <= summary["time"] <= native["started"] < native["end"]
          and native["worker_s"] > 0, "public clock order")
    check(native["count"] == audit["native_checks"] == 2 * PANELS["U350"][0] and
          0 <= native["max_error"] == audit["native_max_error"] <= 1e-9 and
          0 <= summary["replay_error"] <= 1e-9, "reported errors")
    check(audit["panels"].keys() == PANELS.keys(), "panel set")
    check((audit["pictures_per_configuration"], audit["draws"], audit["seed"]) ==
          (754509, 10000, 0), "resource and sampling receipts")

    with (HERE / "tables/scale_controls.csv").open(encoding="utf8") as src:
        anchors = [r for r in csv.DictReader(src) if r["reference"] == "TTA"]
    check(sorted(r["panel"] for r in anchors) == sorted(PANELS), "E1 panels")
    rows = []
    for ref in anchors:
        p = ref["panel"]
        x, a = summary[p], audit["panels"][p]
        check((a["files"], a["sources"]) == PANELS[p] and a["contrasts"] == 7 and
              0 <= a["max_error_pp"] < 1e-10, "audit denominators")
        means = x["means"]
        check(all(len(pair) == 2 and all(0 <= v <= 1 for v in pair) for pair in means.values()),
              "VUS-PR/AP columns")
        mc, mk, tc, tk, tr = (means[arm][0] for arm in
                              ("M_clip", "M_keep", "T_clip", "T_keep", "T_raw"))
        check(tk == tr and x["max_affine"] == 0, "affine receipt")
        values = {"original": delta(mc, tr), "both_clip": delta(mc, tc),
                  "both_keep": delta(mk, tk), "M_clip_effect": delta(mc, mk),
                  "T_clip_effect": delta(tc, tk), "interaction": delta(mc - tc, mk - tk),
                  "affine_check": delta(tk, tr)}
        close(values["interaction"], values["M_clip_effect"] - values["T_clip_effect"])
        check(values.keys() == x["pp"].keys(), "contrasts")
        for name, estimate in values.items():
            original, low, high, omitted = x["pp"][name]
            close(original, estimate)
            check(all(map(math.isfinite, (low, high, omitted))) and low <= high, "receipt fields")
            rows.append((p, name, f"{estimate:+.6f}", f"[{low:+.6f}, {high:+.6f}]"))
        check((f"{mc:.6f}", f"{tr:.6f}") == (ref["m2_vus"], ref["reference_vus"]) and
              [f"{v:+.3f}" for v in x["pp"]["original"][:3]] ==
              [ref[f] for f in ("delta_pp", "low_pp", "high_pp")], "E1 rounded anchors")

    text = data["README.md"].decode()
    stated = re.search(r"U350 的來源逐刪最小差 .*?均 KEEP 時 ([+-][0-9.]+)。", text)
    minima = [f"{summary[p]['pp']['both_keep'][3]:+.3f}" for p in PANELS]
    check(stated and stated[1] != minima[0] and stated[1] == minima[1], "expected README discrepancy")
    print("HOLD: U350 both_keep LOO in README", stated[1], "vs JSON U350/U279", *minima)
    return summary, rows


def upstream_tables(read, cap, summary, panels):
    """Cross-check the published Markdown at its display precision, excluding narrative LOO."""
    def published(data):
        for line in data["README.md"].decode().splitlines():
            if line.startswith(("|U350|", "|U279|")):
                yield line[1:-1].split("|")

    count = 0
    for p, sizes, *fields in published(cap):
        x = panels[p]
        numbers = [int(v) for v in sizes.split("/")] + list(map(int, fields))
        check(numbers == [x[f] for f in ("files", "boxes", "K", "N", "C", "P", "U1",
                                         "UK", "Ulock", "L4_keep", "L4_actual")], "capacity README")
        count += 1
    check(count == 2, "capacity README panels")
    pairs = {"歷史 CLIP / 原分": ("M_clip", "T_raw", "original"),
             "均 KEEP": ("M_keep", "T_keep", "both_keep"),
             "均 CLIP": ("M_clip", "T_clip", "both_clip")}
    seen = set()
    for p, label, m, t, statement in published(read):
        left, right, contrast = pairs[label]
        x = summary[p]
        for cell, arm in ((m, left), (t, right)):
            close(float(cell), x["means"][arm][0], 5e-7)
        fields = re.findall(r"[+-]?[0-9]*\.[0-9]+", statement)
        check(len(fields) == 3 and (p, label) not in seen, "READOUT01 table")
        for cell, value in zip(fields, x["pp"][contrast][:3]):
            close(float(cell), value, 5e-4)
        seen.add((p, label))
    check(len(seen) == 6, "READOUT01 README rows")


def historical(directory, data, summary):
    """Check E1 historical arms only. No new-arm scores are in these files."""
    def checked(name, script):
        raw = (directory / name).read_bytes()
        check(sha(raw).encode() in data[script], "E1 digest in READOUT01")
        return raw.decode().splitlines()

    roster = list(csv.DictReader(checked("roster.csv", "prep.py")))
    curves = checked("curves.sha256", "prep.py")
    source = list(csv.DictReader(checked("scores_official.csv", "score.py")))
    scores = {r[""]: float(r["AF"]) for r in source}
    tta = {r[""]: float(r["TTA"]) for r in source}
    check(len(roster) == len(curves) == len(source) == len(scores) == 350 and
          scores.keys() == {r["file"] for r in roster} and
          {f + ".npz" for f in scores} == {line[66:] for line in curves}, "E1 roster")
    # E1 starts_of(..., tail=True), including the last complete window.
    pictures = sum(1 + (int(r["T"]) - width + step - 1) // step
                   for r in roster for width, step in ((240, 60), (60, 60), (480, 120))
                   if width != 480 or int(r["T"]) >= 2640)
    check(pictures == 754509, "E1 image budget")
    for p, counts in PANELS.items():
        panel = [r for r in roster if p == "U350" or r["overlap"] == "0"]
        groups = {r["ds"] for r in panel}
        check((len(panel), len(groups)) == counts, "E1 denominator")
        for name, arm in (("M_clip", scores), ("T_raw", tta)):
            close(math.fsum(arm[r["file"]] for r in panel)/len(panel),
                  summary[p]["means"][name][0], 1e-12)
        diffs = [(r["ds"], scores[r["file"]] - tta[r["file"]]) for r in panel]
        def paired(exclude=None):
            kept = [v for g, v in diffs if g != exclude]
            return 100 * math.fsum(kept) / len(kept)
        close(paired(), summary[p]["pp"]["original"][0])
        close(min(paired(g) for g in groups), summary[p]["pp"]["original"][3])
    print("E1: historical means, original contrast, original leave-one-source-out minimum and image budget")


def limits(value, specification):
    endpoints = [int(s) for s in specification.strip("[]").split(",")]
    check(endpoints[0] <= value <= endpoints[-1], "E6 enclosure")


def capacity(data):
    """Compare reported optima with the original audit. No private graph is inferred."""
    panels = json.loads(data["aggregate.json"])["panels"]
    previous = pinned(HERE / "CAPACITY_AUDIT.md",
                      "28031c6c1818350000348bffc8c3fcf55c43ed6a7334171f455dd237f99d38f9").decode()
    def row(table, prefix):
        section = previous.split("**表 " + table + "　", 1)[1].split("<!-- E6-CAPACITY-END", 1)[0]
        section = section.split("**表 ", 1)[0]
        matches = [s.strip("|").split("|") for s in section.splitlines()
                   if s.startswith("|" + prefix + "|")]
        check(len(matches) == 1, "audit row")
        return matches[0]

    check(panels.keys() == PANELS.keys(), "capacity panels")
    result, chain = [], []
    for p in PANELS:
        x = panels[p]
        check(all(type(v) is int and v >= 0 for v in x.values()), "counts")
        a, b, c = (row(t, p) for t in "ABC")
        check([x["files"], x["boxes"], x["K"], x["tp"], x["tp11"]] ==
              list(map(int, (a[1].split("/")[0], a[6], a[8], b[2], b[7]))), "A/B totals")
        check((x["N"], x["C"], x["P"]) == tuple(map(int, c[1:4])), "C totals")
        check(0 <= x["fp"] <= x["boxes"] - x["tp11"] and x["K"] >= x["boxes"],
              "alarm denominators")
        for name, interval in zip(("U1", "UK", "Ulock"), c[4:7]):
            limits(x[name], interval)
        check(x["P"] <= x["U1"] <= x["UK"] <= x["C"] <= x["N"], "box hierarchy")
        for family, raw, actual in (("DONLY", "A", "C"), ("L4", "B", "D")):
            r, y, m, k = (x[family + suffix] for suffix in ("_raw", "_actual", "_move", "_keep"))
            check(r == int(row("D", p+"|"+raw)[2]) and y == int(row("D", p+"|"+actual)[2]),
                  "D actual hits")
            check(x[family+"_lostL"] == 0 and max(r, y) <= k <= m <= x["Ulock"] <= x["UK"],
                  "protected hierarchy")
            e = row("E", p+"|"+raw+"→"+actual)
            limits(m, e[5])
            limits(k, e[6])
            values = [x["C"], x["UK"], x["Ulock"], m, k, y]
            steps = [a-b for a, b in zip(values, values[1:])]
            h = row("H", p+"|"+actual)
            check(sum(steps) == int(h[2]) == x["C"]-y and len(steps) == len(h[3:]), "H total")
            for value, interval in zip(steps, h[3:]):
                limits(value, interval)
            result.append((p, raw+"→"+actual, r, y, m, k, k-y))
        n, cover, uk, lock, keep, d = (x[f] for f in ("N", "C", "UK", "Ulock", "L4_keep", "L4_actual"))
        parts = (n-cover, cover-uk, uk-lock, lock-keep, keep-d)
        check(sum(parts) == n-d and min(parts) >= 0, "five terms")
        chain.append((p, n, cover, uk, lock, keep, d, " + ".join(map(str, parts)), n-d,
                      x["U1"], d-x["U1"]))
    return panels, result, chain


def e6_archive(path, data, panels):
    raw = pinned(path, E6)
    z = zipfile.ZipFile(io.BytesIO(raw))

    def rows(name):
        with z.open(name) as file:
            stream = gzip.GzipFile(fileobj=file) if name.endswith(".gz") else file
            with io.TextIOWrapper(stream, encoding="utf8", newline="") as text:
                yield from csv.DictReader(text)

    registry = {r["record"]: r["sha256"] for r in rows("receipts/registry.csv")}
    for record in ("REAL_pred", "REAL_opened", "REAL_event"):
        link = "`" + record + "` SHA-256 `" if record == "REAL_pred" else "`" + record + "` `"
        digest = registry[record + ".json"]
        check((link + digest + "`").encode() in data["README.md"], "registry reference")
    check(sha(z.read("receipts/REAL_event.json")) == registry["REAL_event.json"], "event receipt")
    members = {p: set() for p in PANELS}
    for r in rows("roster.csv"):
        if r["split"] == "REAL":
            for p in members:
                if p in r["panel"].split("|"):
                    members[p].add(r["key"])
    keys = members["U350"]
    check(members["U279"] < keys, "E6 subset")
    alarms = {}
    for r in rows("alarm/alarms.csv.gz"):
        k = r["key"]
        if (k in keys and (r["split"], r["arm"], r["smooth"], r["alpha"]) ==
                ("REAL", "M2", "Bi", "0.1")):
            check(k not in alarms, "E6 duplicate")
            alarms[k] = r
    check(alarms.keys() == keys, "E6 missing alarms")
    events, reached = defaultdict(dict), defaultdict(set)
    fields = ("C", "P", "A", "B", "C_lock", "D")
    for r in rows("alarm/events.csv.gz"):
        k, e = r["key"], r["eid"]
        if k in keys and r["split"] == "REAL":
            check(e not in events[k], "duplicate event")
            events[k][e] = (r["length_bin"] == "long", {f for f in fields if r[f] == "1"})
    for r in rows("local/near.csv.gz"):
        if r["key"] in keys and r["split"] == "REAL" and r["arm"] == "L4_RAW" and r["reachable11"] == "1":
            reached[r["key"]].add(r["eid"])
    for p, group in members.items():
        total = Counter(files=len(group))
        for k in group:
            a, ev, reach = alarms[k], events[k], reached[k]
            check(len(ev) == int(a["N"]) and reach <= ev.keys(), "event roster")
            long = {e for e, (flag, _) in ev.items() if flag}
            hits = {f: {e for e, (_, flags) in ev.items() if f in flags} for f in fields}
            check(reach & long == hits["B"] & long, "L4 conditional saturation")
            total.update(tp=int(a["tp"]), fp=int(a["fp"]), tp11=int(a["tp11"]),
                         boxes=int(a["tp11"]) + int(a["fp11"]), N=len(ev)-len(long),
                         C=len(hits["C"]-long), P=len(hits["P"]-long), L4_keep=len(reach-long))
            for fam, before, after in (("DONLY", "A", "C_lock"), ("L4", "B", "D")):
                total[fam+"_raw"] += len(hits[before]-long)
                total[fam+"_actual"] += len(hits[after]-long)
                total[fam+"_lostL"] += len((hits[before] & long) - hits[after])
            check(len(ev)-len(long) == int(a["short"]) and
                  len(hits["C"]-long) == int(a["shortC"]) and
                  len(hits["P"]-long) == int(a["shortP"]), "event counts")
        check(all(panels[p][f] == v for f, v in total.items()), "public E6 anchor")
    z.close()
    print("E6: registry, alarm totals, actual hits, long losses and conditional L4 keep identity")


def table(header, rows):
    def line(values):
        return "|" + "|".join(map(str, values)) + "|"
    return "\n".join([line(header), line(["---"]*len(header)), *map(line, rows)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path, help="both ZIPs and both sidecars")
    parser.add_argument("--e1", type=Path, help="folder with roster.csv, curves.sha256, scores_official.csv")
    parser.add_argument("--e6", type=Path, help="vit_parallel2_results.zip")
    parser.add_argument("--basic-metrics", type=Path, help="upstream basic_metrics.py, hash only")
    parser.add_argument("--check", action="store_true", help="check the note instead of printing its tables")
    args = parser.parse_args()
    read, cap = (bundle(args.release, name) for name in ("readout01", "capacity01"))
    summary, contrasts = readout(read)
    panels, family, chain = capacity(cap)
    upstream_tables(read, cap, summary, panels)
    if args.e1:
        historical(args.e1, read, summary)
    if args.e6:
        e6_archive(args.e6, cap, panels)
    if args.basic_metrics:
        pinned(args.basic_metrics, METRIC)
        print("TSB-AD: basic_metrics.py SHA-256")
    report = "\n\n".join([
        START,
        "**表 1　短件漏失分解。U₁ 與 D−U₁ 僅供旁支比較。**",
        table(["面板", "N", "覆蓋", "U_K", "鎖主峰", "L4 保長", "D", "五項差額", "N−D", "U₁", "D−U₁"], chain),
        "**表 2　按種子族核對合法位移和保長。單位為相異短事件。**",
        table(["面板", "對照", "原位", "精修", "合法上限", "保長上限", "保長上限減精修"], family),
        "**表 3　VUS-PR 差值，單位為百分點。最後一欄僅轉錄原機區間。**",
        table(["面板", "對比", "均值重算", "原機 95% 區間"], contrasts),
        END])
    if args.check:
        note = (HERE / "CONTROLS_AUDIT.md").read_text(encoding="utf8")
        check(note.count(START) == note.count(END) == 1 and report in note, "note tables")
    else:
        print(report)
    print("Verified public arithmetic only. No private graph, native metric or bootstrap replay.")
    print("Optional checks skipped:", ", ".join(k for k in ("e1", "e6", "basic_metrics")
                                                if getattr(args, k) is None) or "none")


if __name__ == "__main__":
    try:
        main()
    except CheckError as exc:
        sys.exit("BLOCK: " + str(exc))
    except Exception as exc:
        sys.exit("BLOCK: " + type(exc).__name__)
