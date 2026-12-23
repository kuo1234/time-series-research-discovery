"""Verify the public U release and copy submitted cells. No inference or metric estimation."""
import argparse
import csv
import hashlib
import io
import json
import re
from itertools import product
from pathlib import Path
from zipfile import ZipFile

SHA = "827686e2c8611a09f6181c614906a0f8733c034b5cd567415ff287b4e4ac4346"
PLAN = Path(__file__).resolve().parents[1]
ALPHAS = ("0.1", "0.01", "0.001")
WIDTHS = ("one", "two60", "long", "short", "all")
METHODS = ("N0", "N1", "N2", "N4", "N6", "V2")
ARMS = [(m, "0" if m in ("N0", "N1", "V2") else "26011", d)
        for m in METHODS for d in ("F", "Bi")]
SCOPES = ("U350", "U279")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def table(z, name, fields):
    rows = {}
    reader = csv.DictReader(io.StringIO(z.read(name + ".csv").decode("utf-8"), newline=""))
    require(len(reader.fieldnames) == len(set(reader.fieldnames)), name)
    for row in reader:
        key = tuple(row[c] for c in fields.split())
        require(key not in rows and None not in row and None not in row.values(), (name, key))
        rows[key] = row
    return rows


def write(dest, name, rows):
    with (dest / (name + ".csv")).open("x", encoding="utf-8", newline="") as out:
        writer = None
        for row in rows:
            if writer is None:
                writer = csv.DictWriter(out, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
        require(writer is not None, name)


def check_release(z):
    manifest = z.read("SHA256SUMS").decode().splitlines()
    members = z.namelist()
    require(len(members) == len(set(members)) == len(manifest) + 1 == 54, "inventory")
    require(set(members) == {line[66:] for line in manifest} | {"SHA256SUMS"}, "files")
    for line in manifest:
        require(sha(z.read(line[66:])) == line[:64], line[66:])
    for name in ("protocol.json", "ceiling.py", "test_ceiling.py"):
        src = name if name == "protocol.json" else "code/" + name
        require(z.read(src) == (PLAN / name).read_bytes(), src)
    for name in ("protocol.json", "tsb_score.py", "upstream.sha256", "lab_check.py"):
        require(z.read("code/tsb_ad/" + name) == (PLAN.parent / name).read_bytes(), name)
    freeze = json.loads(z.read("freeze.json"))
    checks = json.loads(z.read("checks.json"))
    require(freeze["plan_commit"] == checks["plan_commit"] ==
            "8ba1ceadad5bcae5bcb9d6b5da3d1d836fbf08ad", "revision")
    plan = json.loads(z.read("protocol.json"))
    for filename in ("protocol.json", "ceiling.py", "test_ceiling.py"):
        require(sha((PLAN / filename).read_bytes()) == freeze[filename.split(".")[0] + "_sha256"],
                filename)
    require(freeze["tsb_upstream"] == plan["upstream"], "TSB source")
    for key in ("tri", "neural", "tri_v2"):
        require(freeze["code"][key] == plan["lab_sources"][key], key)
    require(freeze["code"]["runner_sha256"] ==
            sha((PLAN.parents[1] / "paper11_benchmark/run.py").read_bytes()), "PAPER11 runner")
    require(freeze["dataset_zip_sha256"] == plan["roster"]["dataset_zip_sha256"], "source record")
    for file, field in [("inputs.csv", "inputs_csv_sha256"), ("roster_private.csv", "roster_sha256"),
                        ("truth.jsonl", "truth_jsonl_sha256")]:
        require(checks["private_sha256"][file] == freeze["roster"][field], file)
    public_edits = {n for n, v in checks["original_scripts_sha256"].items()
                    if sha(z.read("code/" + n)) != v}
    require(public_edits == {"start_hostB.sh", "start_scoring.sh", "u_bundles.py",
                             "u_bundles_run.sh", "u_predict_env.sh"}, "exported scripts")
    require(checks["private_sha256"]["freeze.json"] == sha(z.read("freeze.json")), "freeze")
    require(checks["prediction"]["weights"] == freeze["code"]["weights"], "weights")
    require(checks["prediction"]["selection"]["sha256"] == checks["private_sha256"]["selection.json"],
            "selection")
    selection = checks["prediction"]["selection"]
    require(selection["cap"] == freeze["call_cap"] is None, "budget")
    require(selection["sources"] == freeze["candidate_sources"] == plan["peaks"]["mandatory"],
            "candidate sources")
    require(checks["prediction"]["registry_sha256"] == freeze["code"]["registry_sha256"], "registry")
    require(checks["decision"] == json.loads(z.read("decision.json")), "decision copy")
    for folder, key in (("official/", "official_sha256"), ("", "tables_before_ceiling")):
        for file, digest in checks[key].items():
            require(sha(z.read(folder + file)) == digest, file)
    require(not table(z, "errors", "key"), "submitted error")
    print("Package and frozen references OK")


def check_roster(z, official_list):
    roster = table(z, "roster", "key")
    overlap = table(z, "overlap", "key")
    keys = [(f"u{i:04d}",) for i in range(1, 351)]
    require(list(roster) == keys, "official key order")
    if official_list:
        require(sha(official_list.read_bytes()) == json.loads(z.read("freeze.json"))["roster"]["list_sha256"],
                "official list hash")
        with official_list.open(encoding="utf-8", newline="") as f:
            for i, (row, source) in enumerate(zip(roster.values(), csv.DictReader(f), strict=True), 1):
                require(row["order"] == str(i) and row["dataset"] == source["file_name"].split("_")[1], i)
    require(set(overlap) == {k for k, r in roster.items() if r["overlap"] == "1"}, "exclusions")
    require({k for k, r in overlap.items() if r["status"] == "PARTIAL_ONLY"} ==
            {("u0044",), ("u0047",)}, "overlap erratum")
    for k, r in roster.items():
        require(r["status"] == "OK" and r["overlap"] in ("0", "1"), k)
        full = k in overlap and overlap[k]["status"] == "whole_or_subsegment"
        require(r["overlap_verified"] == ("1" if full else "0"), k)
        if k in overlap:
            require(r["dataset"] == overlap[k]["dataset"], k)
    scopes = {"U350": keys, "U279": [k for k in keys if roster[k]["overlap"] == "0"],
              "U281": [k for k in keys if roster[k]["overlap_verified"] == "0"]}
    require([len(s) for s in scopes.values()] == [350, 279, 281], "scope inventory")
    times = table(z, "time", "key method seed direction")
    receipts = table(z, "receipts", "key method seed direction alpha")
    require(set(times) == {k + a for k, a in product(keys, ARMS)}, "timing keys")
    require(set(receipts) == {(*k, alpha) for k, alpha in product(times, ALPHAS)}, "receipt keys")
    seen = {}
    for k, r in receipts.items():
        require(r["status"] == "PASS", k)
        for col in (c for c in r if c.endswith("_sha256")):
            v = r[col]
            if col == "H_sha256" and r["method"] == "V2":
                require(v == "", k)
                continue
            require(re.fullmatch(r"[0-9a-f]{64}", v), (k, col))
            if col not in ("segments_sha256", "peaks_sha256", "mask_sha256"):
                identity = k[:-1] if col == "H_sha256" else k[:1]
                require(seen.setdefault((identity, col), v) == v, (k, col))
    for arm in ARMS:
        if arm[0] == "V2":
            continue
        data = table(z, "official/Uni_" + "_".join(arm), "file")
        require(list(data) == keys, arm)
        for k, row in data.items():
            require(row["Time"] == times[k + arm]["Time"], k)
            require(all(-1e-12 <= float(v) <= 1 + 1e-12 for f, v in row.items() if f not in ("file", "Time")), k)
    print("Roster, receipts, official files and timing keys OK")
    return {s: ["ALL", *sorted({roster[k]["dataset"] for k in keys})] for s, keys in scopes.items()}


def project(z, groups, out):
    ids = "scope dataset method seed direction"
    metrics = table(z, "metrics", ids + " alpha metric")
    risk = table(z, "risk", ids + " alpha")
    events = table(z, "events", ids + " alpha width")
    room = table(z, "ceiling", "scope dataset width")
    short = table(z, "short_room", "scope")
    gates = table(z, "decision", "scope gate")
    pairs = table(z, "paired", "scope method seed direction ref_method ref_seed ref_direction metric")
    drops = table(z, "drop_one", "scope method seed direction ref_method ref_seed ref_direction metric removed")
    spec = json.loads(z.read("code/tsb_ad/protocol.json"))
    official = [("", k) for k in spec["rank"] + spec["oracle"]]
    cells = [*official, ("", "author_F1max"), ("", "match_F1max"),
             *product(ALPHAS, spec["fixed"] + ["author_F1", "match_F1"])]
    group_keys = [(s, g) for s in SCOPES for g in groups[s]]
    expected = {k + a + c for k, a, c in product(group_keys, ARMS, cells)}
    expected.update(("U281", g, *a, *c) for g, a, c in product(groups["U281"], ARMS, official)
                    if a[0] != "V2")
    require(set(metrics) == expected, "score keys")
    require(set(risk) == {(*k, *a, p) for k, a, p in product(group_keys, ARMS, ALPHAS)}, "risk keys")
    require(set(events) == {(*k, w) for k, w in product(risk, WIDTHS)}, "event keys")
    require(set(room) == {(*k, w) for k, w in product(group_keys, WIDTHS)}, "ceiling keys")
    comparisons = set()
    for s, (m, seed, d) in product(SCOPES, ARMS):
        for metric in ("VUS-PR", "author_F1max", "author_F1", "Standard-F1", "R-based-F1", "VUS-F"):
            fixed = metric not in ("VUS-PR", "author_F1max")
            if not fixed and m == "V2":
                continue
            refs = [("N0", "0", d)] if m != "N0" else []
            if m == "N2":
                refs.extend([("N1", "0", d), ("N6", "26011", d)])
            if fixed and m != "V2":
                refs.append(("V2", "0", d))
            if d == "Bi":
                refs.append((m, seed, "F"))
            comparisons.update((s, m, seed, d, *ref, metric) for ref in refs)
    require(set(pairs) == comparisons, "paired comparison grid")
    for k, row in pairs.items():
        require(row["n_total"] == row["n_common"] == k[0][1:], k)
        require(row["draws"] == row["draws_valid"] == "10000", k)
        require(row["missing_group"] == "False", k)
    require(set(drops) == {(*k, g) for k in pairs for g in groups[k[0]] if g != "ALL"}, "deletions")
    for k, m in metrics.items():
        expected_weight = "equal_dataset" if k[-1].startswith(("match_", "author_")) else "equal_file"
        require(m["weight"] == expected_weight, k)
        if (k[-2], k[-1]) in official:
            if k[2] == "V2":
                require(not m["value"] and m["NO_CURVE"] == m["n_total"], k)
            else:
                require(m["value"] and m["n_valid"] == m["n_total"], k)
        require(m["n_error"] == "0", k)
        if m["UNDEFINED"] != "0":
            require(k[-1] in ("Affiliation-F", "VUS-Precision"), k)
    for k, r in risk.items():
        e = events[(*k, "all")]
        for a, b in [("events", "N"), ("covered", "C"), ("peak", "P")]:
            require(r[a] == e[b], k)
        if k[1] != "ALL":
            for col in ("author_F1", "match_F1"):
                require(r[col] == metrics[(*k, col)]["value"], k)
    for (s, g, width), row in room.items():
        k = s, g, "N2", "26011", "Bi", "0.1"
        e, r = events[(*k, width)], risk[k]
        require([row[x] for x in ("N", "C", "P_N2", "alarms", "files")] ==
                [e["N"], e["C"], e["P"], r["alerts"], r["series"]], (k, width))
        require(int(row["P_N2"]) <= int(row["K_cand"]) == int(row["K_pool"])
                <= int(row["K_any"]) <= int(row["C"]) <= int(row["N"]), (s, g, width))
        require(row["send"] == row["multi"], (s, g, width))
    decision = json.loads(z.read("decision.json"))
    require(set(gates) == set(product(SCOPES, ("C", "D"))), "decision keys")
    require(decision["complete"] and decision["decision"] == "STOP_VIT", "decision")
    require(decision["vlm_calls"] == 0 and decision["vlm_status"] == "NOT_RUN", "VLM status")
    selection = json.loads(z.read("checks.json"))["prediction"]["selection"]
    require(str(selection["eligible"]) == str(selection["selected"]) == short["U350",]["send"],
            "selected alerts")
    for s in SCOPES:
        cap, brief = room[s, "ALL", "short"], short[s,]
        require(all(v == brief[c] for c, v in cap.items() if c not in ("dataset", "width")), s)
        d, c = gates[s, "D"], gates[s, "C"]
        require(all(c[f] == brief[f] for f in c if f in brief), s)
        require(c["status"] == brief["room"] == decision["C_" + s], s)
        require(d["status"] == decision["D_" + s], s)
        require(cap["P_U"] == cap["P_best"] and cap["ties"] == "U", s)
        require(all(float(d[f + "_n2"]) >= float(d[f + "_n0"])
                    for f in ("vus", "one_c", "two60_c")) and d["status"] == "PASS", s)
        require(int(c["gap"]) < int(c["needed"]) and c["status"] == "FAIL", s)
        require(c["K_long_guard_bound"] == c["K_cand"], s)
        for method, seed, tag in (("N0", "0", "n0"), ("N2", "26011", "n2")):
            key = s, "ALL", method, seed, "Bi"
            require(d["vus_" + tag] == metrics[(*key, "", "VUS-PR")]["value"], key)
            for width in ("one", "two60"):
                e = events[(*key, "0.1", width)]
                require((d[width + "_n"], d[width + "_c_" + tag]) == (e["N"], e["C"]), key)
    extra = table(z, "supplementary_decision", "scope gate")
    for gate in ("C", "D"):
        require(extra["U281", gate]["status"] == decision[gate + "_U281"], gate)
    for method, tag in (("N0", "n0"), ("N2", "n2")):
        cell = ("U281", "ALL", method, "0" if method == "N0" else "26011", "Bi", "", "VUS-PR")
        require(extra["U281", "D"]["vus_" + tag] == metrics[cell]["value"], cell)
    print("Score, risk, event, paired, deletion, ceiling and decision keys OK")

    def joined():
        for k, r in risk.items():
            if k[1] != "ALL" and k[2] not in ("N0", "N2", "V2"):
                continue
            row = dict(zip((ids + " alpha").split(), k))
            for field in ("VUS-PR", "AUC-PR", "author_F1max", "match_F1max", "author_F1",
                          "match_F1", "Standard-F1", "R-based-F1", "VUS-F"):
                alpha = "" if field.endswith("max") or field.endswith("-PR") else k[-1]
                m = metrics[(*k[:-1], alpha, field)]
                row[field] = m["value"]
                if field == "author_F1max":
                    row["selected_alpha"] = m["selected_alpha"]
            for col in ("series", "TP", "repeated", "tp11", "FP", "FN", "alerts", "outside",
                        "normal_points", "missed_all", "empty"):
                row[col] = r[col]
            for width in WIDTHS:
                e = events[(*k, width)]
                for field in ("N", "C", "P"):
                    row[width + "_" + field] = e[field]
            yield row

    write(out, "official", (r for r in metrics.values() if r["dataset"] == "ALL" and
                            r["mode"] in ("rank", "oracle") and r["method"] != "V2"))
    write(out, "methods", (r for r in joined() if r["dataset"] == "ALL"))
    write(out, "datasets", (r for r in joined() if r["dataset"] != "ALL" and
                            r["direction"] == "Bi" and r["alpha"] == "0.1"))
    write(out, "events", (r for r in events.values() if r["direction"] == "Bi" and
                          r["alpha"] == "0.1" and (r["dataset"] == "ALL" or r["method"] in ("N2", "V2"))))
    write(out, "paired", pairs.values())
    write(out, "drops", (r for r in drops.values() if r["method"] == "N2" and r["ref_method"] == "N0"
                         and r["direction"] == r["ref_direction"] == "Bi"
                         and r["metric"] in ("VUS-PR", "author_F1max")))
    write(out, "room", room.values())
    write(out, "short_room", short.values())
    write(out, "gates", [*gates.values(), *extra.values()])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--official-list", type=Path)
    args = p.parse_args()
    require(sha(args.archive.read_bytes()) == SHA, "release SHA-256")
    with ZipFile(args.archive) as z:
        check_release(z)
        groups = check_roster(z, args.official_list)
        args.dest.mkdir(exist_ok=False)
        project(z, groups, args.dest)


if __name__ == "__main__":
    main()
