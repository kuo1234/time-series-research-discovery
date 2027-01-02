"""Read-only reconciliation of the published summaries. No lab imports or resampling."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SHA = "35b5600118e16d45c065edee7ad1db31c488f40b22e8bac0fb86a2488c2fae7d"
IMPL = "046e0045e9f78ff18f6f0fa51c20ad18968ba8876c38ab627daec335ce198185"
METHODS = {"N0", "M2", "B0_old", "B0_new"}
DIRECTIONS = {"NONE", "F", "Bi", "CAP240"}
ALPHAS = ("0.1", "0.01", "0.001")
CELL = "key method smooth alpha merged"
PAIR = "scope metric weight unit seed smooth left_method right_method rule merged type alpha width"
ARMS = ("N0", "M2")


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def key(row, columns):
    return tuple(row[c] for c in columns.split())


def index(rows, cols):
    table = {}
    for r in rows:
        k = key(r, cols)
        assert k not in table, k
        table[k] = r
    return table


def near(a, b):
    assert abs(float(a) - float(b)) < 1e-9, (a, b)


def read(z, name):
    with z.open(name) as f:
        data = gzip.GzipFile(fileobj=f) if name.endswith(".gz") else f
        with io.TextIOWrapper(data, encoding="utf8", newline="") as stream:
            yield from csv.DictReader(stream)


def check_archive(z):
    def meta(n):
        return json.loads(z.read(n + ".json"))

    sums = {line[66:]: line[:64] for line in z.read("SHA256SUMS").decode().splitlines()}
    assert len(z.namelist()) == 49 and set(z.namelist()) == set(sums) | {"SHA256SUMS"}
    assert all(digest(z.read(n)) == v for n, v in sums.items())
    code = "".join(sums[n] for n in sorted(sums) if n.startswith("code/"))
    assert digest(code.encode()) == IMPL
    assert z.read("protocol.json") == (ROOT.parent / "protocol.json").read_bytes()
    f, seal = meta("freeze"), meta("pred_seal")
    assert f["protocol"] == sums["protocol.json"] and f["seals"] == meta("protocol")["input"]
    assert f["plan"] == "160ce69cc8974f44d693905e8699e7a142f9a519"
    assert all(sums["code/" + n] == v for n, v in f["code"].items())
    assert seal["freeze"] == sums["freeze.json"] and seal["receipts"] == sums["receipts.csv"]
    for name, extra in (("events", ""), ("replay", sums["historical.csv"])):
        phase = meta(name + "_freeze")
        assert phase["code"] == sums["code/" + name + ".py"]
        assert phase["token"] == digest((sums["pred_seal.json"] + phase["code"] + extra).encode())
        assert f["freeze"] < seal["time"] < phase["start"]
    agg = meta("aggregation_freeze")
    assert agg["code"] == sums["code/aggregate.py"] == next(read(z, "errors.csv"))["after"]
    assert agg["paired"] == sums["code/paired.py"]
    roster = {k: r for (k,), r in index(read(z, "roster.csv"), "key").items()}
    assert set(roster) == set(seal["files"]) == {f"u{i:04}" for i in range(1, 351)}
    assert len({r["input_sha256"] for r in roster.values()}) == 335
    assert Counter(r["source"] for r in roster.values() if r["overlap"] == "1") == f["seals"]["excluded_for_U279"]
    return roster


def scopes(r):
    return ["U350", "U279"] if r["overlap"] == "0" else ["U350"]


def rankings(z, roster):
    with (ROOT.parents[1] / "eva350_review/evidence/keys.csv").open() as f:
        old = index(csv.DictReader(f), "key")
    scores = index(read(z, "direct_per_file.csv"), "key method smooth")
    assert len(scores) == 5600
    errors = []
    for (k, m, s), r in scores.items():
        assert m in METHODS and s in DIRECTIONS and r["status"] == "OK"
        for col in ("T", "w", "source", "overlap"):
            assert r[col] == roster[k][col] == old[k,][col]
        assert 0 <= float(r["vus"]) <= 1
        if s == "NONE":
            near(r["vus"], old[k,][{"M2": "AF", "B0_new": "B0"}.get(m, m)])
            if m in ARMS:
                near(r["historical"], r["replay"])
                near(r["replay"], r["vus"])
                errors.append(abs(float(r["historical"]) - float(r["replay"])))
        if s == "CAP240" and int(r["T"]) // 100 <= 240:
            near(r["vus"], scores[k, m, "Bi"]["vus"])
    assert len(errors) == 700
    print("NONE historical/replay", len(errors), max(errors))
    return scores


def alarms(z, roster):
    rec = index(read(z, "receipts.csv"), CELL)
    assert len(rec) == 39200
    totals, primary = defaultdict(Counter), {}
    seen = set()
    for r in read(z, "alarms.csv.gz"):
        ident = k, m, s, a, merged = key(r, CELL)
        assert ident not in seen and m in METHODS and s in DIRECTIONS
        seen.add(ident)
        assert merged in ("0", "1") and (a in ALPHAS or (a, merged) == ("K", "0"))
        assert r["rule"] == ("matched_points" if a == "K" else "fixed")
        assert key(r, "source T overlap") == key(roster[k], "source T overlap")
        receipt = rec[ident]
        assert receipt["H_sha"] == rec[k, m, s, "0.1", "0"]["H_sha"]
        assert receipt["raw_sha"] == rec[k, m, "NONE", "0.1", "0"]["H_sha"]
        assert key(receipt, "threshold constant K") == key(r, "threshold constant K")
        cols = ("TP FP FN covered repeated events peak alerts inside outside normal_points "
                "normal_n empty missed_all tp11 fp11 fn11 points T long_split split multi")
        d = {c: int(r[c]) for c in cols.split()}
        deg = [int(x) for x in r["events_per_alarm"].split(";") if x]
        assert len(deg) == d["alerts"] == d["tp11"] + d["fp11"]
        assert sum(deg) == d["TP"] == d["covered"] + d["repeated"]
        assert deg.count(0) == d["FP"] and sum(v > 1 for v in deg) == d["multi"]
        assert d["tp11"] + d["fn11"] == d["events"] == d["covered"] + d["FN"]
        assert d["points"] == d["inside"] + d["outside"] and d["normal_n"] == 0
        if a == "K":
            assert d["points"] == float(r["K"]) == float(rec[k, "N0", s, a, "0"]["K"])
            if m == "N0":
                cols = "mask_sha bounds_sha peak_sha"
                assert key(receipt, cols) == key(rec[k, m, s, "0.1", "0"], cols)
        if s == "Bi" and merged == "0" and a in ("K", "0.1") and m in ARMS:
            primary[k, m, a] = (d, deg)
        for sc in scopes(r):
            for src in (r["source"], "ALL"):
                totals[sc, src, m, s, a, merged].update(d)
    assert seen == set(rec)
    risks = index(read(z, "risk.csv"), "scope source method smooth alpha merged")
    assert risks.keys() == totals.keys()
    for i, d in totals.items():
        assert all(int(risks[i][c]) == v for c, v in d.items()), i
    return risks, primary, rec


def check_f1(z, risks):
    table = index(read(z, "f1_by_source.csv"), "scope source method smooth merged type alpha")
    means = defaultdict(list)
    for (sc, src, m, s, merged, typ, a), r in table.items():
        if src == "ALL" or a == "max":
            continue
        base = risks[sc, src, m, s, a, merged]
        names = "TP FP FN" if typ == "author" else "tp11 fp11 fn11"
        assert key(base, names) == key(r, "tp fp fn")
        tp, fp, fn = map(int, key(r, "tp fp fn"))
        near(2 * tp / (2 * tp + fp + fn or 1), r["F1"])
        group = sc, src, m, s, merged, typ
        means[sc, "ALL", m, s, merged, typ, a].append(float(r["F1"]))
        if a == "0.1":
            values = {x: float(table[group + (x,)]["F1"]) for x in ALPHAS}
            ties = [x for x in ALPHAS if values[x] == max(values.values())]
            chosen = table[group + ("max",)]
            assert chosen["selected"] == ties[0] and chosen["all_ties"] == ";".join(ties)
            near(chosen["F1"], max(values.values()))
            means[sc, "ALL", m, s, merged, typ, "max"].append(max(values.values()))
    for i, values in means.items():
        assert len(values) == (23 if i[0] == "U350" else 21)
        near(table[i]["F1"], sum(values) / len(values))
    return table


def matching(graph):
    """Maximum cardinality by augmenting paths from the supplied event -> alarm IDs."""
    owner = {}

    def extend(event, visited):
        for alert in graph[event]:
            if alert not in visited:
                visited.add(alert)
                if alert not in owner or extend(owner[alert], visited):
                    owner[alert] = event
                    return True
        return False

    return sum(extend(i, set()) for i in range(len(graph)))


def events(z, roster, primary):
    details = index(read(z, "events.csv.gz"), "key alpha event_id")
    assert len(details) == 32616
    counts, caps, cases = defaultdict(Counter), Counter(), []
    for k, r in sorted(roster.items()):
        for a in ("0.1", "K"):
            n = primary[k, "N0", a][0]["events"]
            group = [details[k, a, str(i)] for i in range(n)]
            m2_graph = []
            for m in ARMS:
                d, deg = primary[k, m, a]
                graph = [[int(x) for x in e[m + "_ids"].split(";") if x] for e in group]
                freq = Counter(x for alerts in graph for x in alerts)
                if m == "M2":
                    m2_graph = graph
                assert not set(freq).difference(range(len(deg)))
                assert [freq[i] for i in range(len(deg))] == deg
                assert matching(graph) == d["tp11"]
                assert sum(int(e[m + "_P"]) for e in group) == d["peak"]
                cap = matching([g for e, g in zip(group, graph) if e["width"] != "long"])
                for sc in scopes(r):
                    caps[sc, m, a] += cap
            m2_degrees = primary[k, "M2", a][1]
            for e, g in zip(group, m2_graph):
                assert key(e, "source T overlap") == key(r, "source T overlap")
                ref = details[k, "0.1", e["event_id"]]
                assert key(e, "width gap N0_C N0_P N0_ids") == key(ref, "width gap N0_C N0_P N0_ids")
                c = Counter(N=1)
                for m in ARMS:
                    covered, exact = int(e[m + "_C"]), int(e[m + "_P"])
                    dist = e[m + "_distance"]
                    assert exact <= covered == int(bool(dist)) == int(bool(e[m + "_ids"]))
                    assert exact == int(bool(dist) and float(dist) == 0)
                    c[m + "_C"], c[m + "_P"] = covered, exact
                c["common"] = c["N0_C"] * c["M2_C"]
                for flag in ("P", "C"):
                    state = ("neither", "loss", "gain", "both")[2 * c["M2_" + flag] + c["N0_" + flag]]
                    assert state == e[flag + "_transition"]
                    c[flag + "_" + state] = 1
                cause = "unchanged"
                if e["P_transition"] in ("loss", "gain"):
                    cause = "wrong_peak" if c["common"] else "uncovered"
                    winner = "N0" if c["P_loss"] else "M2"
                    c[winner + "_unique_" + cause] = 1
                assert cause == e["cause"]
                if e["width"] == "one" and e["P_transition"] != "neither":
                    cases.append(dict(e, M2_events_per_intersecting_alarm=";".join(str(m2_degrees[i]) for i in g)))
                widths = [e["width"], "all"]
                if e["width"] != "long":
                    widths.extend(["short", "isolated" if e["gap"] == "isolated" else "dense"])
                for sc in scopes(r):
                    for src in (r["source"], "ALL"):
                        for w in widths:
                            counts[sc, src, a, w].update(c)
    es = index((r for r in read(z, "event_summary.csv") if r["smooth"] == "Bi"
                and r["merged"] == "0" and r["alpha"] in ("0.1", "K")), "scope source alpha width")
    for i, row in es.items():
        if i[-1] in ("near", "mid"):
            continue
        assert int(row["N"]) == counts[i]["N"]
        assert all(int(row[col]) == v for col, v in counts[i].items()), i
    for r in read(z, "dense.csv"):
        if r["source"] == "ALL" and r["merged"] == "0":
            assert int(r["capacity"]) == caps[key(r, "scope method alpha")]
    for r in read(z, "peak_swap.csv"):
        if r["alpha"] == "0.1":
            q = es[key(r, "scope source alpha width")]
            assert r["C"] == q[r["method"] + "_C"]
            assert int(r["P"]) == int(q[r["method"] + "_P"]) + int(r["gain"]) - int(r["loss"])
    return es, cases


def check_history(z, dirs, roster, scores, rec, risks):
    """Optional cross-release comparison with the original public tables."""
    eva, t01, t02, u = dirs
    files = [eva / n for n in ("roster.csv", "scores_official.csv", "result.json", "windows.csv")]
    files += [t01 / "tables/vus_per_file.csv.gz", t02 / "tables/vus_per_file.csv", t01 / "SEAL_pred.json"]
    freeze = json.loads(z.read("freeze.json"))
    assert all(digest(p.read_bytes()) == freeze["inputs"][p.name] for p in files)
    assert digest((u / "code/u_aggregate.py").read_bytes()) == freeze["dependencies"]["u_aggregate.py"]

    def rows(path):
        with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf8") as f:
            yield from csv.DictReader(f)

    names = {r["file"]: r["key"] for r in rows(files[0])}
    assert len(names) == 350 and set(names.values()) == set(roster)
    for r in rows(files[1]):
        for m, col in (("M2", "AF"), ("B0_new", "B0")):
            near(scores[names[r[""]], m, "NONE"]["vus"], r[col])
    for r in rows(files[3]):
        assert r["w"] == roster[names[r["file"]]]["w"]
    found = set()
    for r in rows(files[4]):
        if r["metric"] == "VUS-PR" and r["arm"] in ("B0", "N0"):
            m = "N0" if r["arm"] == "N0" else "B0_old"
            i = (r["key"], m, "NONE" if r["direction"] == "none" else r["direction"])
            near(scores[i]["vus"], r["value"])
            found.add(i)
    assert len(found) == 2100
    for r in rows(files[5]):
        for m, col in (("N0", "N0_CAP240"), ("B0_old", "B0_CAP240")):
            near(scores[r["key"], m, "CAP240"]["vus"], r[col])
            found.add((r["key"], m, "CAP240"))
    assert len(found) == 2800
    hits = set()
    for r in rows(u / "receipts.csv"):
        if r["method"] == "N0":
            i = key(r, "key method direction alpha") + ("0",)
            assert key(rec[i], "H_sha mask_sha peak_sha") == key(r, "H_sha256 mask_sha256 peaks_sha256")
            assert key(roster[r["key"]], "input_sha256 file_sha256") == key(r, "input_sha256 file_sha256")
            hits.add(i)
    assert len(hits) == 2100
    checked = set()
    for r in rows(u / "risk.csv"):
        if r["method"] == "N0":
            i = key(r, "scope dataset method direction alpha") + ("0",)
            cols = "TP FP FN alerts covered events repeated peak inside outside normal_points tp11 fp11 fn11"
            assert key(risks[i], cols) == key(r, cols)
            checked.add(i)
    assert len(checked) == 276
    print("Cross-release checks passed for Eva, T01, T02, U")


def check_pairs(z, roster, scores, f1, risks, es):
    # Direct comparison rows, preserving original CI endpoints. No simulation.
    pairs = index(read(z, "direct_pairs.csv"), PAIR)
    assert len(pairs) == 11730
    sources = {sc: sorted({r["source"] for r in roster.values() if sc in scopes(r)})
               for sc in ("U350", "U279")}
    decision = {}
    for row in read(z, "decision.csv"):
        if row["claim"] == "FN_GUARD":
            continue
        row["seed"] = str(int(float(row["seed"])))
        i = key(row, PAIR)
        p = pairs[i]
        for col in ("delta", "left", "right", "lo", "hi", "drop_min", "drop_max"):
            near(row[col], p[col])
        assert row["status"] == p["status"]
        decision[i] = row
    assert len(decision) == 58
    drops = defaultdict(dict)
    for row in read(z, "drop_one.csv"):
        i = key(row, PAIR)
        if i in decision:
            src = row["dropped_source"]
            assert src not in drops[i]
            drops[i][src] = float(row["delta"])
    rates = {"FP_rate": ("FP", "T"), "outside_rate": ("outside", "normal_points"),
             "FN_rate": ("FN", "events"), "missed_rate": ("missed_all", "n")}
    for i, r in decision.items():
        sc, metric, s, typ, a, width = key(r, "scope metric smooth type alpha width")
        assert set(drops[i]) == set(sources[sc])
        scale = 10000 if metric == "FP_rate" else 100
        by_source = {}
        for m in ARMS:
            def values(src):
                if metric == "VUS":
                    vs = [float(scores[k, m, s]["vus"]) for k, q in roster.items()
                          if q["source"] == src and sc in scopes(q)]
                    return math.fsum(vs), len(vs)
                if metric == "F1":
                    return float(f1[sc, src, m, s, "0", typ, a]["F1"]), 1
                if metric in rates:
                    q = risks[sc, src, m, s, a, "0"]
                    return tuple(int(q[x]) for x in rates[metric])
                assert metric in ("CN", "PN")
                q = es[sc, src, a, width]
                return int(q[m + "_" + metric[0]]), int(q["N"])

            by_source[m] = {src: values(src) for src in sources[sc]}

        def pooled(m, omit=None):
            numerators, denominators = zip(*(v for src, v in by_source[m].items() if src != omit))
            return math.fsum(numerators) / sum(denominators)

        for m, side in (("M2", "left"), ("N0", "right")):
            near(r[side], pooled(m) * (10000 if metric == "FP_rate" else 1))
        near(r["delta"], scale * (pooled("M2") - pooled("N0")))
        for src, v in drops[i].items():
            near(v, scale * (pooled("M2", src) - pooled("N0", src)))
        near(r["drop_min"], min(drops[i].values()))
        near(r["drop_max"], max(drops[i].values()))
        sign = -1 if metric in rates else 1
        conservative = ("hi", "drop_max") if sign == -1 else ("lo", "drop_min")
        if float(r["n_valid"]) < 10000 or float(r["effective_sources"]) < 2:
            status = "INSUFFICIENT"
        elif sign * float(r["delta"]) <= 0:
            status = "NOT_MET"
        elif min(sign * float(r[c]) for c in conservative) > 0:
            status = "STABLE_REDUCTION" if sign == -1 else "STABLE_GAIN"
        else:
            status = "INCONCLUSIVE"
        assert status == r["status"], i
    print("Decision rows and source deletions", len(decision), sum(map(len, drops.values())))
    return decision, sources


def export(folder, decision, sources, f1, risks, es, cases):
    folder.mkdir(parents=True, exist_ok=True)

    def save(name, rows, cols):
        with (folder / (name + ".csv")).open("w", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, cols.split(), extrasaction="ignore", lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)

    save("paired", decision.values(),
         "scope claim metric rule alpha width unit left left_lo left_hi right right_lo right_hi "
         "delta lo hi drop_min drop_max worst effective_sources n_valid status guard")
    save("single", cases, "key source overlap alpha event_id gap P_transition cause N0_distance "
         "M2_distance M2_events_per_intersecting_alarm")
    records = []
    for sc, names in sources.items():
        for src in ["ALL"] + names:
            row = dict(scope=sc, source=src)
            for m in ARMS:
                f = f1[sc, src, m, "Bi", "0", "author", "max"]
                row[m + "_F1max"] = f["F1"]
                row[m + "_alpha"] = f["selected"]
                row[m + "_match"] = f1[sc, src, m, "Bi", "0", "match", "max"]["F1"]
            row["delta_F1_pp"] = round(100 * (float(row["M2_F1max"]) - float(row["N0_F1max"])), 6)
            left, right = (risks[sc, src, m, "Bi", "0.1", "0"] for m in ("M2", "N0"))
            row["files"] = left["n"]
            for name in ("FP", "outside", "points", "inside", "FN", "missed_all", "tp11", "TP"):
                row["delta_" + name] = int(left[name]) - int(right[name])
            records.append(row)
    save("sources", records, " ".join(records[0]))
    save("short", (r for r in es.values() if int(r["N"]) and r["width"] in ("one", "two60", "short")),
         "scope source alpha width N N0_C M2_C C_both C_gain C_loss N0_P M2_P P_both P_gain P_loss "
         "M2_unique_uncovered M2_unique_wrong_peak N0_unique_uncovered N0_unique_wrong_peak")


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so all assertions are active")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--export", type=Path)
    parser.add_argument("--history", nargs=4, metavar=("EVA", "T01", "T02", "U"), type=Path)
    args = parser.parse_args()
    assert digest(args.archive.read_bytes()) == SHA
    with zipfile.ZipFile(args.archive) as z:
        roster = check_archive(z)
        scores = rankings(z, roster)
        risks, primary, rec = alarms(z, roster)
        f1 = check_f1(z, risks)
        es, cases = events(z, roster, primary)
        decision, sources = check_pairs(z, roster, scores, f1, risks, es)
        if args.history:
            check_history(z, args.history, roster, scores, rec, risks)
        if args.export:
            export(args.export, decision, sources, f1, risks, es, cases)
    print("OK. Published intervals retained. No model, scoring engine or resampling run.")


if __name__ == "__main__":
    main()
