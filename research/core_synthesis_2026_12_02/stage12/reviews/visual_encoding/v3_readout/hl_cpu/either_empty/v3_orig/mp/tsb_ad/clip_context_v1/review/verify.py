"""Verify the pinned public release and export review tables. Python 3.10+, stdlib only.

This reads supplied records. It never imports release scripts, runs a detector,
recomputes TSB metrics, selects thresholds or draws new bootstrap samples.
"""
import argparse
import csv
import gzip
import io
import json
import math
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
SHA = "847af470bd15603a42bc8f587c27878a69827c02a8d255115afb2bd14505968e"
N, C, G, S = "N0", "ctx_flank", "ctx_center", "ctx_swap"
DIRS = ["F", "Bi"]
ALPHAS = ["0.1", "0.01", "0.001"]
MODELS = [N, G, C, S]


def check(ok, context):
    if not ok:
        raise ValueError(context)


def same(a, b):
    return math.isclose(float(a), float(b), abs_tol=1e-12, rel_tol=1e-12)


def tuples(row, cols):
    return tuple(row[k] for k in cols.split())


def index(rows, cols):
    result = {}
    for row in rows:
        key = tuples(row, cols)
        check(key not in result, ("duplicate", key))
        result[key] = row
    return result


def main(path, out):
    check(sha256(path.read_bytes()).hexdigest() == SHA, "unexpected release")
    out.mkdir(parents=True, exist_ok=False)

    def save(name, data, cols=None):
        data = list(data)
        with (out / name).open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, cols.split() if cols else list(data[0]),
                                    extrasaction="ignore", lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)

    with ZipFile(path) as z:
        def rows(name):
            with z.open(name) as file:
                raw = gzip.GzipFile(fileobj=file) if name.endswith(".gz") else file
                with io.TextIOWrapper(raw, encoding="utf-8-sig", newline="") as src:
                    yield from csv.DictReader(src)

        def load(name):
            return json.loads(z.read(name))

        manifest = [s.split("  ", 1) for s in z.read("SHA256SUMS").decode().splitlines()]
        members = z.namelist()
        check(len(members) == len(set(members)) == 96 and
              sorted(members) == sorted(["SHA256SUMS"] + [p for _, p in manifest]), "manifest")
        for digest, name in manifest:
            check(sha256(z.read(name)).hexdigest() == digest, name)
        freeze = load("freeze.json")
        check(load("u/release_gate.json")["freeze_sha256"] == sha256(z.read("freeze.json")).hexdigest(), "lock")
        for name, digest in freeze["plan"]["files_sha256"].items():
            check(sha256((HERE.parent / name).read_bytes()).hexdigest() == digest, name)
        for name, digest in freeze["code_sha256"].items():
            if name == "CONTRACT.md":
                continue  # Private brief, not part of this public check.
            source = z.read("code/" + name).replace(b"/[private]/", b"/private/")
            check(sha256(source).hexdigest() == digest, name)
        print("Release, 95 checksums, six plan files and public frozen sources verified.")

        hist = index((r for r in csv.DictReader((HERE.parents[1] / "u_final/review/evidence/methods.csv")
                      .read_text().splitlines()) if r["method"] == N and r["dataset"] == "ALL"),
                     "scope direction alpha")
        base = index(rows("u/n0_replay.csv"), "check scope direction alpha quantity")
        fixed = index(rows("u/n0_replay_reviewed.csv"), "check scope direction alpha quantity")
        check(len(base) == 422 and base.keys() == fixed.keys(), "history keys")
        missing = Counter()
        for key, rec in fixed.items():
            before = base[key]
            check(same(rec["this_round"], before["this_round"]) and rec["match"] == "1", key)
            kind, scope, direction, alpha, metric = key
            if kind == "history":
                prev = hist[scope, direction, alpha][metric]
                check(same(rec["this_round"], prev) and same(rec["reference"], prev), key)
                if not before["reference"]:
                    missing[metric] += 1
        print("N0 historical blanks verified against previous PR tables:", dict(missing))

        roster = list(rows("u/roster.csv"))
        keys = [r["key"] for r in roster]
        check(keys == [f"u{i:04}" for i in range(1, 351)], "roster order")
        scopes = {s: {r["key"] for r in roster if r[s] == "1"} for s in ("U350", "U279", "U281")}
        excl = sorted(scopes["U350"] - scopes["U279"])
        check(len(excl) == 71 and sorted(r["key"] for r in rows("u/overlap.csv")) == excl and
              sha256("\n".join(excl).encode()).hexdigest() == freeze["u"]["U279_exclude_keys_sha256"], "exclusions")
        check(scopes["U281"] == scopes["U279"] | {"u0044", "u0047"}, "sensitivity")
        expected = set(product(keys, MODELS, DIRS, ALPHAS))
        fields = "key method direction alpha"
        receipts = index((r for r in rows("receipts.csv") if r["kind"] == "U"), fields)
        risk = list(rows("u/risk.csv"))
        for row in risk:
            check(int(row["exact"]) <= int(row["tp11"]) <= min(int(row["covered"]), int(row["alerts"])),
                  ("one-to-one bounds", row["scope"], row["key"], row["method"]))
        file_risk = index((r for r in risk if r["level"] == "file"), fields)
        check(expected == receipts.keys() == file_risk.keys(), "threshold grid")
        for k, m, d, a in expected:
            rec = receipts[k, m, d, a]
            check(rec["status"] == "sealed" and int(float(rec["n_segments"])) ==
                  int(file_risk[k, m, d, a]["alerts"]), (k, m, d, a))
            for col, ref in (("token_sha256", (k, N, "Bi", "0.1")),
                             ("a_sha256", (k, m, "Bi", "0.1")), ("H_sha256", (k, m, d, "0.1"))):
                check(rec[col] and rec[col] == receipts[ref][col], (k, col))
        print("U roster and 8,400 keys with shared tokens and consistent a, H digests verified.")

        series = index(rows("u/series.csv.gz"), fields + " mode metric")
        undefined = Counter(r["metric"] for r in series.values() if r["status"] != "OK")
        check(len(series) == 92400 and not set(undefined) - {"VUS-Precision", "Affiliation-F"}, "series")
        for m, d in product(MODELS, DIRS):
            table = list(rows(f"u/official/Uni_{m}_{d}.csv"))
            check([r["file"] for r in table] == keys, (m, d))
            for r in table:
                for col in r.keys() - {"file", "Time"}:
                    mode = "rank" if col in ("AUC-PR", "AUC-ROC", "VUS-PR", "VUS-ROC") else "oracle"
                    record = series[r["file"], m, d, "", mode, col]
                    check(record["status"] == "OK" and same(record["value"], r[col]), (m, d, r["file"], col))
        print("Eight official tables match series. Non-OK rows:", dict(undefined))

        paired = list(rows("u/paired.csv"))
        details = load("decision.json")["U"]
        primary = ("U350", "U279")
        selected = index((r for r in paired if r["scope"] in primary and r["mode"] != "oracle"
                          and (r["method"], r["ref_method"], r["direction"]) == (C, N, "Bi")),
                         "scope metric")
        for scope in primary:
            report = details[scope]

            def delta(metric):
                return int(float(selected[scope, metric]["delta_count"]))

            r_ok = delta("FP") < 0 and delta("outside") <= 0 and delta("matchedK_FP") < 0
            check(report["R"]["ok"] == r_ok, ("R", scope))
            for name, item in report["L"]["items"].items():
                metric = name.replace("_covered", "_C").replace("_exact", "_E")
                value = delta(metric)
                passed = value <= 0 if name in ("FN", "missed_all") else value >= 0 and item["N"] > 0
                check(value == item["delta"] and passed == item["ok"], ("L", scope, name))
            check(all(item["ok"] for item in report["L"]["items"].values()) == report["L"]["ok"], scope)
            for name, metric in (("V", "VUS-PR"), ("F1", "author_F1max")):
                row = selected[scope, metric]
                ok = all(float(row[c]) > 0 for c in ("delta_pp", "lo_pp", "drop_min_pp"))
                check(row["complete"] == row["drop_all_finite"] == "True" and ok == report[name]["positive"],
                      (scope, name))
        print("V, F1, R, L flags agree with the submitted paired tables.")
        for r in paired:
            scope = r["scope"]
            if (scope not in ("U350", "U279") or (r["method"], r["ref_method"], r["direction"]) != (C, N, "Bi")
                    or r["metric"] not in ("VUS-PR", "author_F1max")):
                continue
            gate = details[scope]["V" if r["metric"] == "VUS-PR" else "F1"]
            check(all(same(gate[col], r[col]) for col in ("delta_pp", "lo_pp", "hi_pp", "drop_min_pp"))
                  and int(r["draws_valid"]) == 10000 and int(r["n_common"]) == len(scopes[scope]), r["metric"])
        save("paired.csv", (r for r in paired if r["metric"] in {
            "VUS-PR", "author_F1max", "match_F1max", "author_F1", "match_F1", "alerts", "FP", "outside", "FN",
            "matchedK_FP", "matchedK_outside", "matchedK_FN", "matchedK_short_C", "matchedK_short_E",
            "short_C", "short_E", "one_C", "one_E", "two60_C", "two60_E", "long_C", "long_E", "missed_all"} and r["method"] == C))
        save("risk.csv", (r for r in risk if r["level"] == "ALL"))
        save("by_source.csv", (r for r in risk if r["level"] == "group" and r["alpha"] == "0.1"
                               and r["direction"] == "Bi" and r["scope"] == "U350"),
             "group series method alerts FP outside FN shared_events merged_alarms one_N one_C one_E "
             "two60_N two60_C two60_E short_ex_new short_ex_lost short_ex_lost_peak_moved long_N long_C long_E")
        save("metrics.csv", (r for r in rows("u/metrics.csv") if
             r["metric"] in ("VUS-PR", "author_F1max", "match_F1max") and r["direction"] == "Bi"),
             "scope group method direction metric weight value n_total selected_alpha ties")
        save("sources.csv", (r for r in rows("u/drop_one.csv") if
             (r["method"], r["ref_method"], r["direction"]) == (C, N, "Bi") and
             r["metric"] in {"VUS-PR", "author_F1max", "matchedK_FP", "FP", "outside", "short_E", "short_C"}))

        # Audit the swap totals reported in the lab README by retaining the original width bins.
        swap = index(rows("u/swap_peaks.csv"), "key segments_from peaks_from")
        check(set(swap) == set(product(keys, (N, C), (N, C))), "swap grid")
        counts = "n_segments peaks_changed covered exact one_E two60_E short_E long_E short_ex_new short_ex_lost"
        totals = []
        for scope, subset in scopes.items():
            for seg, peak in product((N, C), repeat=2):
                record = dict(scope=scope, segments_from=seg, peaks_from=peak)
                for col in counts.split():
                    record[col] = sum(int(swap[k, seg, peak][col]) for k in subset)
                for k in subset:
                    r, ref = swap[k, seg, peak], file_risk[k, seg, "Bi", "0.1"]
                    check(r["mask_sha256"] == receipts[k, seg, "Bi", "0.1"]["mask_sha256"], k)
                    for col in ("alerts", "TP", "FP", "FN", "outside", "covered", "tp11"):
                        check(r[col] == ref[col], (k, seg, peak, col))
                    if seg == peak:
                        check(r["exact"] == ref["exact"] and r["peaks_changed"] == "0", k)
                check(record["exact"] == record["short_E"] + record["long_E"], "widths")
                totals.append(record)
        save("swap.csv", totals)
        mk = index(rows("u/matched_k.csv"), "key method direction side")
        check(set(mk) == set(product(keys, (C, G, S), DIRS, ("method", "ref"))), "K keys")
        for (k, m, d, side), row in mk.items():
            original = [int(file_risk[k, t, d, "0.1"]["alerts"]) for t in (m, N)]
            check(int(row["K"]) == min(original) == int(row["alerts"]), "K " + k)
            check(int(row["n_orig"]) == original[side == "ref"], "original " + k)
        for r in paired:
            if (r["method"], r["ref_method"], r["direction"]) != (C, N, "Bi"):
                continue
            if not r["metric"].startswith("matchedK_"):
                continue
            for side, estimate in (("method", "left_value"), ("ref", "right_value")):
                field = r["metric"].removeprefix("matchedK_")
                subtotal = sum(int(mk[k, C, "Bi", side][field]) for k in scopes[r["scope"]])
                check(same(subtotal, r[estimate]), (r["scope"], field, side))
        print("Fixed-segment identities and matched-K sizes and totals verified.")

        # Reconcile event flags against the submitted transition counts, without reading labels.
        events = defaultdict(dict)
        for r in rows("u/events.csv.gz"):
            if r["direction"] == "Bi" and r["alpha"] == "0.1" and r["method"] in (C, N):
                pair = events[r["key"], r["event_id"]]
                check(r["method"] not in pair, "duplicate event")
                pair[r["method"]] = r
        ledger = defaultdict(Counter)
        for (key, _), pair in events.items():
            c, n = pair[C], pair[N]
            check(c["width_bin"] == n["width_bin"] and c["width"] == n["width"], key)
            width = int(c["width"])
            b = "one" if width == 1 else "two60" if width <= 60 else "long"
            check(b == c["width_bin"], key)
            for col, short, transition in (("covered", "cov", "cover_transition"), ("exact", "ex", "exact_transition")):
                flag = ("neither", "new", "lost", "both")[2 * int(n[col]) + int(c[col])]
                check(c[transition] == flag and c["ref_" + col] == n[col], key)
                ledger[key][f"{b}_{short}_{flag}"] += 1
            if c["exact_transition"] == "lost":
                reason = "peak_moved" if c["covered"] == "1" else "no_alarm"
                check(c["lost_reason"] == reason, key)
                ledger[key][f"{b}_ex_lost_{reason}"] += 1
        for k in keys:
            rec = file_risk[k, C, "Bi", "0.1"]
            for col in rec:
                if col.startswith(("one_cov_", "one_ex_", "two60_cov_", "two60_ex_", "long_cov_", "long_ex_")):
                    check(int(rec[col]) == ledger[k][col], (k, col))
        for r in risk:
            if (r["level"], r["method"], r["direction"], r["alpha"]) != ("ALL", C, "Bi", "0.1"):
                continue
            totals = Counter()
            for k in scopes[r["scope"]]:
                totals.update(ledger[k])
            for col, count in totals.items():
                check(int(r[col]) == count, (r["scope"], col))
        print(f"Bi 0.1 event pairs matched to file and scope transitions: {len(events)}")

        m = defaultdict(list)
        for r in rows("synth/m_receipts.csv.gz"):
            if r["stage"] == "confirm":
                m[r["mkey"], r["query_idx"]].append(r)
        check(len(m) == 1024, "M query count")
        for ident, group in m.items():
            check(index(group, "method bank").keys() == set(product(MODELS, ("bank0", "bank1")))
                  and all(r["n_refs"] == "16" for r in group), ident)
            for column in ("query_img_sha256", "query_tok_sha256", "bank_centre_multiset_sha256"):
                check(len({r[column] for r in group}) == 1 and group[0][column], (ident, column))
        for split, size in (("dev", 256), ("confirm", 1024)):
            audit = index(rows(f"synth/audit/{split}/keys.csv.gz"), "key")
            check(len(audit) == size, split)
            for (k,), r in audit.items():
                check(r["token_sha256_replay"] == r["token_sha256_sealed"] and
                      r["x_sha256_ok"] == r["token_accepted"] == "1", k)
        print("M query/central-pixel digests and D audit receipts verified.")
        # Reconcile the lab's confirmation counts by the preassigned D0-D8 variants.
        variants = {r["key"]: r["variant"] for r in rows("synth/roster.csv") if r["stage"] == "confirm"}
        counts = "FP outside FN one_N one_C one_E two60_N two60_C two60_E short_C short_E long_C long_E".split()
        cases = defaultdict(Counter)
        full = {}
        seen = set()
        for r in rows("synth/risk.csv"):
            if (r["stage"], r["direction"], r["alpha"]) != ("confirm", "Bi", "0.1"):
                continue
            m = r["method"]
            if r["level"] == "ALL":
                full[m] = r
            if r["level"] == "file":
                pair = (r["key"], m)
                check(pair not in seen and variants[r["key"]] == r["variant"], pair)
                seen.add(pair)
                cases[r["variant"], m].update({col: int(r[col]) for col in counts})
        check(len(variants) == 1152 and seen == set(product(variants, MODELS)), "D keys")
        for m in MODELS:
            for col in counts:
                check(sum(cases[f"D{i}", m][col] for i in range(9)) == int(full[m][col]), (m, col))
        save("variants.csv", (dict(variant=v, method=m, **cases[v, m]) for v, m in sorted(cases)))
        save("mechanism.csv", (r for r in rows("synth/mechanism.csv") if r["stage"] == "confirm"
                               and r["scope"] in ("ALL", "scale")))
        save("synthetic.csv", (r for r in rows("synth/paired.csv") if r["stage"] == "confirm"
                               and r["method"] == C and r["direction"] == "Bi" and r["metric"] in {
                                   "VUS-PR", "author_F1max", "short_C", "short_E", "matchedK_FP",
                                   "matchedK_outside", "outside", "FP", "FN", "pulses_hit"}))
        print("Lab decision:", load("decision.json")["decision"])
        print("Latest test failures retained:", [r["name"] for r in rows("tests.csv")
                                                  if r["latest"] == "1" and r["status"] == "FAIL"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path, help="new directory for extracts")
    args = parser.parse_args()
    main(args.archive, args.out)
