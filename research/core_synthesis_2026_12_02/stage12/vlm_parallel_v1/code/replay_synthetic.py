"""Independently replay SYNTH section 4 for a complete, scored split (standard library only).

    python3 -B code/replay_synthetic.py dev
    python3 -B code/replay_synthetic.py confirm /path/to/extracted/package

The first form runs in the experiment root, after aggregation. Supply the extracted package
root as the second argument for a public replay. Checks table counts, paired fixed questions,
file-level risks, per-file VUS-PR means, mark counts and decision predicates. No signal, model,
or raw answer access. Technical errors over the limit or missing denominators abort the replay.
"""
from collections import defaultdict
import csv
import gzip
import json
import math
from pathlib import Path
from statistics import mean
import sys

if not __debug__ or len(sys.argv) not in (2, 3) or sys.argv[1] not in ("dev", "confirm"):
    raise SystemExit("Use unoptimized Python: replay_synthetic.py dev|confirm [package_root]")
s = sys.argv[1]
n = {"dev": 16, "confirm": 64}[s]
public = len(sys.argv) == 3
if public:
    p = Path(sys.argv[2])
    a = json.loads((p / "decision.json").read_bytes())["synthetic_dev" if s == "dev" else "confirm"]
else:
    p = Path("private/eval") / s
    a = json.loads((p / "agg.json").read_bytes())
    assert a["stage"] == s and a["exploratory"] == (s == "dev")

def rows(name):
    if public:
        name = name.removeprefix("pub_")
        if name in ("peaks.csv.gz", "ceiling.csv.gz"):
            name = name.removesuffix(".gz")
        if name == "counterfactual.csv":
            name = "synth/" + name
    file = p / name
    with (gzip.open(file, "rt", newline="") if name.endswith(".gz") else file.open(newline="")) as f:
        for r in csv.DictReader(f):
            if r["stage"] == s:
                yield r

def index(data, *fields):
    d = {}
    for r in data:
        k = tuple(r[f] for f in fields)
        assert k not in d
        d[k] = r
    return d

def num(v):
    x = float(v)
    assert x.is_integer()
    return int(x)

def total(data, key):
    return sum(num(r[key]) for r in data)

if not public:
    assert not list(rows("errors.csv"))
tech = index(rows("tech.csv"), "task", "denominator")
for t, count in [("R", 4*n), ("P", 2*n)]:
    for denom in ("fixed", "full_sequence"):
        r = tech[t, denom]
        size, errors = num(r["n_main"]), num(r["tech_fail"])
        expected = a[t]["preconditions"]["technical_failure"][denom]
        assert size == expected["n"] and errors == expected["fail"]
        if denom == "fixed":
            assert size == count
        assert size > 0 and errors * 50 <= size
        print(s, t, denom, "technical", errors, "/", size)

recomputed = {"R": {}, "P": {}}
def record(task, k, v, passed):
    expected = a[task]["conditions"][k]
    assert expected["ok"] == passed, (k, v, expected)
    if isinstance(v, list):
        assert v == expected["value"], (k, v, expected)
    else:
        assert math.isclose(v, expected["value"], abs_tol=1e-10), (k, v, expected)
    recomputed[task][k] = passed

r_pairs = defaultdict(list)
p_pairs = defaultdict(list)
for r in rows("pub_counterfactual.csv"):
    if r["task"] == "R" and num(r["pollution"]) == 0:
        r_pairs[r["pair_id"]].append(r)
    elif r["task"] == "P" and r["kind"] == "main":
        p_pairs[r["pair_id"]].append(r)
assert len(r_pairs) == 2*n and len(p_pairs) == n
ds = defaultdict(list)
for pair in r_pairs.values():
    normal, odd = sorted(pair, key=lambda r: num(r["expected_anomalous"]))
    assert [num(r["expected_anomalous"]) for r in (normal,odd)] == [0,1]
    d = num(odd["e"]) - num(normal["e"])
    assert all(num(r["q_equal"]) == 1 and num(r["d"]) == d for r in pair)
    ds["extra" if num(odd["has_peak"]) else "missing"].append(d)
for kind in ("extra", "missing"):
    values = ds[kind]
    assert len(values) == n
    score = mean((v > 0) + 0.5*(v == 0) for v in values)
    record("R", f"direction_score_{kind}>0.5", score, score > .5)
    record("R", f"mean_d_{kind}>0", mean(values), mean(values) > 0)
    print(kind, "score", score, "mean_d", mean(values), "tie", values.count(0))
good = wrong = both = 0
for pair in p_pairs.values():
    persistent, recovery = sorted(pair, key=lambda r:r["version"])
    assert persistent["version"] == "persistent" and recovery["version"] == "recovery"
    hit = recovery["category"] == "correct_add"
    good += hit
    wrong += num(persistent["add"])
    both += hit and persistent["choice"] == "none" and persistent["recovery"] == "no"
record("P", "recovery_correct>persistent_wrong", [good/n, wrong/n], good > wrong)
record("P", "pair_success>=1", both, both >= 1)
print("P fixed", good, wrong, both, "/", n)

methods = ("N0", "R", "R_vit", "R_perm")
vu = index((r for r in rows("pub_series.csv.gz") if r["method"] in methods and r["direction"] == "Bi"
            and r["metric"] == "VUS-PR" and r["mode"] == "rank"), "method", "key")
keys = {k for _, k in vu}
assert len(keys) == 8*n and len(vu) == len(keys)*4
valid = {k for k in keys if vu["N0",k]["status"] == "OK"}
assert len(valid) == 7*n
vs = {}
for m in methods:
    assert {k for k in keys if vu[m,k]["status"] == "OK"} == valid
    vs[m] = mean(float(vu[m,k]["value"]) for k in sorted(valid))
print("Bi VUS-PR", vs)
for m in ("N0", "R_vit", "R_perm"):
    record("R", f"VUS_PR_R-{m}>0", (vs["R"]-vs[m])*100, vs["R"] > vs[m])
risk = index((r for r in rows("pub_risk.csv") if r["level"] == "file" and r["alpha"] == "0.1"
              and r["method"] in {"R","N0"} and r["direction"] == "Bi"), "method", "key")
def totals(m):
    return [risk[m,k] for k in keys]
for met in ("FP", "outside", "FN"):
    delta = total(totals("R"),met) - total(totals("N0"),met)
    record("R", met + "_R-N0" + ("<0" if met == "FP" else "<=0"), delta, delta < 0 if met == "FP" else delta <= 0)
for b in ("one", "two60", "long"):
    assert total(totals("R"), b+"_N") == total(totals("N0"), b+"_N") > 0
    for met, name in (("C","covered"),("E","exact")):
        col = b+"_"+met
        delta = total(totals("R"),col) - total(totals("N0"),col)
        record("R", b+"_"+name+"_not_down", delta, delta >= 0)

ceiling = index((r for r in rows("pub_ceiling.csv.gz") if r["bin"] == "short"), "key")
peaks = index(rows("pub_peaks.csv.gz"), "method", "key")
assert len(ceiling) == len(keys)
assert total(ceiling.values(), "sent") == num(tech["P","full_sequence"]["n_main"])
cols = ("original","after_budget","all_candidates","any_position","covered","N")
for k in keys:
    chain = [num(ceiling[k,][v]) for v in cols]
    assert chain == sorted(chain)
    for m in ("P","P_same","P_count","P_all"):
        r = peaks[m,k]
        assert num(r["anchor_exact_lost"]) == 0
        assert chain[0] + num(r["new_distinct_short"]) == num(r["short_E"]) <= chain[1]
    assert num(peaks["P",k]["added"]) == num(peaks["P_same",k]["added"]) == num(peaks["P_count",k]["added"])
def peak(m, col):
    return total((peaks[m,k] for k in keys), col)
upper, pall = total(ceiling.values(),"after_budget"), peak("P_all","short_E")
print("short ceilings", {k:total(ceiling.values(),k) for k in cols})
record("P", "budget_ceiling>P_all_short_exact", [upper,pall], upper > pall)
for m in ("P_same","P_count"):
    x,y = peak("P","new_distinct_short"),peak(m,"new_distinct_short")
    record("P", "new_short_P>"+m, [x,y], x>y)
    x,y = peak("P","wasted"),peak(m,"wasted")
    record("P", "wasted_P<="+m, [x,y], x<=y)
for m in ("P","P_all","P_same","P_count"):
    print(m, {c:peak(m,c) for c in ("added","short_E","new_distinct_short","wasted","duplicate")})
for t in ("R","P"):
    failures = sorted(k for k,v in recomputed[t].items() if not v)
    assert recomputed[t].keys() == a[t]["conditions"].keys()
    assert failures == sorted(a[t]["failed"])
    assert a[t]["status"] == ("STOP_"+t if failures else "PASS")
    print(t, a[t]["status"], failures)
print("Independent synthetic gate replay OK")
