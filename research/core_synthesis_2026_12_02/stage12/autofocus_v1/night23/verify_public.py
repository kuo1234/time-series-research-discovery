"""NIGHT23 aggregate verifier. Python 3.10+, NumPy 1.22+. Run without -O."""
import csv
import hashlib
import io
import json
import math
import re
import sys
import zipfile
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = "night23_results_v1/"
TABLES = ("join flow reasons capacity paid guard source controls jobs cost cache strata "
          "reference ranking clusters paired top alarm f1 phase dense transfer retrieval "
          "factorial contamination slate window_funnel context").split()
TEXT = ("README.md manifest.json locks.json environment.txt tests.txt commands.md "
        "decision.md verify_public.py").split()
FILES = set(TEXT) | {x + ".csv" for x in TABLES}
ALL, FULL, V = "All870", "Full822", "VUS-PR"
METRICS = (V, "AP", "Standard-F1")
PRIMARY = ("X23", "B23")
BASE = "J14 M2 R_FLOOR R22_TAIL R22".split()
NEW = ("X23 B23 C64 CA X64 B_C64 XA_R22 X_UP X_DOWN X_240 X_960 X_NOVETO X_MIN8 "
       "X_DISJOINT X_SHIFT X_TIME B_TIME X_SHUFFLE B_SHUFFLE").split()
POST = "clean_frame clean_local rotate_frame rotate_local".split()
ARMS = BASE + NEW + POST
ALARM = ["M2", "J14", "R_FLOOR", "R22_TAIL", *PRIMARY]
CELLS = [m + "/" + p for m in ("Bi", "CAP240") for p in ("0.1", "points", "boxes_points")]
F1 = dict(author=("edges", "empty", "missed"), one=("tp11", "fp11", "fn11"),
          point=("tp_points", "normal", "fn_points"))
CONTROLS = ["equal_" + s for s in ("uniform", "V", "ink", "early", "random")]
LOCAL = "O L0 LC1 L1 L23 order15 order30 swap order21 donor21 winboth restore21 transfer".split() + CONTROLS
POOLS = "geometry r win15 win30 either old21 slots fixed accepted paid_subset near".split()
LIMITS = "free long all cost strict strict_window".split()
S0 = "c9d9e86508701d0740e46eed1b0ae6eed27f662892fea91a98ca1a3a211e9df9"
P23 = "410d2c8182c9fc78dee321cc59dcf36a11112ca87b28f30c8cd432241f773d1f"
SEALED = {
    "P23": P23, "S0": S0,
    "S1": "0fb4890ae8f33231b9d893300233a85ad2d6ab3caba8c740f6169b8811280586",
    "S2": "a01afe0997f12644d21dfef85ef430a8b748e687c45c897daa9700a2ed564412",
    "LD": "6a7504145855baf1c881f5cb3e658dccb182fecb975187f78f2eb2f577ef37ee",
    "XB": "007efb9c24c2e203cfc9cbb1557f3fa70a4e527d84441b14f288035ca443b2b2",
    "truth": "eeb27cb9f32175bc8c17520e238e09cb6d731c75a5a9e9e9eca4fa61be3d8ad8",
    "location": "a52c9b457ab89ca0f06d57be6795a845122e1c57f230e88e8828a21ec911a131",
    "witness": "8091bf3efa01c11727fbde240d6788c3e1baf4d6f4057b2b01d3f1a5ff1cfe07",
    "alarm": "251a9c39cae063832ce834ee49adebabc15ef99b8fd271b15dc14c343d8fcdc7",
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def unique(items):
    out = dict(items)
    assert len(out) == len(items), "duplicate key"
    return out


def parse(blob):
    reader = csv.DictReader(io.StringIO(blob.decode("utf-8")), strict=True)
    header = reader.fieldnames
    assert header and len(header) == len(set(header))
    assert set("version panel arm scope units missing status".split()) <= set(header)
    forbidden = "key path private raw answer text prompt token_ids image filename record_id file_id position series coordinates witness marks"
    assert not set(forbidden.split()).intersection(k.lower().strip() for k in header)
    rows = list(reader)
    assert rows
    seen = set()
    for r in rows:
        assert None not in r and r["version"] == "23.1"
        assert 0 <= int(r["missing"]) <= int(r["units"]) > 0
        fields = tuple(r.values())
        assert fields not in seen
        seen.add(fields)
        if r["status"] == "OK":
            assert int(r["missing"]) == 0
        else:
            assert r["status"] in ("NA", "NOT_RUN", "INCOMPLETE", "TECHNICAL", "CAPACITY_LIMITED")
            assert r.get("reason") not in ("", "NA", None)
        for value in fields:
            assert value and ".." not in value and value.lower() not in ("nan", "inf", "infinity")
            assert re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_./:+-]*|-[0-9][0-9.eE+-]*", value)
            if value.startswith("-"):
                assert math.isfinite(float(value))
    return rows


def group(rows, fields):
    result = defaultdict(list)
    for row in rows:
        result[tuple(row[f] for f in fields.split())].append(row)
    return result


def index(rows, fields):
    return unique([(tuple(row[f] for f in fields.split()), row) for row in rows])


def check(row, **expected):
    for k, v in expected.items():
        if v is None:
            assert row[k] == "NA", k
        elif isinstance(v, (int, np.integer)):
            assert int(row[k]) == v, k
        else:
            assert math.isclose(float(row[k]), v, rel_tol=0, abs_tol=1e-10), k


def counts(rows, total):
    assert [int(r["group"]) for r in rows] == list(range(len(rows)))
    n = np.array([int(r["units"]) for r in rows])
    assert n.size and n.min() > 0 and n.sum() == total
    return n


@lru_cache(None)
def weights(m):
    return np.random.Generator(np.random.PCG64(16)).multinomial(m, [1 / m] * m, 10000)


def interval(n, x):
    m = len(n)
    assert m and x.shape == n.shape and np.isfinite(x).all()
    mean = x.sum() / n.sum()
    z = dict(mean=mean, equal=np.mean(x / n), units=n.sum(), sources=m)
    if m == 1:
        return dict(z, lo=None, hi=None, p=None, leave_min=None, leave_max=None, trim=None)
    w = weights(m)
    boot = (w * x).sum(1) / (w @ n)
    lo, hi = np.quantile(boot, [.025, .975], method="linear")
    omit = (x.sum() - x) / (n.sum() - n)
    keep = np.ones(m, bool)
    for j in np.argsort(-x, kind="stable")[:2]:
        if x[j] > 0:
            keep[j] = False
    return dict(z, lo=lo, hi=hi, p=(1 + np.count_nonzero(abs(boot - mean) >= abs(mean))) / 10001,
                leave_min=omit.min(), leave_max=omit.max(),
                trim=x[keep].sum() / n[keep].sum() if keep.any() else None)


def ranking(t, panels):
    by = index(t["ranking"], "panel arm")
    cache = index(t["cache"], "panel arm")
    assert t["ranking"][0]["panel"] == ALL
    assert set(by) == {(p, a) for p in panels for a in ARMS + ["ViT4TS"]}
    assert set(cache) == {(p, a) for p in panels for a in ARMS}
    dims = "panel arm reference metric"
    obj = index(t["paired"], dims)
    clusters = group(t["clusters"], dims)
    assert obj.keys() == clusters.keys()
    samples, totals = {}, {}
    for key, parts in clusters.items():
        p, a, ref, metric = key
        row = obj[key]
        n = counts(parts, int(row["units"]))
        if p in panels:
            assert n.sum() == panels[p]
        else:
            parent, tag = p.rsplit("_", 1)
            assert tag in ("Both", "Common") and n.sum() <= panels[parent] and metric == V
        assert np.array_equal(samples.setdefault(p, n), n)
        x = totals[key] = np.array([float(z["total"]) for z in parts])
        z = interval(n, x)
        equal = interval(np.ones(len(n), int), x / n)
        check(row, **z, equal_lo=equal["lo"], equal_hi=equal["hi"],
              source_wins=int((x > 0).sum()), source_ties=int((x == 0).sum()),
              source_losses=int((x < 0).sum()))
        for i, part in enumerate(parts):
            check(part, omit=(x.sum() - x[i]) / (n.sum() - n[i]) if len(n) > 1 else None)
            assert sum(int(part[f]) for f in ("wins", "ties", "losses")) == n[i]
        for f in ("wins", "ties", "losses"):
            check(row, **{f: sum(int(v[f]) for v in parts)})
        assert float(row["worst5"]) <= z["mean"] + 1e-10
    for (p, a, ref, metric), x in totals.items():
        if ref == "absolute":
            assert a in ARMS and metric in METRICS and (x >= 0).all() and (x <= samples[p] + 1e-9).all()
        elif ref == "contrast":
            assert metric == V
            u, v, w, z = [totals[p, name, "absolute", V] for name in ("X23", "X64", "CA", "C64")]
            expected = dict(XA_X64=u-v, CA_C64=w-z, XA_CA=u-w, X64_C64=v-z, interaction=u-v-(w-z))
            assert np.allclose(x, expected[a], rtol=0, atol=1e-10)
        else:
            diff = totals[p, a, "absolute", metric] - totals[p, ref, "absolute", metric]
            assert np.allclose(x, diff, rtol=0, atol=1e-10)
    assert len(samples[FULL]) == 23
    for p, n in panels.items():
        vit = by[p, "ViT4TS"]
        assert vit["status"] == "NOT_RUN" and int(vit["missing"]) == n
        for a in ARMS:
            r, c = by[p, a], cache[p, a]
            assert r["status"] == c["status"] == "OK" and int(c["units"]) == n
            assert sum(int(c[f]) for f in ("legacy", "shared", "fresh")) == n
            assert max(float(c["max_error"]), float(c["max_repeat"])) <= 1e-9
            if p == ALL:
                assert int(c["repeats"]) == 42
            q = obj[p, a, "absolute", V]
            check(r, units=n, sources=len(samples[p]), diagnostic=int(a in POST),
                  **{m: float(obj[p, a, "absolute", m]["mean"]) for m in METRICS})
            assert r["lo"] == q["lo"] and r["hi"] == q["hi"]
            check(r, over70=int(float(q["mean"]) > .70),
                  lower70=None if q["lo"] == "NA" else int(float(q["lo"]) > .70))
            if a != "J14":
                for m in METRICS:
                    assert (p, a, "J14", m) in obj
    for p, v in [(ALL, .667907126837309), (FULL, .6671333265465389), ("U350", .6948496263364365)]:
        check(by[p, "J14"], **{V: v})
    fac = index(t["factorial"], dims)
    for p in samples:
        for a in ("XA_X64", "CA_C64", "XA_CA", "X64_C64", "interaction"):
            assert (p, a, "contrast", V) in fac
    for key, row in fac.items():
        assert all(row[f] == obj[key][f] for f in ("units", "mean", "lo", "hi", "trim", "equal", "p"))
    out = {}
    cut = 2 * min(float(obj[FULL, a, "J14", V]["p"]) for a in PRIMARY)
    for a in PRIMARY:
        def delta(p=FULL, m=V, ref="J14"):
            return float(obj[p, a, ref, m]["mean"])
        r = obj[FULL, a, "J14", V]
        holm = min(1., max(cut, float(r["p"])))
        check(r, holm2=holm)
        inc = delta() >= .003 and delta(ref=a[0] + "_TIME") > 0
        inc &= all(delta(p) > 0 for p in ("New472", "New248", "NoYAHOO", "NoUCR"))
        stable = inc and holm < .05 and all(float(r[k]) > 0 for k in ("lo", "leave_min", "equal"))
        stable &= all(delta(p) >= 0 for p in (ALL, "U350", "NoUCRWSD", "pure_short", "mixed", "pure_long"))
        stable &= all(delta(m=m) >= 0 for m in METRICS[1:])
        out[a] = dict(increment=inc, stable=stable)
    return out, samples


def alarms(t, panels, samples):
    dims = "panel arm scope"
    base = index([r for r in t["alarm"] if r["reference"] == "absolute"], dims)
    by = group([r for r in t["f1"] if r["reference"] == "absolute"], dims)
    assert set(base) == set(by) == {(p, a, c) for p in panels for a in ALARM for c in CELLS}
    macro = {}
    for (p, a, scope), parts in by.items():
        n = counts(parts, panels[p])
        assert np.array_equal(n, samples[p])
        r = base[p, a, scope]
        check(r, units=panels[p])
        for f in ("boxes", "events", "points", "truth_points", "normal_total", *sum(F1.values(), ())):
            check(r, **{f: sum(int(v[f]) for v in parts)})
        for metric, keys in F1.items():
            values = []
            for v in parts:
                tp, fp, fn = (int(v[f]) for f in keys)
                assert min(tp, fp, fn) >= 0
                values.append(2 * tp / (2 * tp + fp + fn) if tp else 0.)
                check(v, **{metric: values[-1]})
            macro[p, a, scope, metric] = np.array(values)
            check(r, **{metric: np.mean(values)})
        check(r, points=int(r["normal"]) + int(r["tp_points"]),
              boxes=int(r["tp11"]) + int(r["fp11"]), events=int(r["tp11"]) + int(r["fn11"]))
        if scope.endswith("points"):
            old = base[p, "M2", scope.split("/")[0] + "/0.1"]
            check(r, points=int(old["points"]), same_points=panels[p])
            if scope.endswith("boxes_points"):
                check(r, boxes=int(old["boxes"]), same_boxes=panels[p])
    delta = index([r for r in t["alarm"] if r["reference"] != "absolute"], dims + " reference kind")
    diff = index([r for r in t["f1"] if r["reference"] != "absolute"], dims + " reference metric")
    assert len(delta) == len(diff) == len(ALARM) * len(CELLS) * 6
    verdict = defaultdict(list)
    for scope in CELLS:
        for a in ALARM:
            for ref in ("M2", "J14"):
                key = FULL, a, scope, ref
                r, old = base[FULL, a, scope], base[FULL, ref, scope]
                means = {}
                for metric in F1:
                    x = macro[FULL, a, scope, metric] - macro[FULL, ref, scope, metric]
                    z = means[metric] = interval(np.ones(23, int), x)
                    check(diff[key + (metric,)], **z)
                loss, dense, edges = [delta[key + (s,)] for s in ("gain_loss", "dense", "parent_edges")]
                assert int(loss["normal_add"]) - int(loss["normal_drop"]) == int(r["normal"]) - int(old["normal"])
                assert edges["edges"] == old["edges"] and int(edges["lost_long"]) >= int(loss["lost_contact_long"])
                if a in PRIMARY and ref == "M2" and not scope.endswith("boxes_points"):
                    safe = means["author"]["lo"] > 0 and means["one"]["mean"] >= 0 and means["point"]["mean"] >= 0
                    safe &= int(r["normal"]) < int(old["normal"]) and int(r["empty"]) <= int(old["empty"])
                    safe &= int(loss["less_long"]) == int(edges["lost_long"]) == 0
                    for field in ("contact", "peak", "raw"):
                        safe &= all(int(loss[f"lost_{field}_{kind}"]) == 0 for kind in ("single", "short2", "long"))
                        for gap in ("", "_gap1", "_gap2_4", "_gap5_59", "_gap60_239"):
                            safe &= int(dense[field + gap + "_lost"]) == 0
                    verdict[a].append(bool(safe))
    return {a: len(verdict[a]) == 4 and all(verdict[a]) for a in PRIMARY}


def locations(t, panels, samples):
    paid, guard = [index(t[f], "panel arm") for f in ("paid", "guard")]
    assert set(paid) == set(guard) == {(p, a) for p in panels for a in LOCAL}
    source = group(t["source"], "panel arm scope")
    for (p, a), r in paid.items():
        n = panels[p]
        parts = source[p, a, "paid"]
        assert np.array_equal(counts(parts, n), samples[p])
        net = [int(v["net"]) for v in parts]
        for v in parts:
            check(v, net=int(v["gain"]) - int(v["loss"]), paid=25 * int(v["units"]))
        for col, field in [("single", "joint"), ("gain_single", "gain"), ("lost_single", "loss"),
                           ("edits", "edits"), ("normal", "normal"), ("repeat_global", "repeat")]:
            check(r, **{col: sum(int(v[field]) for v in parts)})
        check(r, units=n, paid=25*n, windows=5*n, net=sum(net), leave_min=sum(net) - max(net),
              sources_positive=sum(v > 0 for v in net), single=int(paid[p, "O"]["single"]) + sum(net))
        assert int(r["paid"]) == sum(int(r[k]) for k in ("normal", "new", "repeat_global"))
        if a in CONTROLS:
            assert r["edits"] == paid[p, "L23"]["edits"]
        g = guard[p, a]
        check(g, units=n, unsafe=n-int(g["safe"]), exact_gain=int(r["gain_single"]),
              exact_loss=int(r["lost_single"]), long_edges_lost=int(r["lost_long_edges"]),
              normal_change=int(r["normal_delta"]), repeat_global_change=int(r["repeat_delta"]),
              repeat_d0_change=int(r["d0_repeat_delta"]))
        check(g, lost=sum(int(r["lost_" + x]) for x in ("single", "short2", "long")),
              union_lost=sum(int(r["d0_lost_" + x]) for x in ("single", "short2", "long")))
        failed = any(int(g[k]) for k in g if k.endswith("_increase") or k in
                     ("lost", "union_lost", "long_edges_lost", "windows_more", "full_dense_lost", "union_dense_lost"))
        assert failed == (int(g["unsafe"]) > 0)
    for panel, baseline, legacy in [(ALL, 735, 751), (FULL, 671, 684)]:
        check(paid[panel, "O"], single=baseline)
        check(paid[panel, "LC1"], single=legacy)
    cap = index(t["capacity"], "arm scope")
    assert set(cap) == {(a, s) for a in POOLS for s in LIMITS}
    slate = index(t["slate"], "panel arm scope")
    for (a, s), r in cap.items():
        parts = source[FULL, a, "bound/" + s]
        assert np.array_equal(counts(parts, panels[FULL]), samples[FULL])
        for field in ("net", "joint", "forced"):
            check(r, **{field: sum(int(v[field]) for v in parts)})
        net = [int(v["net"]) for v in parts]
        assert min(net) >= 0 and all(int(v["joint"]) <= int(v["forced"]) for v in parts)
        pos, leave = sum(v > 0 for v in net), sum(net) - max(net)
        check(r, joint=671+sum(net), upper=671+sum(net), gap=0, infeasible=0, unresolved=0,
              sources_positive=pos, leave_min=leave)
        assert sum(int(r[k]) for k in ("unchanged", "one", "multiple")) == 822
        assert int(r["witnesses"]) >= 822 and int(r["combinations"]) >= 822
        if s.startswith("strict"):
            check(r, reachable=int(sum(net) >= 10 and pos >= 3 and leave > 0))
            q = slate[FULL, a, s]
            assert all(q[k] == v for k, v in r.items())
            check(q, stop=int(pos < 3))
    for a in POOLS:
        for f in ("joint", "forced", "combinations"):
            seq = [int(cap[a, level][f]) for level in LIMITS]
            assert seq == sorted(seq, reverse=True)
    for first, second in (("geometry", "r"), ("near", "r"), ("r", "slots"), ("slots", "fixed"),
                          ("fixed", "accepted"), ("accepted", "paid_subset"), ("r", "either"),
                          ("either", "old21"), ("either", "win15"), ("either", "win30")):
        for s in LIMITS:
            assert all(int(cap[first, s][k]) >= int(cap[second, s][k]) for k in ("joint", "forced", "combinations"))
    check(cap["geometry", "strict"], joint=711)
    reasons = group(t["reasons"], "panel scope")
    for p in (ALL, FULL):
        q = slate[p, "L23", "paid"]
        r = paid[p, "L23"]
        check(q, windows=panels[p]*5, edits=int(r["edits"]), edited=int(r["edits"]),
              gain=int(r["gain_single"]), loss=int(r["lost_single"]), removed_unique=int(guard[p, "L23"]["lost"]))
        assert sum(int(q.get("slots" + str(i), 0)) for i in range(3) if q.get("slots" + str(i)) != "NA") == 5 * panels[p]
        for level, size in (("pair", 1525), ("point", 305)):
            assert sum(int(x["count"]) for x in reasons[p, level]) == size * panels[p]
        for z in reasons[p, "gap"]:
            check(q, **{z["reason"]: int(z["count"])})
    assert sum(int(x["count"]) for x in reasons[FULL, "gap"]) == 115
    for row in t["window_funnel"]:
        check(row, old_windows=5*panels[row["panel"]], trials=5*int(row["challenge_windows"]))
        prev = int(row["trials"])
        for step in ("quota", "anchor", "support", "gap", "gain", "paid"):
            now = int(row[step])
            assert 0 <= now <= prev
            assert prev-now == int(row.get("first_" + step, "0").replace("NA", "0"))
            prev = now
        check(row, stop=int(int(row["support"]) == 0))
        assert int(row["joint"]) <= int(row["forced"])
    main = paid[FULL, "L23"]
    stop = int(cap["slots", "strict_window"]["sources_positive"]) < 3
    passed = not stop and int(main["net"]) >= 10 and int(main["sources_positive"]) >= 3
    passed &= int(main["leave_min"]) > 0 and int(guard[FULL, "L23"]["unsafe"]) == 0
    passed &= all(int(main["single"]) > int(paid[FULL, a]["single"]) for a in ["L0", "LC1", *CONTROLS])
    return dict(stop=stop, upgrade=passed, normal_lower=int(main["normal"]) < int(paid[FULL, "O"]["normal"]))


def diagnostics(t, panels):
    retrieval = index(t["retrieval"], "panel scope arm")
    contamination = index(t["contamination"], "panel scope arm")
    reference = index(t["reference"], "panel scope arm")
    curves = dict(XA="X23", CA="CA", X64="X64", C64="C64", SHIFT="X_SHIFT",
                  DISJOINT="X_DISJOINT", SHUFFLE="X_SHUFFLE")
    for panel in (ALL, FULL):
        for axis in ("240A", "240B", "960A", "960B"):
            for a in ("XA", "CA", "X64", "C64", "SHIFT", "DISJOINT", "SHUFFLE"):
                r = retrieval[panel, axis, a]
                refs = int(r["references"])
                check(r, units=panels[panel], queries=int(r["frames"])*15, max_error=0,
                       references=3*int(r["supported"]), same_rate=int(r["same"])/refs if refs else None,
                       corrected_files=int(reference[panel, "all", curves[a]]["changed_files"]),
                       zero_files=panels[panel]-int(r["corrected_files"]))
                assert sum(int(r["shift_"+str(j)]) for j in range(-14, 15)) == refs
                assert r["shift_0"] == r["same"] and int(r["overlap"]) <= int(r["supported"])
                assert 0 <= int(r["usable"]) <= int(r["points"])
                if panel == ALL:
                    check(r, points=33768217)
                if a in ("CA", "C64"):
                    check(r, same=refs)
                if a == "DISJOINT":
                    check(r, overlap=0)
            for a in ("frame", "local"):
                r = contamination[panel, axis, a]
                check(r, columns=int(retrieval[panel, axis, "XA"]["supported"]))
                for field in ("same", "event"):
                    for j in ("1", "2", "3"):
                        assert 0 <= int(r[field + "_all"]) <= int(r[field+j]) <= int(r[field + "_any"]) <= int(r["columns"])
                        assert int(r["same"+j]) <= int(r["event"+j])
            for f in ("1", "2", "3", "_any", "_all"):
                assert int(contamination[panel, axis, "local"]["event"+f]) <= int(contamination[panel, axis, "frame"]["event"+f])
        for a in ["XA", *POST]:
            r = contamination[panel, "support", a]
            check(r, points=int(r["usable"])+int(r["fallback"]))
            check(r, usable=int(r["w240"])+int(r["w960"])-int(r["joint"]))
            assert int(r["common"]) <= int(r["usable"])
            for f in ("common", "common_file", "points"):
                assert r[f] == contamination[panel, "support", "XA"][f]
            if a.startswith("rotate"):
                baseline = contamination[panel, "support", a.replace("rotate", "clean")]
                assert all(r[f] == baseline[f] for f in ("joint", "usable", "fallback", "w240", "w960"))
    for r in t["reference"]:
        check(r, before=int(r["kept"])+int(r["exits"]), after=int(r["kept"])+int(r["entries"]))
        assert int(r["changed_top"]) <= int(r["changed"]) <= int(r["points"])
        assert 0 <= int(r["changed_files"]) <= min(panels[r["panel"]], int(r["changed"]))
        if r["scope"] in ("all", "common_all"):
            prefix = r["scope"][:-3]
            parts = [reference[r["panel"], prefix + s, r["arm"]] for s in ("normal", "short", "long")]
            for field in ("points", "before", "after", "kept", "exits", "entries", "changed", "changed_top"):
                check(r, **{field: sum(int(p[field]) for p in parts)})
    for r in t["top"]:
        if r["scope"].startswith("pairs/"):
            assert int(r["new_cost2"])-int(r["old_cost2"]) == int(r["strict_delta2"])+int(r["tie_delta2"])
        else:
            check(r, exits=float(r["below"])+float(r["tied"]))
    for r in t["dense"]:
        if r["scope"].startswith("pair/"):
            assert 0 <= int(r["joint"]) <= int(r["both_reachable"]) <= int(r["pairs"])
            assert int(r["actual"]) <= int(r["joint"])
    for r in t["flow"]:
        if r["scope"] == "offer":
            assert int(r["offered"]) >= int(r["feasible"]) >= int(r["paid"])
    for r in t["controls"]:
        assert int(r["additional_requests"]) == int(r["additional_tokens"]) == 0
        check(r, paid=25*int(r["units"]))
    for r in t["cost"]:
        assert int(r["requests"]) == int(r["tokens"]) == 0
        if r.get("frames", "NA") != "NA":
            check(r, padding=32*int(r["batches"])-int(r["frames"]))
    for r in t["jobs"]:
        check(r, completed=int(r["units"])-int(r["missing"]))
    for r in t["join"]:
        check(r, window_count=5*int(r["units"]), pairs=1525*int(r["units"]), unmatched=0)
    for r in t["context"]:
        if r.get("windows", "NA") != "NA":
            check(r, windows=int(r["submitted"])+int(r["abstained"]))
            assert int(r["normal_submitted"]) <= int(r["normal"]) <= int(r["windows"])
            if r["arm"] == "tail":
                assert int(r["submitted"]) <= int(r["supported"])
        if r.get("mutual", "NA") != "NA":
            check(r, pixel_checks=3*int(r["mutual"]), references=3*int(r["mutual"]))
        if r.get("corrected", "NA") != "NA":
            check(r, corrected=float(r["swap"])-float(r["seam"]))


def pilot(t, m):
    rows = index(t["context"], "panel scope arm")
    summary = rows["Pilot", "decision", "G23"]
    check(summary, units=399, primary=360, semantic=36, tuning=3)
    check(rows["counterexample", "identical", "checks"], pairs=36, same=36)
    submitted = 0
    residual = 0.
    normal = {"tail": 0, "offer": 0}
    for (kind, scope, arm), r in rows.items():
        if kind == "Tuning3":
            continue
        if scope in ("W60/A", "W60/B") and arm == "tail":
            submitted += int(r["submitted"])
            check(rows[kind, scope, "random"], submitted=int(r["submitted"]))
        if kind == "clean" and arm in normal:
            check(r, normal=int(r["windows"]))
            normal[arm] += int(r["normal_submitted"])
        if kind not in ("clean", "rare") and scope.endswith("/paired") and arm.endswith("/center"):
            residual += float(r["corrected"])
        if arm == "checks" and scope in ("240", "960"):
            check(r, mutual=int(r["queries"]), brightness=int(r["queries"]), masked=int(r["queries"]))
    reasons = []
    if normal["tail"] >= normal["offer"]:
        reasons.append("normal_submission_not_lower")
    if not submitted:
        reasons.append("no_submissions")
    if residual <= 0:
        reasons.append("no_residual_after_seam")
    assert m["pilot"] == dict(primary=360, counter=36, tuning=3, stop=reasons)
    check(summary, stop=int(bool(reasons)))
    job = index(t["jobs"], "arm")[("G23",)]
    check(job, units=18048, completed=363, missing=17685)
    if reasons:
        assert summary["reason"] == "+".join(reasons)
        assert job["status"] == "TECHNICAL" and job["reason"] == "pilot_stop"
    else:
        assert job["status"] in ("CAPACITY_LIMITED", "INCOMPLETE")


def audit(files):
    assert __debug__ and set(files) == FILES
    m, locks = [json.loads(files[f + ".json"], object_pairs_hook=unique) for f in ("manifest", "locks")]
    assert m["version"] == "23.1" and m["arms"] == ARMS and m["exposed"] is True
    assert m["parameters"] == dict(seed=16, bootstrap=10000, holm=2, effect=.10, opt=250, delta=.003)
    assert all(locks[k]["sha256"] == h for k, h in SEALED.items())
    if "files" in m:
        assert m["files"] == {f: sha(blob) for f, blob in files.items() if f != "manifest.json"}
    if "K23" in locks:
        assert locks["K23"]["sha256"] == "34c3025a9c1998bf1939c02f0409dedefef9122bec3f7e32dfa3297d909295f5"
        assert locks["K23"]["utc"] > locks["S1"]["utc"]
    for v in locks.values():
        assert re.fullmatch("[0-9a-f]{64}", v["sha256"]) and v["utc"] > 0
    for stage in ("XB", "LD"):
        assert locks["P23"]["utc"] < locks["S0"]["utc"] < locks[stage]["utc"] < locks["S1"]["utc"]
    assert locks["S1"]["utc"] < locks["S2"]["utc"] < locks["ledger"]["utc"]
    assert locks["S0"]["utc"] < locks["G0"]["utc"] < locks["G1"]["utc"] < locks["G2"]["utc"]
    assert locks["S2"]["utc"] < locks["G2"]["utc"]
    for stage in ("location", "witness", "alarm", "truth", "post"):
        assert locks["S2"]["utc"] < locks[stage]["utc"]
    assert locks["truth"]["utc"] < locks["post"]["utc"] and locks["location"]["utc"] < locks["witness"]["utc"]
    panels = m["panels"]
    assert len(panels) == 19 and min(panels.values()) > 0
    for p, n in dict(All870=870, Full822=822, U350=350, New472=472, New248=248, Tuning48=48,
                     Distinct805=805, NoUCR=600, NoYAHOO=568, Length50000=125).items():
        assert panels[p] == n
    assert sum(panels[p] for p in ("pure_short", "mixed", "pure_long")) == 822
    assert panels["NoWSD"] - panels["NoUCRWSD"] == 222
    t = {k: parse(files[k + ".csv"]) for k in TABLES}
    assert m["rows"] == {k: len(v) for k, v in t.items()}
    diagnostics(t, panels)
    pilot(t, m)
    local = locations(t, panels, {p: counts(g, panels[p]) for (p,), g in group(
        [r for r in t["clusters"] if r["panel"] in panels and r["arm"] == "J14"
         and r["reference"] == "absolute" and r["metric"] == V], "panel").items()})
    rank, samples = ranking(t, panels)
    alarm = alarms(t, panels, samples)
    overall = [a for a in PRIMARY if rank[a]["stable"] and alarm[a] and local["upgrade"]]
    outcome = dict(ranking=rank, alarm=alarm, location=local, comprehensive=overall)
    assert outcome == m["decision"]
    return outcome


def verify(path):
    path = Path(path)
    names = FILES | {"SHA256SUMS"}
    if path.is_dir():
        assert {p.name for p in path.iterdir()} == names
        assert not any(p.is_symlink() for p in path.iterdir())
        files = {name: (path / name).read_bytes() for name in names}
    else:
        with zipfile.ZipFile(path) as z:
            assert len(z.namelist()) == len(names) and set(z.namelist()) == {ROOT + f for f in names}
            assert all(0 < m.file_size < 100_000_000 for m in z.infolist())
            assert sum(m.file_size for m in z.infolist()) < 250_000_000
            files = {f: z.read(ROOT + f) for f in names}
    listing = files.pop("SHA256SUMS")
    assert listing == "".join(sha(files[f]) + "  " + f + "\n" for f in sorted(files)).encode()
    return audit(files)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    print("VERIFIED", json.dumps(verify(sys.argv[1]), sort_keys=True))
