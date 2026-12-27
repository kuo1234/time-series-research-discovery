"""Public NIGHT15 G arithmetic and decision verifier. Python standard library only."""
from collections import Counter
import csv
from datetime import datetime
import math
from pathlib import Path
import re
import sys

if not __debug__:
    raise RuntimeError("enable assertions")

PROTOCOL = "63085d57b9b36f9f5c8ba354764ca907ecd51e3441ffe7e4e9003157de17eb6c"
LOCK = "df6616ed9a3c04e5651b900e9eb14f0fc1c0156650c90b7a7eac9c19d9dd14a0"
LOCKED = "2026-12-27T15:11:02.067184+00:00"
PANELS = {"smoke": 2, "dev": 16, "holdout": 40}
ARMS = "CROSS SAME RANDOM EARLY MISPAIR MEDIAN MINUS_G FLANK".split()
NEG = "regular late period83 seam background noise".split()
POS = "single changed pair step mixed".split()
MAIN = [("single", x) for x in NEG[:3]] + [("changed", "regular")]
PAIRS = MAIN + [(a, b) for a in ("single", "pair", "step", "mixed") for b in NEG[3:]]


def table(root, name):
    with (root/name).open(encoding="utf-8", newline="") as f:
        data = csv.DictReader(f)
        keys = data.fieldnames
        assert len(keys) == len(set(keys)) and set("panel arm reference policy n status".split()) <= set(keys)
        rows = list(data)
    assert rows and all(None not in r and None not in r.values() for r in rows)
    return rows


def numbers(r, fields):
    v = [int(r[k]) for k in fields.split()]
    assert min(v) >= 0, fields
    return v


def eq(x, y):
    assert math.isclose(float(x), float(y), abs_tol=1e-12, rel_tol=1e-11), (x, y)


def check_rate(r, total, signed=False):
    n = int(r["n"])
    eq(r["rate"], total/n)
    assert (-1 if signed else 0) <= float(r["low"]) <= float(r["rate"]) <= float(r["high"]) <= 1


def status(ok):
    return "PASS" if ok else "FAIL"


def index(rows):
    keys = "panel bg policy arm reference case third seen width".split()
    lookup = {tuple(r[k] for k in keys): r for r in rows}
    assert len(lookup) == len(rows)
    return lookup


def check_g1(rows):
    lookup = index(rows)
    ranking, downgrade = [], []
    bills = {}
    for panel, n in PANELS.items():
        test = panel == "holdout"
        matched = sides = 0
        for bg in ("60", "83"):
            counts = {}
            def get(policy, arm, ref, case, third="NA", seen="NA"):
                r = lookup.pop((panel, bg, policy, arm, ref, case, str(third), str(seen), "NA"))
                if policy != "third":
                    assert int(r["n"]) == n
                if not test or policy in ("visibility", "third"):
                    assert r["status"] == "DIAGNOSTIC"
                return r

            def gate(r, ok, name="status"):
                assert r[name] == (status(ok) if test else "DIAGNOSTIC")
                if test:
                    dest = downgrade if r["policy"] == "downgrade" and name == "status" else ranking
                    dest.append(ok)

            for case in NEG+POS:
                r = get("downgrade", "CROSS", "MISPAIR", case)
                m, a, d, strict, half = numbers(r, "matched abstain dropped strict half")
                assert n == m+a and max(0, strict+half-m) <= d <= min(strict, half) <= max(strict, half) <= m
                assert sum(numbers(r, "stop1 stop2 stop3")) == a
                assert r["target"] == ("reject" if case in NEG else "retain")
                counts[case] = m
                matched += m
                sides += int(r["flank_pairs"])
                assert n*9*8*16 <= int(r["flank_pairs"]) <= n*25*15*16
                eq(r["valid_rate"], m/n)
                assert 0 <= float(r["valid_low"]) <= m/n <= float(r["valid_high"]) <= 1
                if m:
                    eq(r["matched_rate"], d/m)
                else:
                    assert r["matched_rate"] == "NA"
                check_rate(r, d)
                gate(r, m*10 >= 9*n, "valid_gate")
                gate(r, 10*d >= 9*n if case in NEG else 10*d <= n)
            scores = {}
            for a, b in PAIRS:
                missing = set()
                for arm in ARMS:
                    r = get("rank", arm, b, a)
                    w, t, l, ab = numbers(r, "wins ties losses abstain")
                    left, right, both = numbers(r, "missing_left missing_right missing_both")
                    assert left == n-counts[a] and right == n-counts[b] and both <= min(left, right)
                    assert ab == left+right-both and w+t+l+ab == n
                    missing.add(ab)
                    check_rate(r, w)
                    scores[arm, a, b] = w, ab
                    if (a, b) in MAIN and arm == "CROSS":
                        gate(r, 10*w >= 9*n)
                    else:
                        assert r["status"] == "DIAGNOSTIC"
                assert len(missing) == 1
            visibility = {}
            for case, (a, b) in zip(NEG[:3]+["changed"], MAIN):
                for arm in ARMS[:5]:
                    r = get("visibility", arm, "injection", case)
                    m = counts[case]
                    assert int(r["matched"]) == m and int(r["abstain"]) == n-m
                    donors, hits, off, absent = numbers(r, "donors visible off_column absent")
                    assert donors == 6*m == hits+off+absent
                    assert max(numbers(r, "same_col edge")) <= donors
                    if arm == "SAME":
                        assert int(r["same_col"]) == donors
                    two, s2, win, miss = numbers(r, "visible2 segments2 win_seen missing_seen")
                    segments = numbers(r, "segments_0 segments_1 segments_2 segments_3")
                    assert sum(segments) == m and s2 == sum(segments[2:]) <= two <= m
                    assert 2*two <= hits <= 6*two+m-two and win+miss <= s2
                    w, ab = scores[arm, a, b]
                    assert 0 <= w-win <= n-s2 and 0 <= ab-miss <= n-s2
                    check_rate(r, s2)
                    visibility[arm, case] = s2
                    seen_total = nonempty = 0
                    for j in range(1, 4):
                        third = 0
                        for k in range(3):
                            z = get("third", arm, "injection", case, j, k)
                            q, = numbers(z, "n")
                            third += q
                            seen_total += k*q
                            nonempty += bool(k)*q
                            x, y, nearest = [float(z[t]) for t in ("hit_sum", "miss_sum", "nearest_sum")]
                            assert 0 <= x <= 2*q*k and 0 <= y <= 2*q*(2-k)
                            assert 0 <= nearest <= (x+y)/2+1e-12
                        assert third == m
                    assert hits == seen_total and nonempty == sum(i*c for i, c in enumerate(segments))
            if bg == "83":
                for ref in ("SAME", "MISPAIR"):
                    for item in ("segments2", "win"):
                        r = get("phase_"+item, "CROSS", ref, "period83")
                        x, y = [visibility[k, "period83"] if item == "segments2" else
                                scores[k, "single", "period83"][0] for k in ("CROSS", ref)]
                        w, t, l = numbers(r, "wins ties losses")
                        assert w-l == x-y and w+t+l == n and 0 <= x-w == y-l <= t
                        check_rate(r, x-y, True)
                        gate(r, x > y)
        bills[panel] = matched, sides
    assert not lookup and len(ranking) == 34 and len(downgrade) == 22
    return (status(all(ranking)), status(all(downgrade))), bills


def check_interventions(rows):
    lookup = index(rows)
    valid = 0
    for bg in ("60", "83"):
        r = lookup.pop(("G2", bg, "impossible", "CROSS", "identical", "NA", "NA", "NA", "NA"))
        m, a, d, fault = numbers(r, "matched abstain dropped fault_dropped")
        assert r["status"] == "PASS" and int(r["n"]) == m+a == 40
        assert d == fault <= m and int(r["replay_diff"]) == 0
        assert not (d >= 36 and fault <= 4)
        valid += m
        check_rate(r, d)
        if m:
            eq(r["matched_rate"], d/m)
        for arm in ("masked", "adjacent"):
            initial = set()
            for case in ("self", "center", "offset"):
                r = lookup.pop(("G2", bg, "contamination", arm, "original", case, "NA", "NA", "NA"))
                assert r["status"] == "PASS" and int(r["n"]) == 40
                before, after, both, ab = numbers(r, "before after both abstain")
                initial.add(before)
                assert after+ab == 40 and before <= 40 and max(0, before+after-40) <= both <= min(before, after)
                pool, flips, top, tf, legal, lf, first, changed = numbers(
                    r, "donors flips common top_flips overlap legal_flips first_flip changed")
                assert pool == 25*40 and tf <= top <= 240 and lf <= legal <= both*6
                assert max(tf, lf) <= flips <= pool and first <= changed <= 40
                x, y = float(r["left"]), float(r["right"])
                assert 0 <= x <= 2*changed and 0 <= y <= 2*changed
                assert (x+y > 0) == bool(changed)
                check_rate(r, changed)
                if case == "self" or arm == "adjacent":
                    assert changed == flips == 0 and top == 240 and legal == both*6
                    assert before == after == both
            assert len(initial) == 1
    assert not lookup
    return valid


def check_old(rows):
    arms = ("early", "late", "random", "spread", "recall")
    targets = {"smoke": 24, "columns": 360, "engineering": 480, "holdout": 480, "time_reverse": 24,
               "crop": 32, "tail": 4, "short_grid": 4, "null": 12, "splice": 2}
    lookup = index(rows)
    by_arm = Counter()
    for r in rows:
        panel = r["panel"].removeprefix("G2_old_")
        assert panel in targets and r["arm"] in arms and r["reference"] == "early"
        assert r["width"] in ("60", "240") and r["policy"] in ("all", "blocked", "kept")
        n, m, votes, p4, kept, near, two, segs, floor, smaller, lost = numbers(
            r, "n matched votes pass4 kept near near2 segments2 floor smaller lost_by_shrink")
        if r["policy"] == "all":
            by_arm[panel, r["arm"]] += n
        assert n > 0 and m == (0 if panel == "short_grid" else n)
        assert r["status"] == ("REPLAYED" if m else "NO_SIX")
        assert 0 <= kept <= p4 <= m and 4*p4 <= votes <= 6*p4+3*(m-p4)
        assert 0 <= p4-kept <= two <= m-kept and segs <= two
        assert 2*two <= near <= 6*two+m-two and floor <= m and lost <= smaller <= m
        assert lost+two <= m
        if not m:
            assert r["median"] == r["threshold"] == "NA"
            continue
        med, limit, second, flank = [float(r[k]) for k in ("median", "threshold", "second", "flank")]
        assert all(math.isfinite(x) and x >= 0 for x in (med, limit, second, flank))
        assert second <= med+1e-12 and limit >= 1e-12-1e-22
        assert -.00000000000001 <= limit-med*.1 <= floor/m*1e-12+1e-14
        if r["arm"] == "early":
            assert smaller == lost == 0
        if r["visible2"] != "NA":
            assert 0 <= int(r["visible2"]) <= m
    assert by_arm == Counter({(p, a): n for p, n in targets.items() for a in arms})
    for key in list(lookup):
        if key[2] != "all":
            continue
        r = lookup.pop(key)
        if r["panel"] != "G2_old_holdout" or r["visible2"] == "NA":
            continue
        sub = []
        for k in ("kept", "blocked"):
            part = lookup.pop((*key[:2], k, *key[3:]), None)
            if part:
                assert int(part["kept"]) == (int(part["n"]) if k == "kept" else 0)
                sub.append(part)
        for field in "n votes pass4 kept near near2 segments2 floor smaller lost_by_shrink visible2".split():
            assert sum(int(s[field]) for s in sub) == int(r[field])
        for field in ("median", "second", "threshold", "flank"):
            eq(sum(float(s[field])*int(s["n"]) for s in sub), float(r[field])*int(r["n"]))
    assert not lookup


def check_controls(rows):
    assert all(r["panel"] in PANELS or r["panel"] == "G2" or r["panel"].startswith("G2_old_")
               for r in rows)
    check_old([r for r in rows if r["panel"].startswith("G2_old_")])
    matched = check_interventions([r for r in rows if r["panel"] == "G2"])
    result, bills = check_g1([r for r in rows if r["panel"] in PANELS])
    return result, bills, matched


def costs(data, bills, valid):
    rows = {(r["panel"], r["arm"]): r for r in data}
    assert len(rows) == len(data) == 12
    real = rows.pop(("real", "P3"))
    assert (real["status"], real["n"], real["reason"]) == ("NOT_RUN", "0", "no_real_authorization")
    for (panel, arm), r in rows.items():
        assert r["protocol"] == PROTOCOL and r["real_images"] == "0"
        images, calls, renders = numbers(r, "images calls renders")
        assert images == 8*calls and (images or not calls)
        assert 0 < float(r["seconds"]) < math.inf
        if arm == "pixels":
            assert panel == "G2_old" and r["status"] == "DIAGNOSTIC" and int(r["n"]) == 1418
            assert int(r["central_pairs"]) == int(r["flank_pairs"]) == 1418*30
            assert images == int(r["near_diff"]) == int(r["veto_diff"]) == 0 and renders == 22432
            eq(r["max_c"], 1.0664328214948782e-07)
            eq(r["max_f"], 6.551281885903981e-09)
            continue
        assert r["status"] == "PASS"
        if panel == "G2_old":
            assert arm == "five" and r["n"] == "1422" and r["matched"] == "1418"
            assert images == renders == int(r["replay_diff"]) == 0
            continue
        start, end = (datetime.fromisoformat(r[k]) for k in ("start", "end"))
        assert start < end and start.utcoffset().total_seconds() == end.utcoffset().total_seconds() == 0
        if arm == "startup":
            assert not images and not renders
            continue
        assert 0 < int(r["peak_bytes"]) <= 8*1024**3 and int(r["replay_diff"]) == 0
        assert abs((end-start).total_seconds()-float(r["seconds"])) < 2
        if arm == "G1_pixel":
            assert int(r["n"]) == PANELS[panel]*2 and renders == int(r["n"])*5 and not images
            assert int(r["query_pairs"]) == PANELS[panel]*8
            continue
        assert int(r["padding"]) == int(r["failures"]) == 0
        assert all(re.fullmatch("[a-f0-9]{64}", r[k]) for k in ("done", "freeze", "seal"))
        if panel in ("holdout", "G2"):
            assert r["lock"] == LOCK and r["locked_utc"] == LOCKED < r["start"]
        else:
            assert r["lock"] == "NA" and r["end"] < LOCKED
        if arm == "G1":
            n = PANELS[panel]*22
            assert int(r["n"]) == n and images == renders == n*192
            assert 0 < int(r["distinct_windows"]) <= n*96
            assert int(r["query_pairs"]) == PANELS[panel]*8
            m, flank = bills[panel]
            assert int(r["matched"]) == m and int(r["central_pairs"]) == m*60
            assert int(r["flank_pairs"]) == 2*flank
        elif arm == "contamination":
            assert int(r["n"]) == 80 and images == 80*144 and renders == 80*99
            assert int(r["flank_pairs"]) == 80*4*2*25*7*8 and int(r["central_pairs"]) == 0
        else:
            assert arm == "impossible" and int(r["n"]) == 80 and images == renders == 80*96
            assert int(r["central_pairs"]) == valid*60 and 0 < int(r["flank_pairs"]) <= 2*80*25*15*16
    assert sum(int(r["images"]) for r in rows.values()) == 8448*29+19200
    assert rows["smoke", "G1"]["end"] < rows["dev", "G1"]["start"]
    assert rows["smoke", "G1"]["done"] == "177fd8c60343dcd29b8333e04866b7c10dba24fcccba4ebb82d10858d11fd66b"
    assert rows["dev", "G1"]["done"] == "df512d955b8386b291deda1d1618bcb95b19ac12d42c770528e7ff0d978a05e5"
    assert rows["holdout", "G1"]["end"] < rows["G2", "startup"]["start"]
    first, second = rows["G2", "contamination"], rows["G2", "impossible"]
    assert first["end"] <= second["start"] and first["seal"] == second["seal"]
    assert first["done"] == second["done"] and first["freeze"] == second["freeze"]
    shared = rows["G2", "startup"]
    assert shared["start"] <= first["start"] < second["end"] <= shared["end"]
    elapsed = (datetime.fromisoformat(shared["end"])-datetime.fromisoformat(shared["start"])).total_seconds()
    assert abs(sum(float(r["seconds"]) for r in (shared, first, second))-elapsed) < 2
    assert rows["G2", "startup"]["end"] <= rows["smoke", "G1_pixel"]["start"]


def verify(root):
    root = Path(root)
    (rank, flag), bills, valid = check_controls(table(root, "gpu_controls.csv"))
    result = status(rank == flag == "PASS")
    costs(table(root, "gpu_cost.csv"), bills, valid)
    decision = (root/"gpu_decision.md").read_text(encoding="utf-8")
    assert f"G1={result}" in decision and "G2=PASS" in decision and "P3=NOT_RUN" in decision
    assert f"rank={rank}" in decision and f"downgrade={flag}" in decision
    assert LOCK in decision and PROTOCOL in decision
    return {"G1": result, "G2": "PASS"}


if __name__ == "__main__":
    print("GPU VERIFIED", verify(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent))
