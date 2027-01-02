"""Standard-library public integrity and accounting check. Run with python -IB."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def verify(root):
    if not __debug__:
        raise RuntimeError("assertions required")
    lock = json.loads((root/"prelock.json").read_bytes())
    receipt = json.loads((root/"receipt.json").read_bytes())
    assert digest(root/"prelock.json") == receipt["prelock_sha256"]
    assert lock["locked_utc"] < receipt["start_utc"] < receipt["end_utc"]
    assert lock["real_files"] == receipt["real_files"] == 0 and receipt["replay_equal"]
    for name in ("p3.py", "test_p3.py"):
        assert digest(root/name) == lock["code"][name]
    assert lock["primary"] == "recall.pass_veto" and lock["reference"] == "early.pass4"
    for panel, start in (("engineering", 14001), ("holdout", 14101)):
        assert lock["seeds"][panel] == list(range(start, start+20))
    gate = lock["gate"]
    assert gate["negative_max"] == .1 and gate["positive_min"] == gate["valid_min"] == .9
    assert gate["effect_replay_max"] == 1e-6
    counts, comparisons = Counter(), defaultdict(dict)
    checks = {"nulls": True}
    rows = read(root/"gpu_controls.csv")
    assert len(rows) == 750
    for r in rows:
        panel, k = r["panel"], r["case"]
        key = panel, k, r["mode"]
        arm = r["arm"]+"."+r["policy"]
        assert arm not in comparisons[key] and r["reference"] == lock["reference"]
        comparisons[key][arm] = r
        n, m, a = int(r["n"]), int(r["matched"]), int(r["accepted"])
        assert 0 <= a <= m <= n and int(r["rejected"]) == m-a and int(r["no_six"]) == n-m
        assert int(r["donors"]) == 6*m and float(r["valid_rate"]) == m/n
        counts[panel] += n
        if panel == "short_grid":
            assert not m and r["status"] == "NO_SIX"
            continue
        assert m == n and a/m == float(r["accept_matched"]) and a/n == float(r["accept_all"])
        assert sum(int(r[x]) for x in ("votes", "background_block", "sham_block", "direction_block")) == 6*m
        assert int(r["negative_polarity_accept"])+int(r["positive_polarity_accept"]) == a
        assert int(r["ref_accepted"])+int(r["gained"])-int(r["lost"]) == a
        assert int(r["pass4_count"])-int(r["veto_drop"])*(r["policy"] == "pass_veto") == a
        assert int(r["veto_drop"]) <= int(r["near_ge2"]) <= m
        assert int(r["exact_copies"]) <= int(r["near_copies"]) <= 6*m
        if r["visible"] != "NA":
            assert int(r["visible_ge2_accept"])+int(r["visible_zero_accept"]) <= a
            assert int(r["visible_ge2"])+int(r["visible_zero"]) <= m
            assert int(r["same_views_as_single"]) <= int(r["same_target_as_single"]) <= m
            assert 0 <= int(r["visible"]) <= 6*m
        if panel in lock["seeds"]:
            assert n == 40 and int(r["seeds"]) == 20
            assert sum(int(r[x]) for x in ("both_accept", "one_accept", "neither_accept")) == 20
            assert 2*int(r["both_accept"])+int(r["one_accept"]) == a
        if panel == "columns":
            assert n == 30 and int(r["columns_seen"]) == (15 if r["mode"] == "W60_L4" else 5)
        if k in gate["positive"]:
            assert int(r["missed_all"]) == n-a and int(r["false_reject"]) == m-a
        elif k in gate["negative"]:
            assert int(r["false_accept"]) == a
        if panel == "null" or (panel == "columns" and k == "flat_control"):
            ok = a == 0
            checks["nulls"] &= ok
        elif panel == "holdout" and arm == lock["primary"] and k != "flat_control":
            ok = 10*m >= 9*n and (10*a <= m if k in gate["negative"] else 10*a >= 9*n)
            checks[k] = ok
        else:
            assert r["status"] == "DIAGNOSTIC"
            continue
        assert r["status"] == ("PASS" if ok else "FAIL")
    assert counts == {k: v["n"]*10 for k, v in lock["inputs"].items()}
    for group in comparisons.values():
        assert set(group) == {a+"."+b for a in ("early", "late", "random", "spread", "recall")
                              for b in ("pass4", "pass_veto")}
        for r in group.values():
            if r["status"] != "NO_SIX":
                assert r["ref_accepted"] == group[lock["reference"]]["accepted"]
                assert r["pass4_count"] == group[r["arm"]+".pass4"]["accepted"]
    assert checks == receipt["checks"] and receipt["status"] == ("PASS" if all(checks.values()) else "FAIL")
    costs = read(root/"gpu_cost.csv")
    assert len(costs) == 3
    for order, r in zip(("forward", "reverse"), costs):
        b = receipt["orders"][order]
        assert r["mode"] == order and r["status"] == "PASS"
        for key in ("n", "matched", "images", "prototype_images", "renders", "cpu_renders", "different_pixels",
                    "peak_allocated_bytes", "peak_reserved_bytes", "seconds", "max_pixel_error"):
            assert float(r[key]) == b[key]
        assert int(r["n"]) == 1422 and int(r["matched"]) == 1418 and int(r["no_six"]) == 4
        assert b["prototype_images"] == (5760 if order == "forward" else 0)
        assert b["images"] == 1418*240+b["prototype_images"] == int(r["calls"])*8
        assert int(r["images_per_arm"]) == 1418*48 and b["renders"] == 67258 and b["cpu_renders"] == 1140
        assert 0 < b["peak_allocated_bytes"] <= b["peak_reserved_bytes"]
        if order == "reverse":
            assert float(r["effect_replay_max"]) == b["max_effect_error"] <= 1e-6
            assert float(r["token_sample_replay_max"]) == b["max_token_error"] <= 1e-6
            assert int(r["decision_mismatches"]) == 0
    assert costs[2]["panel"] == "real" and costs[2]["status"] == "NOT_RUN" and int(costs[2]["n"]) == 0
    assert costs[2]["reason"] == ("HANDOFF" if all(checks.values()) else "SYNTHETIC_GATE_FAILED")
    print("P3 verified", len(rows), "rows;", sum(int(r["images"]) for r in costs[:2]),
          "images; synthetic", receipt["status"], "real NOT_RUN")


if __name__ == "__main__":
    verify(Path(sys.argv[1]) if len(sys.argv) == 2 else Path(__file__).resolve().parent)
