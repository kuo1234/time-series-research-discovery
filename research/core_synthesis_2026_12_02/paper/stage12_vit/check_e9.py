"""Offline consistency check for the two ViT batch 3 tables at 2c7b9c88."""
import csv
import hashlib
import io
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "evidence/vit_parallel3"
SHA256 = {
    "decision.json": "a3644f15b7d807bbd34ce01ee9f5b6fd517390cb1400afc322e4d80b47ea57ca",
    "stats/gates.csv": "28a8e53ef5c7f67fb0738ec19baa2b2409110b8a388cbb4c23ef45e804350abc",
}
EXPECTED = {
    "primary": [0, 1], "transfer": [11, 13], "alarm": [70, 96],
    "L1": [34, 36], "L2": [19, 28], "H": [6, 6],
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_pinned(name):
    raw = (ROOT / name).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == SHA256[name], f"Unexpected snapshot: {name}")
    return raw.decode("utf-8")


def validate(decision, rows):
    gates = {}
    for panel, group, condition, passed in rows:
        key = (panel, group, condition)
        require(panel and condition and group in EXPECTED, f"Invalid gate: {key}")
        require(key not in gates, f"Duplicate gate: {key}")
        require(passed in ("0", "1"), f"Invalid or missing pass flag: {key}")
        gates[key] = int(passed)
    require(len(gates) == 180, "Expected 180 unique gates")

    counts = {}
    for group in EXPECTED:
        flags = [v for (_, g, _), v in gates.items() if g == group]
        require(flags, f"Missing group: {group}")
        counts[group] = [sum(flags), len(flags)]
    require(counts == EXPECTED == decision["passed_total"], "Group totals disagree")

    # Reapply the registered sign rule to the published estimates, without resampling.
    primary = decision["primary"]
    delta, lo, hi, worst = (primary[k] for k in ("delta", "lo", "hi", "worst"))
    require(all(type(x) in (float, int) and math.isfinite(x)
                for x in (delta, lo, hi, worst)) and lo <= hi, "Invalid primary estimates")
    stable = delta > 0 and lo > 0 and worst > 0
    require(primary["stable"] is stable, "Inconsistent primary.stable")
    require(gates["U350", "primary", "stable_vs_M2"] == int(stable), "M2 gate disagrees")
    # This release contains only the first test. A pass would require more evidence.
    require(not stable, "Cannot decide the next test from the M2 gate alone")
    require(decision["R1"] == "NO_GO", "Inconsistent R1 verdict")
    order = {"M2": "NOT_STABLE", "W2_L4": "NOT_REACHED", "N0": "NOT_REACHED"}
    require(decision["R1_order"] == order, "Inconsistent R1 order")

    for group, failures in {
        "transfer": {("U279", "lower_positive"), ("Minus3", "positive")},
        "L1": {("CHECK3", "lost_long_zero"), ("SHIFT3", "lost_long_zero")},
    }.items():
        observed = {(p, c) for (p, g, c), flag in gates.items() if g == group and not flag}
        require(observed == failures, f"Unexpected failed gates: {group}")
    for field, value in {
        "baseline": "M2-P0", "transfer": "NO_GO", "alarm": "NO_GO",
        "L1": "PROPOSAL_ONLY", "L2": "NO_GO", "H": "INTERFACE_OK",
        "JOIN": "NOT_RUN", "VLM": "NOT_RUN",
    }.items():
        require(decision[field] == value, f"Unexpected {field} verdict")
    return counts


def check():
    decision = json.loads(read_pinned("decision.json"))
    reader = csv.reader(io.StringIO(read_pinned("stats/gates.csv"), newline=""), strict=True)
    require(next(reader) == ["panel", "test", "condition", "passed"], "Unexpected CSV header")
    rows = list(reader)
    counts = validate(decision, rows)
    passed = sum(n for n, total in counts.values())
    print(f"{passed}/{len(rows)} passed, {len(rows) - passed} unmet")
    print(", ".join(f"{group} {n}/{total}" for group, (n, total) in counts.items()))
    print("R1:", ", ".join(f"{arm} {decision['R1_order'][arm]}" for arm in ("M2", "W2_L4", "N0")))
    print("L1 PROPOSAL_ONLY, H INTERFACE_OK, VLM/JOIN NOT_RUN, baseline M2-P0")

    # Mutate the parsed data, so the negative test cannot pass on a digest mismatch.
    try:
        validate({**decision, "R1": "GO"}, rows)
    except ValueError as error:
        if str(error) != "Inconsistent R1 verdict":
            raise
        print("Negative test OK: rejected altered R1 verdict")
    else:
        raise AssertionError("Accepted altered R1 verdict")


if __name__ == "__main__":
    check()
