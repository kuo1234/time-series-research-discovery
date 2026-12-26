"""Post-opening paired nulls, at equal workload ceiling. No new real data."""
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score
from score import b, centers


def records(seed, n, spill):
    # Both worlds share the usual legacy hits. The third event, if included,
    # touches Bi but D misses it. No target outside Bi in either world.
    events = [(45, 1), (100, 80)] + ([(182, 9)] if spill else [])
    pos = {i for p, length in events for i in range(p, p+length)}
    samples = {}
    with patch.object(b, "injected", return_value=events):
        for m in range(n):
            record = b.proposals(*b.render(seed+m, m, 4))
            samples[b.digest(b.pack(record))] = record
    assert len(samples) == n
    return samples, pos


def run(data, write):
    import json
    tau = json.loads((score.RESULT/"seal.json").read_text())["thresholds"]
    assert b.seal(data) == json.loads((score.RESULT/"seal.json").read_bytes())
    cases, design, _, _ = data
    rows = []
    for spill in (False, True):
        cal, _ = records(94131000, 99, spill)
        test, pos = records(94132000, 100, spill)
        matched = sorted(d["U"][0][3] for d in cal.values())[89]
        for name, threshold in (("original", tau["U"]), ("matched", matched)):
            out = b.allocate(test, sorted(test), "U_GATE", {"U": threshold})
            for ws in out.values():
                score.geometry(ws)
            sent = sum(map(len, out.values()))
            positive = sum(len(set(centers(ws)) & pos) for ws in out.values())
            from collections import Counter
            cohort = b.allocate(cases, sorted(cases), "U_GATE", {"U": threshold})
            totals = Counter()
            for k, ws in cohort.items():
                totals.update(score.score(cases[k], score.truth(*design[k]), "U_GATE",
                                          len(ws), {"U": threshold}))
            rows.append(dict(cohort_sent=totals["sent"], cohort_s=totals["s"],
                             cohort_lost_s=totals["lost_s"], cohort_l=totals["l"],
                             cohort_normal=totals["normal"], spill=int(spill), calibration=name, threshold=threshold,
                             active=sum(bool(ws) for ws in out.values()), sent=sent,
                             normal=sent-positive, covered_positive=positive,
                             files_normal=sum(bool(set(centers(ws))-pos) for ws in out.values())))
    score.save("negative.csv", rows, write)
    print("OK: paired nulls with zero eligible events")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    import argparse
    import json
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    run(json.loads(args.cache.read_bytes()) if args.cache else b.make(), args.write)
