"""Independent small checks, then regenerate the cohort once and verify every table."""
import random
import sys
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import public
import score
import diagnose
import negative
from score import b


def tests():
    # Two adjacent cells, 1024 label patterns. Direct point choices vs matching.
    windows = [(237, 235, 235, 1), (242, 240, 240, 1)]
    score.geometry(windows)
    for pattern in range(1024):
        events = []
        for j in range(10):
            p = 235+j
            if pattern & (1 << j):
                if events and events[-1][1] == p:
                    events[-1] = (events[-1][0], p+1)
                else:
                    events.append((p, p+1))
        ids = {t: i for i, (l, r) in enumerate(events) for t in range(l, r)}
        max_hits = max(len({ids[t] for t in xy if t in ids})
                       for xy in product(range(235, 240), range(240, 245)))
        assert score.capacity(events, windows) == max_hits
    for seed in (238, 240, 185):
        try:
            score.geometry([(seed, seed, seed, 0)])
        except AssertionError:
            continue
        raise AssertionError("cross-cell or box-touching window accepted")
    assert score.capacity([(235, 236), (239, 240), (361, 362)],
                          windows+[(302, 302, 302, 1), (362, 362, 362, 1)]) == 2
    assert not b.allocate({"k": {"U": windows}}, ["k"], "U_GATE", {"U": 1})["k"]
    assert b.allocate({"k": {"U": windows}}, ["k"], "U_GATE", {"U": 0})["k"] == windows
    g = random.Random(94134000)
    # Enumerate every feasible 61-long interval at random old/new center sets.
    starts = [p for p in range(b.T-60) if not any(
        p < hi and p+61 > lo for lo, hi in b.BOX)]
    for _ in range(500):
        old = g.sample(b.LEGAL, 2)
        new = g.sample(b.LEGAL, g.randrange(5))
        exact = any(any(l <= p < l+61 for p in old) and not any(l <= p < l+61 for p in new)
                    for l in starts)
        assert diagnose.long_risk(old, new) == exact
    print("OK: geometry, abstention, 1024 label patterns, 500 long-interval challenges")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    tests()
    if len(sys.argv) > 1:
        public.audit(Path(sys.argv[1]))
    data = b.make()
    score.run(data, False)
    diagnose.run(data, False)
    negative.run(data, False)
