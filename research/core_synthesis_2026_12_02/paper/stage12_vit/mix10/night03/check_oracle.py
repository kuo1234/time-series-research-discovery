"""Independently test a pinned, reviewed oracle.py against explicit windows and brute force."""
import argparse
from collections import Counter
from hashlib import sha256
import importlib.util
from itertools import combinations
from pathlib import Path
from random import Random

PIN = "1f839c3ec6054fb2eca2a026ac0f7aa8f7f92c9dc478016a89103566309bbffc"


def all_windows(n, old):
    return [(i, i+61) for i in range(n-60) if any(i <= v < i+61 for v in old)]


def required(old, locks, intervals):
    """Minimum discrete stabbing set. Locks are kept even if not needed."""
    keep = set(locks)
    for a, b in sorted(intervals, key=lambda pair: pair[1]):
        if not any(a <= v < b for v in keep):
            keep.add(max(v for v in old if a <= v < b))
    return keep


def verify(fn, n, old, locks, take, events):
    def hits(points):
        return {r for r in events if any(r[0] <= v < r[1] for v in points)}

    before = hits(old)
    original = {r for r in before if r[1]-r[0] <= 60}
    exposed = original-hits(take)
    wins = all_windows(n, old)
    # Compute every legal subset, even those deleting more than four old points.
    capacity, residual, loss = 0, 0, {}
    for k in range(len(old)-len(locks)+1):
        for drop in combinations(sorted(old-locks), k):
            remain = old-set(drop)
            if not all(any(a <= v < b for v in remain) for a, b in wins):
                continue
            if before <= hits(remain):
                capacity = max(capacity, k)
            if before <= hits(remain | take):
                residual = max(residual, k)
            if k == len(take):
                loss[drop] = len(before-hits(remain | take))
    assert capacity == len(old)-len(required(old, locks, wins+list(original)))
    assert residual == len(old)-len(required(old, locks, wins+list(exposed)))
    try:
        got = fn(n, list(old), list(locks), list(take), events)
    except ValueError:
        assert not loss
        return "infeasible"
    assert loss and got["capacity"] == capacity
    assert got["min_loss"] == min(loss.values()) == loss[tuple(sorted(got["drop"]))]
    assert (got["min_loss"] > 0) == (residual < len(take))
    if got["min_loss"]:
        return "forced_loss"
    return "rescued" if capacity < len(take) else "feasible_zero"


def test(path):
    if not __debug__ or sha256(path.read_bytes()).hexdigest() != PIN:
        raise ValueError("Only the pinned NIGHT03 oracle with checks enabled")
    spec = importlib.util.spec_from_file_location("lab_oracle", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fn = module.bounds
    example = (180, {15, 44, 74}, {15, 74}, {51})
    assert verify(fn, *example, [(43, 53)]) == "rescued"
    assert verify(fn, *example, [(44, 45)]) == "forced_loss"
    rng = Random(27032027)
    counts = Counter()
    for _ in range(5000):
        n = rng.choice([35, 60, 61, 62, 119, 120, 121, 180, 300])
        k, m = rng.randrange(1, 9), rng.randrange(5)
        pts = rng.sample(range(n), k+m)
        old = set(pts[:k])
        locks = {v for v in old if rng.random() < .26}
        events = []
        a = rng.randrange(5)
        while a < n:
            b = min(n, a+rng.choice([1, 2, 5, 12, 60, 61, 62]))
            events.append((a, b))
            a = b+rng.randint(1, 10)
        counts[verify(fn, n, old, locks, set(pts[k:]), events)] += 1
    print(dict(sorted(counts.items())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("oracle", type=Path, help="reviewed night03/oracle.py from 25e22172")
    test(parser.parse_args().oracle)
