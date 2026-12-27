"""Adversarial tests. No outcomes from the study enter these checks."""
import csv
import itertools
import json
import random
import shutil
import sys
import tempfile
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline as p
from pipeline import rules, world, np


def risk(old, new, n, length):
    edges = [-1]+sorted(new)+[n]
    return any(b-a-1 >= length and any(a < c < b for c in old)
               for a, b in zip(edges, edges[1:]))


def geometry():
    totals = Counter()
    witnesses = {}
    for n, k, limit in [(n, 3, n) for n in range(3, 9)]+[(61, 61, 1), (62, 61, 1)]:
        sets = [s for j in range(limit+1) for s in itertools.combinations(range(n), j)]
        for old in sets:
            intervals = [(a, b) for a in range(n) for b in range(a+k, n+1)
                         if any(a <= c < b for c in old)]
            for new in sets:
                label = f"k{k}"
                totals[label+"_cases"] += 1
                lost = next(((a, b) for a, b in intervals if not any(a <= c < b for c in new)), None)
                assert bool(lost) == risk(old, new, n, k)
                assert risk(old, new, n, 1) == bool(set(old)-set(new))
                if len(old) == len(new) and old != new:
                    assert set(old)-set(new)
                    totals[label+"_single_lost_possible"] += 1
                    key = label+("_long_lost" if lost else "_single_only")
                    totals[key] += 1
                    witnesses.setdefault(key, dict(n=n, old=old, new=new, long=lost,
                                                   single=min(set(old)-set(new))))
    # Independent 47 x 15 definition, without scipy.
    g = np.random.default_rng(91190013)
    for n in (600, 3000, 12000):
        z = g.normal(size=(7, n))
        a, t = rules.route(z)
        coarse = np.min(z[[4, 5, 6] if n >= 2640 else [4, 6]], axis=0)
        for i in g.integers(90, n-31, size=50):
            w = coarse[i-30:i+31]
            assert abs(a[i]-min(w[j:j+15].mean() for j in range(47))) < 1e-10
            assert t[i] == sorted(z[:4, i])[-3]
    return dict(totals=totals, examples=witnesses)


def metamorphic(cal):
    rng = random.Random(91190005)
    count = Counter()
    first = {}
    def sample(r, b):
        return rules.analyze(next(world.views(5, r, b)), cal)
    others = [sample(2048+i, i % 16) for i in range(96)]
    for i in range(1024):
        anchor = sample(i, i % 16)
        # Recompute a subset after other maps. Test the actual allocation entry point.
        peers = rng.sample(others, 15)
        before = rules.allocate([anchor]+peers)[0]
        alternatives = {}
        group = peers+[anchor]
        rng.shuffle(group)
        alternatives["permutation"] = rules.allocate(group)[group.index(anchor)]
        alternatives["replacement"] = rules.allocate([anchor]+rng.sample(others, 15))[0]
        alternatives["duplicate"] = rules.allocate([anchor, anchor]+peers[:-1])[0]
        alternatives["clone_check"] = rules.allocate([anchor, anchor]+peers[:-1])[1]
        alternatives["other_length_noise"] = rules.allocate(
            [anchor]+[others[(i+j*7) % len(others)] for j in range(31)])[0]
        if i % 16 == 0:
            assert anchor == sample(i, i % 16)
        for op, result in alternatives.items():
            count[op+"_tests"] += 1
            for arm in rules.ALL:
                if before[arm] != result[arm]:
                    count[op+"_"+arm] += 1
                    first.setdefault(arm, [op, i, before[arm], result[arm]])
                    assert arm not in rules.LOCAL and arm not in ("E2", "ALT_FIX", "D")
        assert before["ALT"] == anchor["picks"]["ALT"]
    return dict(count=count, first=first, per_file_methods_changed=0)


def rejects(work, cal, code):
    def reject(fn):
        try:
            fn()
        except (ValueError, AssertionError, OSError):
            return 1
        raise AssertionError("bad input accepted")
    ch = p.digest(p.pack(cal))
    with tempfile.TemporaryDirectory() as folder:
        temp = Path(folder)
        target = temp/"s2-000.gz"
        data = (work/target.name).read_bytes()
        p.atomic(target, data)
        p.read(target, 2, 0, code, ch)
        counts = {"duplicate_key": reject(lambda: p.load(b'{"a":1,"a":2}')),
                  "wrong_index": reject(lambda: p.read(target, 3, 0, code, ch)),
                  "partial": reject(lambda: p.atomic(target, b"different"))}
        target.write_bytes(data[:-1]+bytes([data[-1] ^ 1]))
        counts["corrupt"] = reject(lambda: p.read(target, 2, 0, code, ch))
        for k in p.SHARDS:
            (temp/p.name(*k)).touch()
        (temp/"copy.gz").touch()
        counts["extra"] = reject(lambda: p.audit(temp, cal, code))
        (temp/"copy.gz").unlink()
        (temp/p.name(*p.SHARDS[-1])).unlink()
        counts["missing"] = reject(lambda: p.audit(temp, cal, code))
    return counts


if __name__ == "__main__":
    work = Path(sys.argv[1])
    code = p.lock()
    cal = p.load(p.SEAL.read_bytes())["calibration"]
    out = dict(geometry=geometry(), rejects=rejects(work, cal, code),
               metamorphic=metamorphic(p.params(cal)))
    p.atomic(p.SEAL.parent/"checks.json", json.dumps(out, sort_keys=True, indent=2).encode()+b"\n")
    print("OK geometry, corruption and 1024 companion challenges")
