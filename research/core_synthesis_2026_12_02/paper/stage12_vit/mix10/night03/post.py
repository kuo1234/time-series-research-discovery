"""Post-opening alternatives using only previously emitted windows and vetoes."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path

from measure import evaluate, write
from synthetic import ROOT, REPS, digest, version, fixture


def policies(arms):
    def pairs(key):
        windows, t, drop = arms[key]
        assert not drop
        return list(zip(windows, t))

    first, second = pairs("EDGE2")
    accepted = pairs("ASK2")
    refill = pairs("REFILL2")
    offers = {
        "FIRST": [first],
        "ALWAYS2": [first, second],
        "ASK": accepted,
        "REFILL": refill,
        "FALLBACK": accepted or [first],
        "KEEP1": [first]+([second] if second in accepted else []),
        "KEEP1_REFILL": [first]+[r for r in refill if r != first][:1],
        "EDGE_OR_SEED": [(w, w if abs(t-w) == 2 else t) for w, t in accepted],
    }
    out = {}
    for tag, rows in offers.items():
        out[tag] = [[w for w, _ in rows], [t for _, t in rows], []]
    return out


def run(folder, dest):
    seal = json.loads((ROOT/"results/seal.json").read_bytes())
    buf = gzip.decompress((folder/"predictions.gz").read_bytes())
    assert seal["files"] == version() and digest(buf) == seal["prediction"]
    rows = defaultdict(Counter)
    for i, raw in enumerate(buf.splitlines()):
        for scene, pred in json.loads(raw).items():
            options = policies(pred["arms"])
            pred["arms"].update(options)
            scores, _ = evaluate(scene, i, pred)
            _, events = fixture(i, scene)

            def ids(pts):
                return {(a, b) for a, b in events if any(a <= t < b for t in pts)}

            prior = ids(pred["old"])
            short = {r for r in events if r[1]-r[0] <= 60}
            for key, (_, points, _) in options.items():
                result = scores[key].copy()
                actual = ids(points)-prior
                assert result["gain_s"] == len(actual & short)
                for name, baseline in [("first", options["FIRST"][1]), ("full", options["ALWAYS2"][1]),
                                       ("quota", options["ALWAYS2"][1][:len(points)])]:
                    other = ids(baseline)-prior
                    result[name+"_lost_s"] = len((other-actual) & short)
                    result[name+"_lost_i"] = sum(b-a == 1 for a, b in other-actual)
                    result[name+"_lost_l"] = len((other-actual)-short)
                    result[name+"_only_s"] = len((actual-other) & short)
                rows[scene, key].update(result)
    assert all(v["files"] == REPS for v in rows.values())
    write(dest, "post.csv", [dict(scene=s, arm=a, **v) for (s, a), v in sorted(rows.items())])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("checks required")
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("dest", type=Path)
    args = ap.parse_args()
    run(args.folder, args.dest)
