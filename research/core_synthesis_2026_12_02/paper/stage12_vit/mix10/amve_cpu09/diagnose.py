"""Post-opening attribution. No new selection or tuning on study outcomes."""
import sys
from collections import Counter, defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline as p
from pipeline import rules, world, np
from score import table, targets
from replicate import infer


def run(work):
    seal = p.load(p.SEAL.read_bytes())
    code = p.lock()
    ch = p.digest(p.pack(seal["calibration"]))
    stats = defaultdict(Counter)
    errors = Counter()
    rows = []
    for stage, first in p.SHARDS:
        if stage != 3:
            continue
        file = work/p.name(stage, first)
        block, h = p.read(file, stage, first, code, ch)
        assert h == seal["shards"][file.name]
        rows.extend(block)
        for t, item in enumerate(block):
            r, v = first+t//64, t % 64
            n, events = world.events(r, v)
            eligible = {e for e in events if not any(e[0] < b and e[1] > a for a, b in world.BOX)}
            short = {e for e in eligible if e[1]-e[0] <= 60}
            long = eligible-short
            q = item["picks"]
            assert q["ALT"] == q["NORMAL"][:len(q["ALT"])]
            peak = dict(zip(rules.STATS, item["maxima"]))
            for arm, stat in [("G_HARD", "G"), ("NORMAL", "NORMAL"), ("ALT", "NORMAL"),
                              ("BLOCK", "BLOCK"), ("LOW", "LOW"), ("SHIFT", "SHIFT")]:
                # Stored inter-stage strengths were rounded at 1e-6. Check for ambiguity.
                assert peak[stat] != 3.5
                cut = int(peak[stat] > 3.5)
                locked = targets(eligible, q[arm][:cut])
                hit = targets(eligible, q[arm])
                assert cut <= len(q[arm])
                row = dict(files=1, anchors=cut, via_anchor=len(locked & long),
                           via_short_only=len((hit-locked) & long), short_via_anchor=len(locked & short),
                           missed=len(long-hit), no_anchor=int(bool(long) and not cut))
                stats[arm, "all"].update(row)
                if v & 2:
                    stats[arm, str(world.LENGTHS[v//4])+("pt" if v//4 < 3 else "pct")].update(row)
            for field, cls in [("short", short), ("long", long)]:
                g, normal, alt = [targets(cls, q[j]) for j in ("G_HARD", "NORMAL", "ALT")]
                assert alt <= normal
                errors.update({field+"_vanish": len(g-normal), field+"_veto": len((g & normal)-alt),
                               field+"_normal_new_veto": len((normal-g)-alt),
                               field+"_net_new": len(alt-g), field+"_normal_lost_to_gate": len(normal-alt)})
    table("routes", [dict(arm=k, bucket=l, **z) for (k, l), z in stats.items()])
    # 45% occupancy counterexample. A tiny change to the background distribution
    # can change both MAD and the minimum of the 47 moving averages.
    for tag in ("tied", "uniform", "gaussian", "two_levels"):
        x = np.zeros((7, 3000))
        rng = np.random.default_rng(91190017)
        if tag == "uniform":
            x[6] = rng.uniform(-1, 1, 3000)
        if tag == "gaussian":
            x[6] = rng.normal(size=3000)
        if tag == "two_levels":
            x[6, ::5] = -1
        x[6, 825:2175] += 9
        ll = infer(x)[0]
        errors["counter_"+tag] = int(any(825 <= c < 2175 for c in ll))
    p.atomic(p.SEAL.parent/"causes.json", p.pack(errors)+b"\n")
    # All positive budget levels with actual 128-file groups. Use stored maps'
    # predictions, change only which other anonymous records compete.
    changes = Counter()
    for i in range(1024):
        x = rows[i]
        peers = [rows[(i+j*197) % len(rows)] for j in range(1, 128)]
        before = rules.allocate([x]+peers)[0]
        for op, z in (("replace", rules.allocate([x]+[rows[(i+j*257) % len(rows)]
                                                     for j in range(1, 128)])[0]),
                      ("reverse", rules.allocate(peers[::-1]+[x])[-1]),
                      ("copy", rules.allocate([x,x]+peers[1:])[1])):
            for key in before:
                changes[op+"_"+key] += int(z[key] != before[key])
                if key in rules.LOCAL or op == "reverse":
                    assert z[key] == before[key]
    p.atomic(p.SEAL.parent/"fullbatch.json", p.pack(changes)+b"\n")
    print("OK ordered gate prefix, route identities and 1024 groups of 128")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
