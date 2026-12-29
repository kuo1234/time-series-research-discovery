"""Open the additional replication only after checking all sealed shards."""
import sys
from collections import Counter, defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from replicate import p, world, FILE, code_hash, read, path
import score


def stats(centers, ref, events, eligible):
    hit = score.targets(eligible, centers)
    prior = score.targets(eligible, ref)
    normal = sum(not any(a <= c < h for a, h in events) for c in centers)
    amounts = [sum(max(0, min(c+3, h)-max(c-2, a)) for a, h in events) for c in centers]
    ans = Counter(files=1, sent=len(centers), active=bool(centers), normal=normal,
                  empty=amounts.count(0), normal5=5*len(amounts)-sum(amounts),
                  clean=not events, triggered=not events and bool(centers))
    for k, group in (("i", {e for e in eligible if e[1]-e[0] == 1}),
                     ("s", {e for e in eligible if e[1]-e[0] <= 60}),
                     ("l", {e for e in eligible if e[1]-e[0] > 60})):
        ans[k+"_den"] += len(group)
        ans[k] += len(hit & group)
        ans[k+"_lost"] += len((prior-hit) & group)
        ans[k+"_gain"] += len((hit-prior) & group)
    return ans


def run(work):
    code = code_hash()
    seal = p.load(FILE.read_bytes())
    assert code == seal["code"]
    assert set(seal["pins"]) == {x.name for x in work.glob("*.gz")}
    for i in range(0, 513, 16):
        assert seal["pins"][path(work, i).name] == read(work, i, code)[0]
    for_test = defaultdict(Counter)
    for t, (ll, *short) in enumerate(read(work, 512, code)[1]):
        frac = (.1, .25, .45, .5, .55, .75)[t//100]
        lo = (3000-round(3000*frac))//2
        for j, ss in enumerate(short, 2):
            for_test[str(frac)][f"A{j}_long"] += int(any(lo <= c < 3000-lo for c in ll))
            for_test[str(frac)][f"A{j}_spike"] += int(1500 in ss)
    p.atomic(FILE.parent/"repeated.json", p.pack(for_test)+b"\n")
    out = defaultdict(Counter)
    duration = defaultdict(Counter)
    for i in range(0, 512, 16):
        for t, (ll, *short) in enumerate(read(work, i, code)[1]):
            r, v = i+t//64, t % 64
            n, events = world.events(r, v)
            uncovered = {e for e in events if not any(e[0] < b and e[1] > a for a, b in world.BOX)}
            full = [ll+ss for ss in short]
            matched = [q[:min(map(len, full))] for q in full]
            extra = [[c for c in q if not any(c-2 < b and c+3 > a for a, b in world.BOX)]
                     for q in full]
            if v & 2:
                a, b = world.layout(r, v//4)[2]
                group = (str(world.LENGTHS[v//4])+("pt" if v//4 < 3 else "pct"), n)
                duration[group].update(files=1, detected=any(a <= c < b for c in ll),
                                       any_anchor=bool(ll), long_proposals=len(ll))
            for tag, choices, eligible in (("full", full, set(events)), ("outside", extra, uncovered),
                                           ("equal", matched, set(events))):
                for j, q in enumerate(choices, 2):
                    out[tag, j].update(stats(q, choices[0], events, eligible))
    score.table("replica", [dict(mode=tag, arm="A"+str(j), **d) for (tag, j), d in out.items()])
    score.table("replica_length", [dict(label=l, n=n, **d) for (l, n), d in duration.items()])
    print("OK: 600 deep-only cases and 32768 paired cases")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
