"""Separate opening step. Verify every prediction digest before reconstructing event identities."""
import csv
import hashlib
import io
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline as p
from pipeline import world, rules, np

ARMS = rules.ALL
BASE = ARMS.index("G_HARD")
TEST = ARMS.index("ALT")
OUT = p.SEAL.parent
CLS = "isl"
SUFFIX = ("den", "hit", "gain", "lost", "eq", "eq_gain", "eq_lost", "e2_gain",
          "e2_lost", "paired_gain", "paired_lost", "D", "vs_D", "all")
COLS = ("files clean clean_active active silent zero_final sent normal empty normal5 "
        "eq_normal eq_empty eq_normal5 paired_normal paired_normal5 up covered D_normal "
        "spill spill_new repeat touch_s ref_long lost_any e2_long e2_lost_any paired_long "
        "paired_lost_any").split()+[j+"_"+k for j in CLS for k in SUFFIX]
I = {k: i for i, k in enumerate(COLS)}


def table(name, rows):
    f = io.StringIO()
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    p.atomic(OUT/(name+".csv"), f.getvalue().encode())


def targets(ev, q):
    return frozenset(e for e in ev if any(e[0] <= c < e[1] for c in q))


def measure(r, v, row, decisions):
    n, ev = world.events(r, v)
    covered = frozenset(e for e in ev if any(e[0] < h and e[1] > l for l, h in world.BOX))
    unseen = set(ev)-covered
    old = targets(ev, world.D)
    assert old <= covered
    types = [{e for e in ev if e[1]-e[0] == 1}, {e for e in ev if e[1]-e[0] <= 60},
             {e for e in ev if e[1]-e[0] > 60}]
    short, long = types[1:]
    d_fp = sum(not any(a <= x < h for a, h in ev) for x in world.D)
    raw = tuple(c for c, _ in row["raw"])
    memo = {}
    def stats(q):
        q = tuple(q)
        if q in memo:
            return memo[q]
        assert len(set(q) | set(world.D)) == len(q)+len(world.D)
        assert len(q) == len({c//60 for c in q}) <= 4
        assert all(abs(a-b) >= 5 for j, a in enumerate(q) for b in q[:j])
        normal = empty = nz = 0
        touched = set()
        for c in q:
            s = rules.seed(c)
            assert 0 <= s-2 <= c <= s+2 < n and (s-2)//60 == (s+2)//60
            assert not any(s-2 < h and s+3 > l for l, h in world.BOX)
            normal += not any(l <= c < h for l, h in ev)
            amount = 0
            for e in ev:
                overlap = max(0, min(e[1], s+3)-max(e[0], s-2))
                if overlap:
                    touched.add(e)
                    amount += overlap
            nz += 5-amount
            empty += not amount
        ids = targets(ev, q)
        memo[q] = (ids-covered, ids, normal, empty, nz, len(touched & short & unseen))
        return memo[q]
    base, _, fp, *_ = stats(decisions["G_HARD"])
    e2 = stats(raw[:2])[0]
    result = []
    for arm in ARMS:
        q = decisions[arm]
        h, ids, norm, empty, n5, touch = stats(q)
        eq, _, en, ee, e5, _ = stats(raw[:len(q)])
        pair = "RAW"+arm if arm.startswith("ADD") else (
            "RAW_POOL" if arm == "POOL" else "E2" if arm == "ALT_FIX" else "G_HARD")
        other, _, pn, _, p5, _ = stats(decisions[pair])
        if "ADD" in arm:
            assert q[:2] == list(raw[:2]) and not (e2-h)
        costs = [1, not ev, not ev and bool(q), bool(q), not q, not (q or world.D),
                 len(q), norm, empty, n5, en, ee, e5, pn, p5, norm > fp,
                 len(covered), d_fp, len(ids & covered), len((ids & covered)-old),
                 len(q)-norm-len(ids-old), touch, bool(base & long), bool((base-h) & long),
                 bool(e2 & long), bool((e2-h) & long), bool(other & long), bool((other-h) & long)]
        sets = (unseen, h, h-base, base-h, eq, h-eq, eq-h, h-e2, e2-h, h-other,
                other-h, old, ids-old, set(ev))
        costs.extend(len(s & cls) for cls in types for s in sets)
        assert len(costs) == len(COLS) and costs[I["repeat"]] >= 0
        result.append(costs)
    return result


def opened(work, seal, stage, count):
    ch = p.digest(p.pack(seal["calibration"]))
    data = np.zeros((count, 64, len(ARMS), len(COLS)), dtype=np.int16)
    peaks = np.zeros((count, 64, 5))
    cases = {}
    for first in range(0, count, 128):
        h = hashlib.sha256()
        for ix, rows, choices in p.groups(work, stage, first, seal["code"], ch, seal["shards"]):
            h.update(p.pack([ix, choices]))
            for (r, v), row, z in zip(ix, rows, choices, strict=True):
                x = np.asarray(measure(r, v, row, z), dtype=np.int16)
                data[r, v] = x
                peaks[r, v] = row["maxima"]
                if stage != 3:
                    continue
                a = x[TEST]
                for key, flag in (("lost_long", a[I["lost_any"]]),
                                  ("lost_single", a[I["i_lost"]]),
                                  ("false_clean", a[I["clean_active"]]),
                                  ("rescued_long", a[I["l_gain"]]),
                                  ("global_miss", a[I["l_den"]] and row["maxima"][0] < 3.5),
                                  ("spill", a[I["spill_new"]])):
                    if flag:
                        n, ev = world.events(r, v)
                        if key in cases and (n, r, v) >= tuple(cases[key]["order"]):
                            continue
                        cases[key] = dict(order=[n, r, v], events=ev, D=world.D,
                                          base=z["G_HARD"], ALT=z["ALT"], peaks=row["maxima"])
        assert seal["allocations"][f"{stage}-{first}"] == h.hexdigest()
    assert np.all(data[..., I["files"]] == 1)
    for kind in CLS:
        def col(field):
            return data[..., I[kind+"_"+field]]
        assert np.all(col("hit") <= col("den"))
        assert np.all(col("vs_D") >= col("hit"))
        assert np.all(col("hit")-col("hit")[:, :, BASE:BASE+1] == col("gain")-col("lost"))
        assert np.all(col("hit")-col("eq") == col("eq_gain")-col("eq_lost"))
    if stage == 3:
        p.atomic(OUT/"cases.json", json.dumps(cases, sort_keys=True, indent=2).encode()+b"\n")
    return data, peaks


def ratio(a, b):
    return float(a/b) if b else "NA"


def summary(data, peaks, stage):
    count = len(data)
    files = count*64
    root = data.astype(np.int32).sum(axis=1, dtype=np.int32)
    totals = root.sum(axis=0)
    rows = []
    for j, arm in enumerate(ARMS):
        z = dict(zip(COLS, map(int, totals[j])))
        z.update(roots=count,
                 root_loss=int((root[:, j, I["lost_any"]] > 0).sum()),
                 roots_at_risk=int((root[:, j, I["ref_long"]] > 0).sum()),
                 root_e2_loss=int((root[:, j, I["e2_lost_any"]] > 0).sum()),
                 roots_e2_at_risk=int((root[:, j, I["e2_long"]] > 0).sum()))
        rows.append(dict(arm=arm, **z))
    table(stage, rows)
    if stage != "held":
        return
    # Group by observed duration, nominal challenge, phase, geometry, noise and pairing.
    groups = {}
    for r in range(count):
        for b in range(16):
            n, small, (a, h), cv = world.layout(r, b)
            for k in range(4):
                labels = [("family", world.FAMILIES[r % 8]), ("length", n),
                          ("pair", ("clean", "short", "large", "both")[k])]
                if k:
                    labels.append(("covered", str(cv)))
                if k & 2:
                    labels += [("duration", h-a), ("long_phase", a % 60),
                               ("long_spike", (r//8+b) % 2 == 0),
                               ("occupancy", (str(world.LENGTHS[b])+"pt" if b < 3 else
                                              str(world.LENGTHS[b])+"pct"))]
                if k & 1:
                    labels.extend([("short_width", small[0][1]-small[0][0]),
                                   ("short_phase", small[0][0] % 60),
                                   ("dense", len(small) == 2)])
                for label in labels:
                    groups.setdefault(label, []).append(64*r+4*b+k)
    flat = data.reshape(files, len(ARMS), -1)
    peak = peaks.reshape(files, -1)
    report, diag = [], []
    for (factor, level), ix in groups.items():
        chunk = flat[ix]
        part = chunk.sum(axis=0)
        for arm in ("G_OPEN", "G_HARD", "G_HALF", "G_LOCK", "BLOCK", "LOW",
                    "NORMAL", "SHIFT", "ALT", "E2", "POOL"):
            z = dict(zip(COLS, map(int, part[ARMS.index(arm)])))
            report.append(dict(factor=factor, level=level, arm=arm,
                               **{k: z[k] for k in ("files", "clean", "clean_active", "sent",
                                   "normal", "normal5", "spill", "s_den", "s_hit", "s_gain",
                                   "s_lost", "i_den", "i_hit", "i_lost", "l_den", "l_hit",
                                   "l_gain", "l_lost", "ref_long", "lost_any")}))
        for j, k in enumerate(rules.STATS):
            values = peak[ix, j]
            diag.append(dict(factor=factor, level=level, method=k, files=len(ix),
                             over=int((values >= 3.5).sum()), median=np.median(values),
                             q10=np.quantile(values, .1), q90=np.quantile(values, .9)))
    table("buckets", report)
    table("strength", diag)
    bootstrap(root)
    # Paired co-occurrence control, same background, eligible target and anchors.
    matched = []
    for tag, k1, k2, field in [("short", 1, 3, "s"), ("long", 2, 3, "l")]:
        for j, arm in enumerate(ARMS):
            # In the 600-point 10% stratum the large event is short; exclude
            # those pairs from both comparisons to avoid changing denominators.
            mask = data[:, 2::4, j, I["l_den"]] > 0
            x, y = (data[:, k::4, j, I[field+"_hit"]][mask] for k in (k1, k2))
            matched.append(dict(target=tag, arm=arm, pairs=len(x), alone=int(x.sum()),
                                combined=int(y.sum()), worse=int((y < x).sum()),
                                better=int((y > x).sum())))
    table("interaction", matched)


def bootstrap(root):
    n = len(root)
    rng = np.random.default_rng(91190009)
    weights = rng.multinomial(n, np.full(n, 1/n), size=10000).astype(float)
    intervals, deletion = [], []
    for j, name in enumerate(ARMS):
        arm, base = root[:, j], root[:, BASE]
        def delta(k):
            return arm[:, I[k]]-base[:, I[k]]
        measures = {k+"_recall": (delta(k+"_hit"), arm[:, I[k+"_den"]]) for k in CLS}
        measures.update({k: (delta(k), arm[:, I["files"]]) for k in
                         ("normal", "normal5", "sent", "empty")})
        measures.update(clean_rate=(arm[:, I["clean_active"]], arm[:, I["clean"]]),
                        risk_file=(arm[:, I["lost_any"]], arm[:, I["ref_long"]]),
                        risk_root=(arm[:, I["lost_any"]] > 0, arm[:, I["ref_long"]] > 0),
                        risk_e2=(arm[:, I["e2_lost_any"]], arm[:, I["e2_long"]]),
                        risk_pair=(arm[:, I["paired_lost_any"]], arm[:, I["paired_long"]]))
        if name == "ALT":
            measures["no_D_loss"] = (np.zeros(n), arm[:, I["l_D"]])
        m = np.column_stack([a for pair in measures.values() for a in pair]).astype(float)
        rep = weights @ m
        for h, (metric, (a, b)) in enumerate(measures.items()):
            ok = rep[:, 2*h+1] > 0
            ci = np.quantile(rep[ok, 2*h]/rep[ok, 2*h+1], [.025, .975]) if ok.any() else ("NA", "NA")
            intervals.append(dict(arm=name, metric=metric, estimate=ratio(a.sum(), b.sum()),
                                  low=ci[0], high=ci[1], zero=int((~ok).sum())))
            for i, fam in enumerate(world.FAMILIES):
                g = np.arange(n) % 8 == i
                deletion.append(dict(arm=name, metric=metric, family=fam, num=a[g].sum(),
                                     den=b[g].sum(), only=ratio(a[g].sum(), b[g].sum()),
                                     leave_out=ratio(a[~g].sum(), b[~g].sum())))
    table("intervals", intervals)
    table("family", deletion)


if __name__ == "__main__":
    work = p.Path(sys.argv[1])
    code = p.lock()
    seal = p.load(p.SEAL.read_bytes())
    assert seal == p.audit(work, p.calibrate(), code)
    print("pre-opening verification OK", flush=True)
    for stage, count, label in [(2, 128, "dev"), (3, 512, "held")]:
        data, peaks = opened(work, seal, stage, count)
        summary(data, peaks, label)
        print(label, "scored", count, count*64, flush=True)
