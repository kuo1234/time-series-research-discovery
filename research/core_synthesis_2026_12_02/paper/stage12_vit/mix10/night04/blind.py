"""Synthetic rendered-feature controls. No data, model, label files or third-party imports."""
import hashlib
import json
import random
import sys
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
T = 1200
D = (45, 137)
BOX = ((30, 63), (90, 184))
KINDS = ("clean", "shift") + tuple(
    k + "_" + place for k in ("weak", "pair", "triple", "long")
    for place in ("edge", "inside"))
LEGAL = tuple(i for i in range(T) if 2 <= i % 60 <= 57 and
              all(i + 2 < a or i - 2 >= b for a, b in BOX))
FLANK = [tuple(j for j in range(i - 8, i + 9)
               if i // 60 == j // 60 and abs(j-i) >= 3) for i in range(T)]


def digest(b):
    return hashlib.sha256(b).hexdigest()


def pack(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def injected(m, version):
    """Design geometry only. Pass no event list to proposal/allocator."""
    if version < 2:
        return []
    offset = ((0, 59), (27, 32))[version % 2][m % 2]
    p = 60 * (5 + m % 8) + offset
    targets = [[(p, 1)], [(p, 1), (p+9, 3)],
               [(p, 2), (p+68, 1), (p+131, 3)], [(p, 85)]][version//2-1]
    return [(45, 1), (100, 80), (182, 9)] + targets


def render(seed, m, version):
    # Background texture and incidental strokes are shared across a mother's variants.
    g = random.Random(seed)
    noise = lambda: g.gauss(0, 1)
    bg = [noise() for _ in range(T)]
    maps = [[.68*e + .73*noise() for e in bg] for _ in range(4)]
    context = [noise() for _ in range(T//4)]
    strokes = [(g.randrange(202, T-12), 1, g.uniform(2.2, 5.6)) for _ in range(5)]
    if version == 1:
        strokes += [(g.randrange(202, T-12), 1, 8.5) for _ in range(3)]
    for p, n in injected(m, version):
        amp = (g.uniform(2.3, 4.2) if version in (2, 3) else
               g.uniform(6, 9) if n < 61 else g.uniform(3.2, 5.8))
        strokes.append((p, n, amp))
    for p, n, amp in strokes:
        # Context view shares both signal and nuisance, with independent visibility.
        response = g.uniform(.35, 1.25)*amp
        for col in range(p//4, (p+n-1)//4+1):
            context[col] += response
        for lane, x in enumerate(maps):
            delta = g.choice((-1, 0, 0, 0, 1)) if lane else 0
            h = amp*g.uniform(.68, 1.23)
            for j in range(p+delta-2, p+n+delta+2):
                dist = max(p+delta-j, 0, j-p-delta-n+1)
                x[j] += h * ((1, .21, .05) if not lane else (1, .74, .38))[dist]
    return maps, context


def ranks(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    out = [0]*len(values)
    for rank, i in enumerate(order):
        out[i] = rank  # continuous margin; equal values ordered by index
    return out


def scale(x):
    med = median(x)
    mad = max(1e-10, 1.4826 * median(abs(v-med) for v in x))
    return [(v-med)/mad for v in x]


def top(rows, count):
    seen = set()
    out = []
    for row in rows:
        if row[0]//60 not in seen:
            seen.add(row[0]//60)
            out.append(row)
            if len(out) == count:
                break
    return out


def proposals(maps, ctx):
    ink, raw, x, y = maps
    contrast = [v-median(ink[j] for j in FLANK[i]) for i, v in enumerate(ink)]
    z = scale(contrast)
    zz = list(map(median, zip(*map(scale, [raw, x, y]))))
    agree = list(map(min, ranks(x), ranks(y)))

    def row(s, brush=False):
        w = range(s-2, s+3)
        c = max(w, key=lambda i: (contrast[i], -abs(i-s), -i))
        f = max(w, key=lambda i: (ink[i], -abs(i-s), -i))
        score = z[c] if brush else min(z[c], max(zz[i] for i in w))
        return s, c, f, round(score, 10)

    peaks = [i for i in LEGAL if any(v[i-1] < v[i] > v[i+1] for v in (raw, x, y))]
    seeds = sorted(set().union(*[sorted(peaks, key=v.__getitem__, reverse=True)[:12]
                                  for v in (raw, agree)]))
    strength = sorted(max(0., max(contrast[i-2:i+3])) for i in LEGAL)
    from bisect import bisect_right
    def priority(i):
        return (bisect_right(strength, max(0., max(contrast[i-2:i+3])))/len(LEGAL)
                + agree[i]/T)
    e = top(map(row, sorted(seeds, key=priority, reverse=True)), 4)
    if len(e) < 4:  # retain the initial representatives; fill missing cells only
        e = top(iter(e + [row(i) for i in sorted(peaks, key=priority, reverse=True)]), 4)
    assert len(e) == 4
    coarse = [min(max(i+1, i//60*60+2), i//60*60+57) for i in range(0, T, 4)]
    aux = top(map(row, sorted(set(coarse).intersection(LEGAL),
                              key=lambda i: (-ctx[i//4], i))), 2)
    # Ink only: select the strongest contrast per cell with no cached score access.
    brush = top((row(s, True) for s in sorted(LEGAL, key=lambda i: (
        -max(contrast[i-2:i+3]), i))), 4)

    def order(q):
        return top(sorted(q, key=lambda w: -w[3]), 4)
    return dict(E=e, A=aux, U=order(e[:2]+aux), E4=order(e), I4=brush,
                E2=order(e[:2]))


def make():
    cal = [proposals(*render(94131000+m, m, 0)) for m in range(99)]
    thresholds = {k: sorted(d[k][0][3] for d in cal)[89] for k in ("U", "E4", "I4", "E2")}
    cases, design = {}, {}
    for m in range(100):
        for v in range(10):
            d = proposals(*render(94132000+m, m, v))
            key = digest(pack(d))
            assert key not in cases
            cases[key], design[key] = d, (m, v)
    return cases, design, thresholds, digest(pack(cal))


ARMS = ("D", "E2_FIXED", "FIVE", "E2_GATE", "U_FULL", "U_GATE", "U_FLOOR",
        "E4_FULL", "E4_GATE", "I4_FULL", "I4_GATE")


def batches(design):
    keys = sorted(design)
    yield "all", [keys]
    for axis, name in ((0, "mother"), (1, "variant")):
        seq = sorted(keys, key=lambda key: design[key][axis])
        yield name, [seq[i:i+10] for i in range(0, len(keys), 10)]
    for j in range(100):
        seq = keys.copy()
        random.Random(94133000+j).shuffle(seq)
        yield "r%02d" % j, [seq[i:i+10] for i in range(0, len(keys), 10)]


def allocate(cases, keys, arm, tau):
    if arm == "D":
        return {k: [] for k in keys}
    if arm in ("E2_FIXED", "FIVE"):
        return {k: cases[k]["E"][:2] for k in keys}
    pool, mode = arm.split("_")
    start = int(mode == "FLOOR")
    out = {k: cases[k][pool][:start] for k in keys}
    eligible = [(-w[3], k, j) for k in keys for j, w in enumerate(cases[k][pool])
                if j >= start and (mode != "GATE" or w[3] > tau[pool])]
    for _, k, j in sorted(eligible)[:(2-start)*len(keys)]:
        out[k].append(cases[k][pool][j])
    n = sum(map(len, out.values()))
    assert n <= 2*len(keys) and (mode == "GATE" or n == 2*len(keys))
    assert all(ws == cases[k][pool][:len(ws)] for k, ws in out.items())
    return out


def decisions(cases, design, tau):
    for split, groups in batches(design):
        for arm in ARMS:
            out = {}
            for keys in groups:
                out.update(allocate(cases, keys, arm, tau))
            yield split, arm, out


def seal(data):
    cases, design, tau, cal = data
    # Pool + prefix lengths and fixed rules determine every window and both readouts.
    h = hashlib.sha256()
    sizes = {}
    for split, arm, out in decisions(cases, design, tau):
        h.update(pack([split, arm, [len(out[k]) for k in sorted(cases)]]))
        if split == "all":
            sizes[arm] = sum(map(len, out.values()))
    return dict(files=len(cases), thresholds=tau, calibration_sha256=cal,
                prediction_sha256=digest(pack(cases)), design_sha256=digest(pack(design)),
                batches_sha256=digest(pack(list(batches(design)))),
                quotas_sha256=h.hexdigest(), sent=sizes,
                code={p: digest((HERE/p).read_bytes()) for p in ("blind.py", "PLAN.md")})


if __name__ == "__main__":
    data = make()
    if len(sys.argv) == 2:
        with Path(sys.argv[1]).open("xb") as stream:
            stream.write(pack(data))
    print(json.dumps(seal(data), indent=2, sort_keys=True))
