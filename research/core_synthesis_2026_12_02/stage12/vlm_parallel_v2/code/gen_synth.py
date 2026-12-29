#!/usr/bin/env python3
"""vlm_parallel_v2 synthetic generator (SYNTH.md, plan ebc827ce).

    gen_synth.py --split dev --out $VWORK
    gen_synth.py --split confirm --out $VWORK --after-freeze      # needs public/freeze.json

Module 0: fixed questions FR (R1/R2, 8 per base), FG (13), FL (12). Module 1: sequences T0-T7.
One split is built per run; the other split is never constructed. Confirm is compared with the stored
DEV digests only.
"""
import argparse, csv, datetime, hashlib, json, os, sys
from pathlib import Path
import numpy as np

ROOTS = {"dev": 6222101, "confirm": 6222102}
BASES = {"dev": 4, "confirm": 16}
FAMILIES, CYCLES, TAILS = 4, 20, (0, 17, 59)
WIDTHS, GAPS, PAIR_CYCLES = (1, 5, 11, 19), (1, 4, 12, 32), (3, 7, 11, 15)
T3_A, T3_B, T6_LEN = (2, 4, 8, 15), (16, 17, 31, 60), (61, 120, 240)
NORMAL, WEAK, YRANGE = 0.20, 0.09, (-0.1, 1.1)
VARIANTS = tuple(f"T{i}" for i in range(8))
N_EVENTS = dict(T0=0, T1=2, T2=3, T3=2, T4=8, T5=4, T6=3, T7=5)
R1_BASES = {"dev": (0, 1, 2, 3), "confirm": (0, 5, 10, 15)}
P, SEG, ANCHOR = 180, (45, 138), 70
KEY = 255


def check(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def rng(*k):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(list(k))))


def pulse(w):
    return np.sin(np.pi * (np.arange(w) + 0.5) / w)


def profile(split, f, u):
    s, c, e, pi = np.sin, np.cos, np.exp, np.pi
    if split == "dev":
        return (lambda: s(pi * u), lambda: c(pi * u), lambda: np.abs(u), lambda: 1 - np.abs(u))[f]()
    return (lambda: s(pi * u + 0.22 * s(2 * pi * u)) + 0.15 * c(3 * pi * u),
            lambda: 0.8 * c(pi * u) + 0.22 * s(4 * pi * u),
            lambda: e(-9 * (u + 0.32) ** 2) - 0.55 * e(-21 * (u - 0.29) ** 2),
            lambda: 0.65 * np.tanh(3 * s(pi * u + 0.27)) + 0.18 * c(2 * pi * u))[f]()


def period(mode, i):
    return (157, 197, 223, 163 + 2 * i)[mode]


def shape(split, f, L, n=None):
    return profile(split, f, 2 * np.arange(L if n is None else n) / L - 1)


def runs(m):
    d = np.flatnonzero(np.diff(np.r_[0, np.asarray(m, np.int8), 0]))
    return [(int(a), int(b)) for a, b in zip(d[::2], d[1::2])]


def width_bin(w):
    return "one" if w == 1 else "two60" if w <= 60 else "long"


def digest(a, places=None):
    a = np.asarray(a, "<f8")
    return hashlib.sha256((a if places is None else np.round(a, places) + 0.0).tobytes()).hexdigest()


def full_base(split, root, f, b):
    r = rng(root, f, b, 1, 0)
    amp, sd, phi = float(r.uniform(.10, .18)), float(r.uniform(.003, .012)), float(r.uniform(0, 2 * np.pi))
    jit = r.integers(-4, 5, size=CYCLES)
    mode, sg, w = (b + f + b // 4) % 4, 1.0 if b % 2 == 0 else -1.0, WIDTHS[(f + b // 4 + b) % 4]
    L = [period(mode, i) for i in range(CYCLES + 1)]
    at = np.r_[0, np.cumsum(L)].tolist()
    tail = TAILS[(b + f) % 3]
    T = at[CYCLES] + tail
    prof = np.concatenate([shape(split, f, L[i]) for i in range(CYCLES)] + [shape(split, f, L[CYCLES], tail)])
    bg = 0.5 + amp * prof + 0.025 * np.sin(2 * np.pi * np.arange(T) / 1260 + phi) + rng(root, f, b, 1, 1).normal(0, sd, T)
    reg = sg * NORMAL * pulse(w)
    cen = [at[i] + L[i] // 2 + int(jit[i]) for i in range(CYCLES)]
    mother = bg.copy()
    for c in cen:
        mother[c - w // 2:c - w // 2 + w] += reg

    def make():
        return mother.copy(), np.zeros(T, bool), []

    def add(v, start, h, kind):
        x, m, parts = v
        check(0 <= start and start + len(h) <= T, "injection outside the sequence")
        x[start:start + len(h)] += h
        m[start:start + len(h)] = True
        parts.append((kind, start, start + len(h)))
    V = {k: make() for k in VARIANTS}
    pt = lambda h: np.array([sg * h])
    add(V["T1"], at[5] + 32, pt(WEAK), "weak_point")
    add(V["T1"], at[13] + 32, pt(NORMAL), "normal_point")
    x, m, parts = V["T2"]
    for cyc, kind in ((6, "missing_pulse"), (14, "move_old")):
        s = cen[cyc] - w // 2
        x[s:s + w] = bg[s:s + w]
        m[s:s + w] = True
        parts.append((kind, s, s + w))
    add(V["T2"], cen[14] + 32 - w // 2, reg, "move_new")
    for c, n in ((960, T3_A[b % 4]), (2399, T3_B[b % 4])):
        add(V["T3"], c - n // 2, sg * NORMAL * pulse(n), "short_pulse")
    peak, pairs = sg * (0.12 + 0.14 * pulse(5)), []
    for slot, cyc in enumerate(PAIR_CYCLES):
        g, late = GAPS[(slot + b + f) % 4], (b // 2) % 2
        s1 = at[cyc] + (L[cyc] - 54 if late else 12)
        s2 = s1 + 5 + g
        for k in ("T4", "T5"):
            add(V[k], s1, peak, "double_peak")
            add(V[k], s2, peak, "double_peak")
        add(V["T5"], s1 + 5, np.full(g, sg * 0.12), "held_gap")
        pairs.append(dict(slot=slot, cycle=cyc, gap=g, late=late, s1=s1, e1=s1 + 5, s2=s2, e2=s2 + 5))
    n6 = T6_LEN[b % 3]
    add(V["T6"], 1080, np.full(n6, sg * 0.14), "shift")
    add(V["T6"], 1080 + n6 + 4, pt(WEAK), "weak_point")
    add(V["T6"], 2880, pt(NORMAL), "normal_point")
    for cyc in (4, 5, 6):
        add(V["T7"], at[cyc] + 36 - 3, sg * NORMAL * pulse(7), "repeated_peak")
    add(V["T7"], 0, pt(NORMAL), "edge_point")
    add(V["T7"], T - 1, pt(NORMAL), "edge_point")
    out = {}
    for k, (x, m, parts) in V.items():
        ev = [dict(start=s, end=e, kind=";".join(sorted({n for n, a, z in parts if a < e and s < z}))) for s, e in runs(m)]
        check(np.array_equal(x != mother, m) and np.isfinite(x).all(), k + " truth is not the changed support")
        check(len(ev) == N_EVENTS[k], k + " event count")
        out[k] = dict(x=x, label=m, events=ev)
    check({(e["end"] - e["start"]) for e in out["T4"]["events"]} == {5}, "T4 width")
    check([e["end"] - e["start"] for e in out["T5"]["events"]] == [10 + p["gap"] for p in pairs], "T5 width")
    mid = np.concatenate([np.arange(p["e1"], p["s2"]) for p in pairs])
    check(np.array_equal(np.flatnonzero(out["T4"]["x"] != out["T5"]["x"]), mid), "T4/T5 differ outside the gaps")
    check(sorted(p["gap"] for p in pairs) == sorted(GAPS), "one pair per gap")
    par = dict(amplitude=amp, noise_sd=sd, phi=phi, jitter=jit.tolist(), mode=mode, polarity=int(sg), reg_width=w,
               tail=tail, T=T, late=(b // 2) % 2)
    return dict(params=par, mother=mother, variants=out, pairs=pairs)


def fixed_base(split, root, f, b):
    r = rng(root, f, b, 0, 0)
    amp, sd, phi = float(r.uniform(.10, .18)), float(r.uniform(.003, .012)), float(r.uniform(0, 2 * np.pi))
    sg, w = 1.0 if b % 2 == 0 else -1.0, WIDTHS[(f + b // 4 + b) % 4]
    noise = rng(root, f, b, 0, 1).normal(0, sd, 3 * P) + 0.025 * np.sin(2 * np.pi * np.arange(3 * P) / 1260 + phi) + 0.5
    sh = amp * shape(split, f, P)
    bump = np.zeros(P)
    bump[90 - w // 2:90 - w // 2 + w] = sg * NORMAL * pulse(w)

    def part(i, peak, roll=0):
        return noise[i * P:(i + 1) * P] + np.roll(sh, roll) + (np.roll(bump, roll) if peak else 0)
    backs = dict(both=(part(0, 1), part(2, 1)), none=(part(0, 0), part(2, 0)), one=(part(0, 1), part(2, 0)),
                 phase=(part(0, 1, 19), part(2, 1, -19)))
    want = dict(both={1: -1, 0: 1}, none={1: 1, 0: -1}, one={1: 0, 0: 0}, phase={1: 0, 0: 0})
    FR = [dict(q=part(1, h), b1=x[0], b2=x[1], has_peak=h, background=k, expected=want[k][h], pair=h)
          for h in (1, 0) for k, x in backs.items()]
    base = np.concatenate([part(0, 1), part(1, 0), part(2, 1)])
    peak, FG, FL = sg * (0.12 + 0.14 * pulse(5)), [], []
    for g in GAPS:
        rec = base.copy()
        for s in (68, 73 + g):
            rec[P + s:P + s + 5] += peak
        held = rec.copy()
        held[P + 73:P + 73 + g] += sg * 0.12
        for kind, x, c, choice in (("returned", rec, (75 + g, 126), 75 + g), ("sustained", held, (75 + g, 126), None),
                                   ("all_wrong", rec, (53, 126), None)):
            row = dict(x=x, anchor=P + ANCHOR, cands=[P + t for t in c], kind=kind, gap=g, pair=g,
                       expect_add=int(kind == "returned"), expect_pos="" if choice is None else P + choice)
            FG.append(row)
            FL.append(dict(row))
    ordinary = np.concatenate([part(0, 1), part(1, 1), part(2, 1)])
    FG.append(dict(x=ordinary, anchor=P + 90, cands=[P + 53, P + 126], kind="ordinary", gap="", pair=0, expect_add=0, expect_pos=""))
    for x in [q[k] for q in FR for k in ("q", "b1", "b2")] + [q["x"] for q in FG]:
        check(np.isfinite(x).all() and x.min() > YRANGE[0] and x.max() < YRANGE[1], "fixed question outside the panel")
    for q in FG:
        check(all(P + SEG[0] <= t < P + SEG[1] and abs(t - q["anchor"]) >= 2 for t in q["cands"]), "fixed candidates")
    return dict(params=dict(amplitude=amp, noise_sd=sd, phi=phi, polarity=int(sg), reg_width=w), FR=FR, FG=FG, FL=FL, base=base)


def build(split, root=None, nb=None):
    root, nb = ROOTS[split] if root is None else root, BASES[split] if nb is None else nb
    kr, used = rng(root, KEY, KEY, KEY, 2), set()

    def key(p):
        while (h := kr.bytes(4).hex()) in used:
            pass
        used.add(h)
        return f"{p}-{split}-{h}"
    D = dict(split=split, root=root, nb=nb, T=[], FR=[], FG=[], FL=[], pairs=[], bases=[])
    for f in range(FAMILIES):
        for b in range(nb):
            u, q = full_base(split, root, f, b), fixed_base(split, root, f, b)
            D["bases"].append(dict(family=f, base=b, full=u, fixed=q))
            ks = {}
            for v in VARIANTS:
                ks[v] = key("T")
                D["T"].append(dict(key=ks[v], family=f, base=b, variant=v, **u["variants"][v]))
            for p in u["pairs"]:
                D["pairs"].append(dict(group_id=f"{split}-f{f}-b{b}-r{p['slot']}", family=f, base=b, key_T4=ks["T4"], key_T5=ks["T5"],
                                       polarity=u["params"]["polarity"], mode=u["params"]["mode"], jitter=u["params"]["jitter"][p["cycle"]], **p))
            groups = {}
            for task in ("FR", "FG", "FL"):
                for row in q[task]:
                    g = groups.setdefault(("R" if task == "FR" else "P", row["pair"]), key("H"))
                    row = dict(row, key=key(task), family=f, base=b, group=g)
                    if task == "FR" and hashlib.sha256(f"order|{g}|62101".encode()).digest()[0] % 2:
                        row["b1"], row["b2"] = row["b2"], row["b1"]
                    D[task].append(row)
    pr = rng(root, KEY, KEY, KEY, 3)
    D["order"] = {t: [D[t][i]["key"] for i in pr.permutation(len(D[t]))] for t in ("T", "FR", "FG", "FL")}
    n = FAMILIES * nb
    check([len(D[t]) for t in ("T", "FR", "FG", "FL", "pairs")] == [8 * n, 8 * n, 13 * n, 12 * n, 4 * n], "counts")
    return D


def digests(D):
    """Exact and rounded digests of every distinct waveform of the split."""
    xs = [t["x"] for t in D["T"]] + [q["x"] for t in ("FG", "FL") for q in D[t]] + [q[k] for q in D["FR"] for k in ("q", "b1", "b2")]
    xs += [z for u in D["bases"] for z in (u["full"]["mother"], u["fixed"]["base"])]
    return dict(exact=sorted({digest(x) for x in xs}), rounded=sorted({digest(x, 6) for x in xs}))


def write(D, out):
    s, now = D["split"], datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    inp, prv = Path(out) / "inputs/synth" / s, Path(out) / "private/synth" / s
    check(not inp.exists() and not prv.exists(), "split already exists")
    dg = digests(D)
    shared = None
    if s == "confirm":
        dev = json.loads((Path(out) / "private/synth/dev/digests.json").read_text())
        shared = {k: len(set(dg[k]) & set(dev[k])) for k in dg}
        check(not any(shared.values()), "a waveform repeats a DEV waveform")
    for t in ("T", "FR", "FG", "FL"):
        (inp / t).mkdir(parents=True)
    prv.mkdir(parents=True, mode=0o700)
    for t in D["T"]:
        np.save(inp / "T" / (t["key"] + ".npy"), t["x"])
    for q in D["FR"]:
        np.savez(inp / "FR" / (q["key"] + ".npz"), q=q["q"], b1=q["b1"], b2=q["b2"], group=q["group"])
    for t in ("FG", "FL"):
        for q in D[t]:
            np.savez(inp / t / (q["key"] + ".npz"), x=q["x"], seg=np.array([P + SEG[0], P + SEG[1]]), anchor=np.int64(q["anchor"]),
                     cands=np.array(sorted(q["cands"]), np.int64), group=q["group"])
    for t, ks in D["order"].items():
        (inp / f"keys_{t}.txt").write_text("".join(k + "\n" for k in ks))
    r1 = {t["key"] for t in D["T"] if t["base"] in R1_BASES[s]}
    (inp / "keys_R1.txt").write_text("".join(k + "\n" for k in D["order"]["T"] if k in r1))

    def table(name, cols, rows):
        with open(prv / name, "w", newline="") as fh:
            w = csv.DictWriter(fh, cols, extrasaction="ignore", lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    par = {(u["family"], u["base"]): u["full"]["params"] for u in D["bases"]}
    table("manifest.csv", "key family base variant T tail mode polarity reg_width late r1 array_sha256".split(),
          [dict(par[t["family"], t["base"]], **{k: t[k] for k in ("key", "family", "base", "variant")}, r1=int(t["key"] in r1),
                array_sha256=digest(t["x"])) for t in D["T"]])
    table("events_T.csv", "key event_id start end width width_bin kind family base variant".split(),
          [dict(e, key=t["key"], event_id=i, width=e["end"] - e["start"], width_bin=width_bin(e["end"] - e["start"]),
                family=t["family"], base=t["base"], variant=t["variant"]) for t in D["T"] for i, e in enumerate(t["events"])])
    table("pairs_T.csv", "group_id family base slot cycle gap late polarity mode jitter key_T4 key_T5 s1 e1 s2 e2".split(), D["pairs"])
    table("answers_FR.csv", "key group family base has_peak background expected".split(), D["FR"])
    for t in ("FG", "FL"):
        table(f"answers_{t}.csv", "key group family base kind gap expect_add expect_pos".split(), D[t])
    (prv / "digests.json").write_text(json.dumps(dg) + "\n")
    ev = {v: {} for v in VARIANTS}
    for t in D["T"]:
        for e in t["events"]:
            k = width_bin(e["end"] - e["start"])
            ev[t["variant"]][k] = ev[t["variant"]].get(k, 0) + 1
    gen = dict(plan="ebc827ce", split=s, root=D["root"], first_exposure_utc=now, numpy=np.__version__,
               generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), counts={k: len(D[k]) for k in ("T", "FR", "FG", "FL", "pairs")},
               r1_files=len(r1), events=ev, lengths=sorted({len(t["x"]) for t in D["T"]}), shared_with_dev=shared,
               files={p.relative_to(prv).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(prv.glob("*.csv"))},
               base_params=[dict(family=u["family"], base=u["base"], full=u["full"]["params"], fixed=u["fixed"]["params"]) for u in D["bases"]])
    (prv / "generator.json").write_text(json.dumps(gen, indent=1) + "\n")
    for d in (inp, prv):
        for p in d.rglob("*"):
            if p.is_file():
                os.chmod(p, 0o400)
    os.chmod(prv, 0o700)
    return gen


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=list(ROOTS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--after-freeze", action="store_true")
    a = ap.parse_args()
    if a.split == "confirm" and not (a.after_freeze and (Path(a.out) / "public/freeze.json").exists()):
        sys.exit("confirm needs --after-freeze and an existing public/freeze.json")
    g = write(build(a.split), a.out)
    print(json.dumps({k: g[k] for k in ("split", "counts", "r1_files", "shared_with_dev")} | (dict(events=g["events"], lengths=g["lengths"]) if a.split == "dev" else {})))
