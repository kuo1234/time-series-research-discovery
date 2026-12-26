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


def full_base(split, root, f, b, shift=False, cycles=CYCLES):
    r = rng(root, f, b, 1, 0)
    amp, sd, phi = float(r.uniform(.10, .18)), float(r.uniform(.003, .012)), float(r.uniform(0, 2 * np.pi))
    jit = r.integers(-4, 5, size=cycles)
    mode, sg, w = (b + f + b // 4) % 4, 1.0 if b % 2 == 0 else -1.0, WIDTHS[(f + b // 4 + b) % 4]
    L = [period(mode, i) for i in range(cycles + 1)]
    if shift:
        L=[round(v*(.9 if i<cycles//2 else 1.1)) for i,v in enumerate(L)];sd*=1.5
    at = np.r_[0, np.cumsum(L)].tolist()
    tail = TAILS[(b + f) % 3]
    T = at[cycles] + tail
    prof = np.concatenate([shape(split, f, L[i]) for i in range(cycles)] + [shape(split, f, L[cycles], tail)])
    bg = 0.5 + amp * prof + 0.025 * np.sin(2 * np.pi * np.arange(T) / 1260 + phi) + rng(root, f, b, 1, 1).normal(0, sd, T)
    reg = sg * NORMAL * pulse(w)
    cen = [at[i] + L[i] // 2 + int(jit[i]) for i in range(cycles)]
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




def stress_base(split, root, f, b, shift=False, cycles=CYCLES):
    r = rng(root, f, b, 1, 0)
    amp, sd, phi = float(r.uniform(.10, .18)), float(r.uniform(.003, .012)), float(r.uniform(0, 2 * np.pi))
    jit = r.integers(-4, 5, size=cycles)
    mode, sg, w = (b + f + b // 4) % 4, 1.0 if b % 2 == 0 else -1.0, WIDTHS[(f + b // 4 + b) % 4]
    L = [period(mode, i) for i in range(cycles + 1)]
    if shift:
        L=[round(v*(.9 if i<cycles//2 else 1.1)) for i,v in enumerate(L)];sd*=1.5
    at = np.r_[0, np.cumsum(L)].tolist()
    tail = TAILS[(b + f) % 3]
    T = at[cycles] + tail
    prof = np.concatenate([shape(split, f, L[i]) for i in range(cycles)] + [shape(split, f, L[cycles], tail)])
    bg = 0.5 + amp * prof + 0.025 * np.sin(2 * np.pi * np.arange(T) / 1260 + phi) + rng(root, f, b, 1, 1).normal(0, sd, T)
    reg = sg * NORMAL * pulse(w)
    cen = [at[i] + L[i] // 2 + int(jit[i]) for i in range(cycles)]
    mother = bg.copy()
    for c in cen:
        mother[c - w // 2:c - w // 2 + w] += reg

    return mother,sg
