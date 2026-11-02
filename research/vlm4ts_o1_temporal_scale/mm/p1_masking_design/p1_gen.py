"""P1 synthetic masking-falsification generator (independent of MM-1's mm_gen.py: new backgrounds,
shapes, T, seeds). Writes series .npy + events JSON. Labels are synthetic ground truth by construction.
Usage: python3 p1_gen.py <out_dir>"""
import sys, os, json, hashlib, numpy as np

T, W, S, OVL = 6000, 240, 60, 3
BASE = 20261102; NSEED = 5
BGS = ("TT", "RG", "OU"); SHAPES = ("BUMP", "BURST")
H1_CELLS = [(R, L) for R in (1, 2, 3, 5) for L in (30, 120, 240)]
H2_CELLS = [(1, 480)]
EDGE, GAP = 300, 480                      # min distance to series edges / between occurrences (pts)
RARE_LEN = 240

def ar1(n, phi, g):
    e = g.normal(size=n) * np.sqrt(1 - phi ** 2); x = np.empty(n); x[0] = g.normal()
    for t in range(1, n): x[t] = phi * x[t - 1] + e[t]
    return x

def background(bg, g):
    t = np.arange(T)
    if bg == "TT":
        return np.sin(2 * np.pi * t / 37) + 0.6 * np.sin(2 * np.pi * t / 91 + g.uniform(0, 2 * np.pi)) + 0.25 * ar1(T, 0.6, g)
    if bg == "RG":
        x = np.empty(T); p = 0; st = int(g.integers(2))
        while p < T:
            n = int(g.integers(400, 901)); seg = np.arange(p, min(T, p + n))
            x[seg] = (0.6 * np.sin(2 * np.pi * seg / 50)) if st == 0 else (1.2 * np.sin(2 * np.pi * seg / 25) + 0.8)
            p += n; st ^= 1
        return x + 0.2 * g.normal(size=T)
    if bg == "OU":
        return 2.0 * ar1(T, 0.99, g) + 0.1 * g.normal(size=T)
    raise ValueError(bg)

def shape(kind, L, sd):
    u = np.arange(L)
    if kind == "BUMP":
        return 2.5 * sd * np.exp(-0.5 * ((u - (L - 1) / 2) / max(L / 6, 0.5)) ** 2)
    if kind == "BURST":
        return 2.0 * sd * np.sin(2 * np.pi * u / 8) * np.hanning(L + 2)[1:-1] if L > 1 else np.array([2.0 * sd])
    raise ValueError(kind)

def place(R, L, g, extra=0):
    """R non-overlapping starts with >= GAP between occurrences and EDGE to edges (rejection sampling)."""
    for _ in range(10000):
        a = np.sort(g.integers(EDGE, T - EDGE - L, size=R + extra))
        if np.all(np.diff(a) >= L + GAP) or R + extra == 1: return [int(v) for v in a]
    raise RuntimeError("placement failed")

def windows_containing(a, b, full=True):
    n = (T - W) // S + 1
    return [j for j in range(n) if (S * j <= a and S * j + W - 1 >= b) if full] if full else \
           [j for j in range(n) if S * j <= b and S * j + W - 1 >= a]

def gen(out):
    os.makedirs(out, exist_ok=True); man = []
    for bi, bg in enumerate(BGS):
        for s in range(NSEED):
            g0 = np.random.default_rng([BASE, bi, s]); x0 = background(bg, g0); sd = float(x0.std())
            def put(name, x, ev, meta):
                np.save(os.path.join(out, name + ".npy"), x.astype(np.float64))
                man.append(dict(name=name, bg=bg, seed=s, events=ev, sha256=hashlib.sha256(x.astype(np.float64).tobytes()).hexdigest(), **meta))
            put(f"{bg}_s{s}_CLEAN", x0, [], dict(kind="CLEAN", R=0, L=0, shape=None, rare=None))
            for ci, (R, L) in enumerate(H1_CELLS + H2_CELLS):
                for sh in SHAPES:
                    g = np.random.default_rng([BASE, bi, s, ci, SHAPES.index(sh)])
                    starts = place(R, L, g); y = x0.copy(); w = shape(sh, L, sd)
                    for a in starts: y[a:a + L] += w                         # identical waveform at every occurrence
                    put(f"{bg}_s{s}_{sh}_R{R}_L{L}", y, [[a, a + L - 1] for a in starts],
                        dict(kind="H2" if (R, L) in H2_CELLS else "H1", R=R, L=L, shape=sh, rare=None))
            for sh in SHAPES:                                                # H4: rare normal mode (unlabelled)
                g = np.random.default_rng([BASE, bi, s, 99, SHAPES.index(sh)])
                a, r = place(1, max(120, RARE_LEN), g, extra=1)
                if g.integers(2): a, r = r, a
                y = x0.copy(); y[a:a + 120] += shape(sh, 120, sd)
                tt = np.arange(r, r + RARE_LEN); y[tt] += 0.8 * sd * np.sin(2 * np.pi * tt / 12)   # one-off normal regime
                put(f"{bg}_s{s}_{sh}_RARE", y, [[a, a + 119]], dict(kind="H4", R=1, L=120, shape=sh, rare=[r, r + RARE_LEN - 1]))
    design = dict(T=T, W=W, S=S, OVL=OVL, BASE=BASE, NSEED=NSEED, BGS=BGS, SHAPES=SHAPES, H1_CELLS=H1_CELLS, H2_CELLS=H2_CELLS,
                  EDGE=EDGE, GAP=GAP, RARE_LEN=RARE_LEN, n_series=len(man), n_windows_per_series=(T - W) // S + 1,
                  encodes_total=len(man) * ((T - W) // S + 1))
    json.dump(dict(design=design, series=man), open(os.path.join(out, "manifest.json"), "w"), indent=1)
    return design, man

if __name__ == "__main__":
    d, _ = gen(sys.argv[1]); print(json.dumps(d))
