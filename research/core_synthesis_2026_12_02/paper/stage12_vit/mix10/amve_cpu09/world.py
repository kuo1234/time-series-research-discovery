"""Artificial visual maps. Only matrices leave views(); layout() is for the later scorer."""
import numpy as np

LENS = (600, 3000, 12000)
LENGTHS = (61, 62, 120, 10, 25, 35, 40, 45, 50, 55, 65, 75, 35, 45, 50, 65)
SHORT = (1, 2, 4, 8, 16, 32, 60)
FAMILIES = ("plain", "hetero", "drift", "offset", "hard", "wide", "faint", "mixed")
D = (14, 42)
BOX = ((10, 19), (35, 50))


def layout(root, block):
    f, j = root % 8, root // 8
    n = LENS[(j+block+f) % 3]
    code = LENGTHS[block]
    length = code if block < 3 else n*code//100
    width = SHORT[(j+3*block+2*f) % len(SHORT)]
    twin = (j+block) % 3 == 0 and width <= 8
    gap = (1, 4, 9)[(j//3+f+block) % 3]
    span = 2*width+gap if twin else width
    # Position both events away from each other, including the shortest high-occupancy case.
    rng = np.random.default_rng([91190002, root, block])
    lo = 68+span+6
    a = int(rng.integers(lo, n-length+1))
    phase = (0, 59, 2, 30, 45, 15)[(j+block*5+f) % 6]
    starts = list(range(60+phase, a-span-4, 60))
    p = int(rng.choice(starts)) if starts else 64
    small = [(p, p+width)]
    if twin:
        small.append((p+width+gap, p+span))
    assert small[-1][1] < a and a+length <= n
    covered = ([], [(13, 16)], [(47, 57)], [(38, 57)])[((j//2)+block+f) % 4]
    return n, small, (a, a+length), covered


def events(root, v):
    n, small, large, covered = layout(root, v//4)
    parts = (covered if v % 4 else []) + (small if v & 1 else []) + ([large] if v & 2 else [])
    assert all(0 <= l < h <= n for l, h in parts)
    assert all(a[1] < b[0] for a, b in zip(parts, parts[1:]))
    return n, parts


def views(stage, r, block, clean_only=False):
    """Seven precomputed evidence lanes, with shared disturbances in all four versions."""
    n, small, large, covered = layout(r, block)
    rng = np.random.default_rng([91190001, stage, r, block])
    f, j = r % 8, r//8
    normal = rng.standard_normal
    x = .78*normal((7, n)) + .62*normal(n)
    # Common visual texture, nonstationarity, and hard normal strokes.
    tex = np.repeat(normal((7, (n+14)//15)), 15, axis=1)[:, :n]
    x[4:] = .7*x[4:] + .7*tex[4:]
    if f in (1, 7):
        x[:, n//2:] *= 1.6
    if f in (2, 7):
        x += np.linspace(-1., 2.4, n)
    if f in (4, 7):
        for p in rng.integers(64, n-10, 3):
            x[:4, p:p+2] += rng.uniform(3.3, 5.5)
        p = int(rng.integers(65, n-85))
        x[4:, p:p+80] += 3.9
    if f == 5:
        x *= 1.45
    lag = (0, 1, 4, 9, 17)[(j+block) % 5] if f in (3, 7) else 0
    amp = (4.3, 5.8, 7.5, 9.)[(j+2*block+f) % 4] * (.58 if f == 6 else 1)
    for kind in range(1 if clean_only else 4):
        z = x.copy()
        if kind:
            for l, h in covered:
                z[:4, l:h] += 7
        if kind & 1:
            for l, h in small:
                for lane, dx in enumerate((0, 0, lag, -lag)):
                    z[lane, l+dx:h+dx] += amp
                z[4:, l:h] += .34*amp
        if kind & 2:
            l, h = large
            for lane, dx in zip((4, 5, 6), (0, lag, -lag)):
                z[lane, l+dx:h+dx] += amp
            z[:4, l:h] += .22*amp
            if (j+block) % 2 == 0:
                z[:4, (l+h)//2] += 8
        # Signed stroke contrast. Only its upper tail supports a positive decision.
        yield z
