"""Fixed matched visual controls. All coordinates are zero-based."""
import numpy as np

SEED = 620271903
WIDTHS = (1, 3, 5, 15)
# Rows: seedpos - center = -2..2. Columns: seedpos % 4 = 0..3.
# High bit selects background family, low bit selects polarity.
CELLS = ((2, 0, 3, 1), (2, 1, 3, 0), (1, 3, 0, 2),
         (1, 2, 0, 3), (2, 0, 3, 1))


def make():
    """Return shuffled (120,60) float32 traces and aligned private metadata."""
    rng = np.random.default_rng(SEED)
    t = np.arange(60)
    rows, meta = [], []
    for offset, cells in enumerate(CELLS, -2):
        for hint, cell in zip((24, 29, 30, 35), cells):
            c = hint - offset
            sign = 1 if cell % 2 else -1
            family = 'wave' if cell < 2 else 'drift'
            group = f'{family}-{len(rows) // 6:02d}'
            if family == 'wave':
                trend = .09 * np.sin(2 * np.pi * t / rng.uniform(12, 21)
                                      + rng.uniform(0, 2 * np.pi))
            else:
                trend = rng.choice([-1, 1]) * np.linspace(-.09, .09, 60)
            base = .5 + trend + rng.uniform(-.015, .015, 60)
            # Two examples establish a steep, recurring normal contour. Their
            # locations do not depend on c. Repeat it locally only in stroke.
            motif = sign * np.array([-.04, -.09, -.14, -.18, .18, .14, .09, .04])
            for anchor in (rng.integers(5, 10), rng.integers(50, 55)):
                base[anchor - 4:anchor + 4] += motif

            for kind, width in [('none', 0), *[('inject', w) for w in WIDTHS],
                                ('stroke', 0)]:
                x = base.copy()
                if kind == 'inject':
                    x[c - width // 2:c + width // 2 + 1] += sign * .28
                elif kind == 'stroke':
                    x[c - 4:c + 4] += motif
                rows.append(x)
                meta.append(dict(group=group, kind=kind, width=width,
                                 center=c, seedpos=hint))
    order = rng.permutation(len(rows))
    return np.asarray(rows, dtype=np.float32)[order], [meta[i] for i in order]
