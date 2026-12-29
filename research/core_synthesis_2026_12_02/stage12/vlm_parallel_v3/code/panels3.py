"""v3 pictures (METHOD.md). Drawing primitives, line widths and the three-row geometry are the pinned v2 render.py.

All panels: 1344x1008 RGB, y range [-0.1, 1.1], labels outside the frames only, missing samples hatched.
`blank=True` removes every line and sample dot and changes nothing else.
"""
import numpy as np
from matplotlib.transforms import blended_transform_factory
import render as R

LAYOUT = "vlm3-layout-v1"
G3 = dict(x=40, w=1264, boxes=((50, 240), (375, 240), (700, 260)))
L3 = dict(x=40, w=1264, boxes=((24, 240), (330, 240), (640, 290)))


class _Hidden(np.ndarray):
    """Marks a view whose samples exist but are not drawn (blank control)."""


def _draw(fig, box, s, e, z, step, blank):
    ax = R._ax(fig, *box)
    v = R.view(z, s, e)
    n = len(ax.lines)
    R._series(ax, np.arange(s, e), v, (s - .5, e - .5), step, markers=True)
    if blank:
        for ln in list(ax.lines)[n:]:
            ln.remove()
    return ax


def _step(n):
    return 1 if n <= 40 else 5 if n <= 100 else 10 if n <= 400 else R._step(n)


def _above(ax, t, label, h):
    tr = blended_transform_factory(ax.transData, ax.transAxes)
    ax.plot([t], [1 + 9 / h], transform=tr, marker="v", ms=9 * R.PT, mfc=R.MARK, mec=R.MARK, clip_on=False, zorder=4)
    ax.text(t, 1 + 17 / h, label, transform=tr, ha="center", va="bottom", color=R.MARK, fontsize=13, fontweight="bold", clip_on=False, zorder=5)


def _below(ax, t, label, h):
    tr = blended_transform_factory(ax.transData, ax.transAxes)
    ax.plot([t], [-13 / h], transform=tr, marker="^", ms=9 * R.PT, mfc=R.MARK, mec=R.MARK, clip_on=False, zorder=4)
    ax.text(t, -22 / h, label, transform=tr, ha="center", va="top", color=R.MARK, fontsize=20, fontweight="bold", clip_on=False, zorder=5)


def l3(z, s, letters, blank=False):
    """Five samples [s, s+5) lettered left to right. Nothing else is marked."""
    if len(letters) != 5 or not 0 <= s <= len(z) - 5:
        raise ValueError("bad five-point window")
    fig, m = R._new_fig(), s + 2
    halves = (90, 20, 6)
    for k, (h, (top, hh)) in enumerate(zip(halves, L3["boxes"])):
        ax = _draw(fig, (L3["x"], top, L3["w"], hh), m - h, m + h + 1, z, _step(2 * h + 1), blank)
        if k < 2:
            R._bracket(ax, m - halves[k + 1], m + halves[k + 1] + 1, hh)
        else:
            for i, c in enumerate(letters):
                _below(ax, s + i, c, hh)
    return R._png(fig)


def g3(z, p, q, mirror=False, blank=False):
    """Two equal ticks, X on the left and Y on the right. The second view reverses the series, not the glyphs."""
    if mirror:
        z, p, q = np.asarray(z)[::-1], len(z) - 1 - p, len(z) - 1 - q
    u, v = sorted((int(p), int(q)))
    if not 0 <= u < v < len(z):
        raise ValueError("bad ticks")
    fig = R._new_fig()
    for c, (top, hh) in zip((60, 16, 4), G3["boxes"]):
        ax = _draw(fig, (G3["x"], top, G3["w"], hh), u - c, v + c + 1, z, _step(v - u + 2 * c + 1), blank)
        _above(ax, u, "X", hh); _above(ax, v, "Y", hh)
    return R._png(fig)


def r3(rows, blank=False):
    """rows: three arrays of 180 samples, top to bottom. Same pixels as render.r_figure except the row names."""
    fig = R.r_figure(*rows)
    names = dict(zip(("Q", "B1", "B2"), "ABC"))
    for t in fig.texts:
        t.set_text(names[t.get_text()])
    if blank:
        for ax in fig.axes:
            for ln in list(ax.lines):
                if ln.get_color() == "black":
                    ln.remove()
    return R._png(fig)
