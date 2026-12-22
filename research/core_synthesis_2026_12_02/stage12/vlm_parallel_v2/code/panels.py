"""v2 G and L panels (PROMPTS.md). The R panel is render.render_r, unchanged from v1.

Top: segment +/-60. Middle: one continuous view of A and every triangle, +/-16. Bottom: up to three boxes in
time order, each with every sample between A and one triangle plus 6 on both sides. Marks sit above the frame.
G triangles carry no ID; L shows the anonymous IDs. Scores and ranks are never drawn.
"""
import numpy as np
from matplotlib.transforms import blended_transform_factory
import render as R

LAYOUT = "vlm2-layout-v1"
GEOM = dict(x=40, w=1264, ov=(22, 200), near=(345, 250), box=(715, 250), gap=40, near_ctx=16, box_ctx=6)


def _mark(ax, t, label, hollow, level, h):
    tr = blended_transform_factory(ax.transData, ax.transAxes)
    y, top = 1 + 9 / h, 1 + (18 + 24 * level) / h
    ax.plot([t], [y], transform=tr, marker="v", ms=9 * R.PT, mfc="white" if hollow else R.MARK, mec=R.MARK, mew=1.5 * R.PT, clip_on=False, zorder=4)
    if label:
        if level:
            ax.plot([t, t], [y + 6 / h, top], transform=tr, color=R.MARK, lw=R.PT, clip_on=False, zorder=3)
        ax.text(t, top, label, transform=tr, ha="center", va="bottom", color=R.MARK, fontsize=15, fontweight="bold", clip_on=False, zorder=5)


def boxes(anchor, cands):
    c = GEOM["box_ctx"]
    return [(min(anchor, t) - c, max(anchor, t) + c + 1, t) for t in sorted(cands)]


def figure(x, seg, anchor, cands, id_map=None, marks=True):
    a, b, A, cands = int(seg[0]), int(seg[1]), int(anchor), sorted(int(t) for t in cands)
    if not (1 <= len(cands) <= 3 and len(set(cands + [A])) == len(cands) + 1 and all(a <= t < b for t in cands + [A])):
        raise ValueError("bad panel request")
    z, g, fig = np.asarray(x, float), GEOM, R._new_fig()
    if not np.isfinite(R.view(z, a, b)).any():
        raise ValueError("no observation in the segment")
    name = {t: i for i, t in (id_map or {}).items()}

    def draw(box, s, e, step, points):
        ax = R._ax(fig, *box)
        R._series(ax, np.arange(s, e), R.view(z, s, e), (s - .5, e - .5), step, markers=True if points else None)
        return ax
    s, e = a - R.CTX, b + R.CTX
    R._bracket(draw((g["x"], g["ov"][0], g["w"], g["ov"][1]), s, e, R._step(e - s) if e - s > 400 else 10, False), a, b, g["ov"][1])
    s, e = min(cands + [A]) - g["near_ctx"], max(cands + [A]) + g["near_ctx"] + 1
    ax = draw((g["x"], g["near"][0], g["w"], g["near"][1]), s, e, 4 if e - s <= 80 else 10, True)
    if marks:
        for lvl, t in enumerate(sorted(cands + [A])):
            _mark(ax, t, "A" if t == A else name.get(t, ""), t != A, lvl if id_map else 0, g["near"][1])
    w = (g["w"] - 2 * g["gap"]) / 3
    for k, (s, e, t) in enumerate(boxes(A, cands)):
        ax = draw((g["x"] + k * (w + g["gap"]), g["box"][0], w, g["box"][1]), s, e, R._step(e - s) if e - s > 40 else 2, True)
        if marks:
            _mark(ax, A, "A", False, 0, g["box"][1]); _mark(ax, t, name.get(t, ""), True, 0, g["box"][1])
    return fig


def png(*a, **k):
    return R._png(figure(*a, **k))


def mirror(x, seg, anchor, cands):
    T = len(x)
    return np.asarray(x)[::-1], (T - int(seg[1]), T - int(seg[0])), T - 1 - int(anchor), [T - 1 - int(t) for t in cands]
