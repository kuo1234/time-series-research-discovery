"""Synthetic-only VLM v4 panels. Reuse the pinned v3 drawing engine in memory."""
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

from suite import CFG, OUTSIDE, R, digest


def load(path):
    root = Path(path).resolve()
    for f, expected in CFG["v3_files"].items():
        if digest((root / f).read_bytes()) != expected:
            raise ValueError("v3 dependency differs: " + f)
    sys.path.insert(0, str(root))
    global v3, pn, draw
    import probes3 as v3
    import panels3 as pn
    import render as draw
    for mod in (v3, pn, draw):
        if Path(mod.__file__).resolve().parent != root:
            raise ValueError("unexpected module path")


@lru_cache(maxsize=4)
def base(stage, f, b):
    family = "LOCK" if stage == "CHECK" else "PILOT"
    # Only choose v3's waveform family. Never use v3's seeds or its queue builder.
    v3.ROOT[family] = CFG["roots"][stage]
    data, meta = v3.curves(family, f, b)
    h = meta["polarity"]
    x = data["L3"]["quiet"]["z"]
    for case, offset in zip(OUTSIDE, (-3, -4, 3, 4)):
        z = x.copy()
        z[180 + offset] += .24 * h
        data["L3"][case] = dict(z=z, s=178)
    z = x.copy()
    z[[179, 181]] += .24 * h
    data["L3"]["double"] = dict(z=z, s=178)
    r = data["R3"]
    for c in ("101", "001"):
        r[c] = {k: r[bit * 3][k] for k, bit in zip("Q12", c)}
    r["flat"] = {k: np.full(180, .5) for k in "Q12"}
    r["drift"] = {k: .5 + (z - .5) * scale for (k, z), scale in
                  zip(r["000"].items(), (1, 1.05, .95))}
    r["phase"] = dict(r["000"], **{"2": np.roll(r["000"]["2"], 22)})
    r["displaced"] = dict(r["111"], **{"2": r["000"]["2"] + np.roll(r["111"]["2"] - r["000"]["2"], 12)})
    r["partial"] = {k: z.copy() for k, z in r["000"].items()}
    r["partial"]["1"][60:120] = np.nan
    return data


def visual_key(q):
    """Cache only images here. Prompt and model are part of the separate inference key."""
    a = q["arm"]
    kind = "R" if a in R + ("XP", "XO") else "LV" if a == "LF" else "GV" if a == "GS" else a
    return (q["stage"], q["f"], q["b"], q["case"], kind, q["rows"], q["labels"],
            q["view"] if kind in ("GV", "GZ") else 0)


def render(q):
    d = base(q["stage"], q["f"], q["b"])
    a, c, rows, labels = (q[k] for k in ("arm", "case", "rows", "labels"))
    blank = c == "blank"
    if a in R + ("XP", "XO"):
        series = [d["R3"][c][k] for k in rows]
        if labels == "ABC":
            return pn.r3(series, blank)
        fig = draw.r_figure(*series)
        for text, label in zip(fig.texts, labels):
            text.set_text(label)
        return draw._png(fig)
    if a.startswith("L"):
        z = d["L3"]["quiet" if a == "LS" else c]["z"]
        if a in ("LV", "LF"):
            return pn.l3(z, 178, labels, blank)
        fig = draw._new_fig()
        if a == "LC":
            for i, (slot, label) in enumerate(zip(rows, labels)):
                t = 178 + int(slot)
                top = 20 + 198 * i
                ax = pn._draw(fig, (100, top, 1200, 165), t - 4, t + 5, z, 1, blank)
                ax.axvline(t, color="#90aac6", lw=1, zorder=1)
                fig.text(45 / 1344, 1 - (top + 82) / 1008, label, ha="center",
                         va="center", color=draw.MARK, fontsize=20, fontweight="bold")
        else:
            clip = z[174:187]
            if a == "LM":
                clip = clip[::-1]
            ax = pn._draw(fig, (40, 640, 1264, 290), 0, 13, clip, 1, blank)
            for i, letter in enumerate(labels):
                pn._below(ax, i + 4, letter, 290)
                if a == "LG":
                    ax.axvline(i + 4, color="#90aac6", lw=1, zorder=1)
            if a == "LS" and c != "quiet":
                ax.plot([4 + int(c[1])], [.96], marker="*", color=draw.MARK, ms=20)
        return draw._png(fig)

    g = d["G3"]
    if a == "GX":
        fig = draw._new_fig()
        for i, code in enumerate(rows):
            src = g[("two" if code == "T" else "joined") + c]
            top = 50 + i * 485
            pn._draw(fig, (100, top, 1200, 415), src["p"] - 8, src["q"] + 9, src["z"], 1, False)
            fig.text(.032, 1 - (top + 207) / 1008, labels[i], ha="center", va="center",
                     fontsize=20, fontweight="bold")
        return draw._png(fig)
    shifted = c in ("xoff", "yoff", "bothoff")
    src = g["two12" if shifted else c]
    u, v, z = src["p"], src["q"], src["z"]
    mirror = q["view"] == 1
    if not shifted and a != "GZ":
        return pn.g3(z, u, v, mirror, blank)
    # Move ticks toward the gap, holding all three panel crops fixed.
    x = u + (6 if c in ("xoff", "bothoff") else 0)
    y = v - (6 if c in ("yoff", "bothoff") else 0)
    if mirror:
        u, v, x, y, z = len(z)-1-v, len(z)-1-u, len(z)-1-y, len(z)-1-x, z[::-1]
    fig = draw._new_fig()
    boxes = [(10, (110, 785))] if a == "GZ" else zip((60, 16, 4), pn.G3["boxes"])
    for pad, (top, height) in boxes:
        ax = pn._draw(fig, (40, top, 1264, height), u - pad, v + pad + 1, z,
                      pn._step(v - u + 2 * pad + 1), blank)
        pn._above(ax, x, "X", height)
        pn._above(ax, y, "Y", height)
    return draw._png(fig)
