"""Third exploration round on the mixed set.

    round3.py build | score
first / span / span_ov: in which of the twelve 5-point sections of the middle part does the odd trace depart (one section, or first to last;
three rows or one overlay). center2: the middle part alone for cells read SAME and for retried cells read different. fixed_center: the same on
the exposed v4 CHECK bases. more: Q1 on the 32 cells ranked 17-48.
"""
import os, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import cells6 as K, compose6 as M, combine6 as B, round2 as R2, ro5
import render as R

ST, SEC = "mix", "ABCDEFGHIJKL"
SPANS = [a if a == b else a + "-" + b for i, a in enumerate(SEC) for b in SEC[i:]] + ["NONE", "UNSURE"]
ROWS = "Three rows show traces on the same scale. Vertical lines divide every row into the same twelve sections, A to L. One row differs from the other two. "
OVER = "Three traces with different colors are drawn in one frame on the same scale. Vertical lines divide the frame into twelve sections, A to L. One trace differs from the other two. "
RANGE = "Ignoring small noise, find where it differs. Return the first and the last section of the difference, such as C-E, or one letter if the difference lies in one section. A missing feature is also a difference. Choose NONE if there is no clear difference, UNSURE if this cannot be judged.\n"
K.B4.CFG["prompts"].update(
    first=dict(answers=list(SEC) + ["NONE", "UNSURE"], user=ROWS + "Ignoring small noise, return the one section where it differs most. A missing feature is also a difference. Choose NONE if there is no clear difference, UNSURE if this cannot be judged.\n"),
    span=dict(answers=SPANS, user=ROWS + RANGE), span_ov=dict(answers=SPANS, user=OVER + RANGE))


def section_png(rows, W, over=False):
    fig = R._new_fig(); boxes = [(60, 700)] if over else [(60 + r * 312, 290) for r in range(3)]; w = W // 12
    for r, (y0, h) in enumerate(boxes):
        ax = R._ax(fig, 100, y0, 1204, h)
        for t in range(1, 12): ax.axvline(W + t * w - .5, color="#9fb6d0", lw=1, zorder=1)
        if over:
            for v, c in zip(rows, K.COLORS): ax.plot(np.arange(W, 2 * W), v[W:2 * W], color=c, lw=2.2 * R.PT, marker="o" if W == 60 else None, ms=4 * R.PT, zorder=2)
            ax.set_xlim(W - .5, 2 * W - .5); ax.set_ylim(*R.YLIM); ax.set_yticks([]); ax.set_xticks([])
        else:
            R._series(ax, np.arange(W, 2 * W), rows[r][W:2 * W], (W - .5, 2 * W - .5), W // 6, markers=W == 60); ax.set_xticks([])
            fig.text(45 / R.W_PX, 1 - (y0 + h / 2) / R.H_PX, str(r + 1), ha="center", va="center", fontsize=22, color="black")
    for i, c in enumerate(SEC): fig.text((100 + 1204 * (i + .5) / 12) / R.W_PX, 1 - 34 / R.H_PX, c, ha="center", va="center", color=R.MARK, fontsize=22, fontweight="bold")
    return R._png(fig)


DRAW = dict(first=section_png, span=section_png, span_ov=lambda r, W: section_png(r, W, True), center=R2.center_png)


def views(folder, row, W, key, kind):
    return [dict(order=o, **K.request(folder, DRAW[kind]([row[c] for c in o], W), kind)) for o in K.orders(key)]


def one(a):
    s, qs, dirs = a; z, d, P = K.load(s); T = len(d); out = defaultdict(list)
    for W, j, refs, kinds in qs:
        row, _ = K.rows_of(z, W * j - W, refs, W)
        for name, kind in kinds: out[name].append(dict(key=s[0], W=W, j=j, refs=refs, views=views(dirs[name], row, W, f"{s[0]}|{W}|{j}", kind)))
    for r, j in enumerate([j for j in K.pr.tile_rank(d, T) if 60 * j + 60 <= T][16:48]):
        refs, why = K.references(z, 60, j, P, True); q = dict(key=s[0], W=60, j=j, rank=17 + r, refs=refs, why=why, views=[]); out["more"].append(q)
        if refs:
            row, _ = K.rows_of(z, 60 * j - 60, refs, 60); q["views"] = [dict(order=o, **K.request(dirs["more"], K.q1_png([row[c] for c in o], 60), "odd")) for o in K.orders(f"{s[0]}|60|{j}")]
    return out


def fixed(a):
    f, b, d = a; import pictures; pictures.load(os.environ["V3CODE"]); D = pictures.base("CHECK", f, b)["R3"]
    return [dict(case=c, views=views(d, dict(zip("Q12", ro5.local([np.asarray(D[c][k]) for k in "Q12"]))), 60, f"fixed|{f}|{b}|{c}", "center")) for c in ("000", "111", "drift", "displaced", "phase", "100", "011")]


NAMES = ("first", "span", "span_ov", "center2", "more")


def build():
    src = K.ROOT / f"{ST}/q1_outbox"; a = K.answers(src); cen, ret = B.table("center"), B.table("retry"); by = defaultdict(list)
    r2 = {(q["key"], q["W"], q["j"]): q["refs"] for q in K.lines(K.ROOT / f"{ST}/r2_retry/queue.jsonl")}
    for q in K.lines(src / "queue.jsonl"):
        k = (q["key"], q["W"], q["j"]); r = K.reading(q, a); kinds, refs = (), q["refs"]
        if cen.get(k) == "different": kinds = [(n, n) for n in ("first", "span", "span_ov")]
        elif r == "same": kinds = [("center2", "center")]
        elif ret.get(k) == "different": kinds, refs = [("center2", "center")], r2[k]
        if kinds: by[q["key"]].append((q["W"], q["j"], refs, kinds))
    dirs = {n: K.make(f"{ST}/r3_{n}") for n in NAMES}; fd = K.make("fixed_center")
    with ProcessPoolExecutor(14) as ex:
        R0 = list(ex.map(one, [(s, by[s[0]], dirs) for s in K.source(ST)])); fx = [q for r in ex.map(fixed, [(f, b, fd) for f in range(4) for b in range(16)]) for q in r]
    for n in NAMES: K.write(dirs[n], "queue.jsonl", [q for r in R0 for q in r[n]]); print("R3", n, sum(len(r[n]) for r in R0))
    K.write(fd, "queue.jsonl", fx)


def span(x):
    return None if x in ("NONE", "UNSURE") else (SEC.index(x[0]), SEC.index(x[-1]))


def score():
    ev = M.events(ST); src = {s[0]: s for s in K.source(ST)}
    def hits(q, pad=0): return [e for e in ev[q["key"]] if e[0] < q["W"] * (q["j"] + 1 + pad) and q["W"] * (q["j"] - pad) < e[1]]
    for n in ("first", "span", "span_ov"):
        d = K.ROOT / f"{ST}/r3_{n}"; a = K.answers(d); c = Counter(); iou = []; cover = []; width = []
        for q in K.lines(d / "queue.jsonl"):
            h = hits(q); W, w, s0 = q["W"], q["W"] // 12, q["W"] * q["j"]; v = [span(a[x["body"]]) for x in q["views"]]; kind = "long" if h and max(e[1] - e[0] for e in h) > 60 else "short" if h else "normal"
            if None in v: c[kind, "none"] += 1; continue
            t = np.zeros(W, bool)
            for e in h: t[max(0, e[0] - s0):max(0, e[1] - s0)] = True
            m = np.zeros((2, W), bool)
            for i, (x, y) in enumerate(v): m[i, x * w:y * w + w] = True
            c[kind, "agree" if v[0] == v[1] else "overlap" if (m[0] & m[1]).any() else "apart"] += 1
            if h: u = m[0] | m[1]; c[kind, "touches event"] += bool((u & t).any()); c[kind, "all event points"] += bool((~u & t).sum() == 0); width.append(u.mean()); cover.append((u & t).sum() / t.sum()); iou.append((u & t).sum() / (u | t).sum())
        print(n, {" ".join(k): x for k, x in sorted(c.items())}, "union width", round(np.mean(width), 3), "event points covered", round(np.mean(cover), 3), "IoU", round(np.mean(iou), 3))
    q1, ret = K.ROOT / f"{ST}/q1_outbox", B.table("retry"); d = K.ROOT / f"{ST}/r3_center2"; a = K.answers(d); c = Counter()
    for q in K.lines(d / "queue.jsonl"): c["retried" if (q["key"], q["W"], q["j"]) in ret else "read same", "event" if hits(q) else "flank" if hits(q, 1) else "clean", K.reading(q, a)] += 1
    print("center2", *(f"\n   {' '.join(k)} {n}" for k, n in sorted(c.items())))
    a = K.answers(K.ROOT / "fixed_center"); c = Counter((q["case"], K.reading(q, a)) for q in K.lines(K.ROOT / "fixed_center/queue.jsonl")); print("fixed center", *(f"\n   {' '.join(k)} {n}" for k, n in sorted(c.items())))
    d = K.ROOT / f"{ST}/r3_more"; a = K.answers(d); c = Counter()
    for q in K.lines(d / "queue.jsonl"): c["17-32" if q["rank"] <= 32 else "33-48", "event" if hits(q) else "flank" if hits(q, 1) else "clean", K.reading(q, a)] += 1
    print("more", *(f"\n   {' '.join(k)} {n}" for k, n in sorted(c.items())))


if __name__ == "__main__":
    dict(build=build, score=score)[sys.argv[1]]()
