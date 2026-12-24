"""Second exploration round on the mixed set: follow-up questions for cells already read by Q1.

    round2.py build | score
center: only the middle part of the three rows. where: the full view as one overlay cut into sections X, Y, Z.
tol: Q2 overlay that allows offsets below one tick spacing. retry: Q1 again with the next two references.
"""
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import cells6 as K, compose6 as M, ro5
import render as R

ODD = K.B4.CFG["prompts"]["odd"]["answers"]
K.B4.CFG["prompts"].update(
    center=dict(answers=ODD, user="Compare the three labeled rows. Compare timing and shape, ignoring small noise. If exactly one row differs from the other two, return the label of that row. A missing feature matters as much as an extra feature. Choose SAME if all three match, DIFFERENT if no two match, UNSURE if a trace is absent or the comparison is unreliable.\n"),
    where=dict(answers=["X", "Y", "Z", "XY", "YZ", "XZ", "XYZ", "NONE", "UNSURE"], user="Three traces with different colors are drawn in one frame on the same scale. Two vertical lines divide the frame into sections X, Y and Z from left to right. Ignoring small noise, in which sections does one trace clearly depart from the other two? Return all such sections. Choose NONE if the three traces agree everywhere, UNSURE if this cannot be judged.\n"),
    tol=dict(answers=K.Q2A, user="Three traces with different colors are drawn in one frame on the same scale. Find the distinct features, such as peaks, drops or steps, ignoring small noise. Sideways offsets smaller than the distance between two neighboring ticks are normal and count as aligned. Choose ALIGNED if every distinct feature of all three traces occurs at the same position within that tolerance. Choose SHIFTED if a feature of at least one trace is displaced by more than one tick distance or has no counterpart. Choose NO_FEATURE if all three traces are smooth. Choose UNSURE if this cannot be judged.\n"))


def center_png(rows, W):
    fig = R._new_fig()
    for r, v in enumerate(rows):
        ax = R._ax(fig, 100, 24 + r * 328, 1204, 296); R._series(ax, np.arange(W, 2 * W), v[W:2 * W], (W - .5, 2 * W - .5), W // 6, markers=W == 60)
        fig.text(45 / R.W_PX, 1 - (172 + r * 328) / R.H_PX, "ABC"[r], ha="center", va="center", fontsize=22, fontweight="bold", color="black")
    return R._png(fig)


def where_png(rows, W):
    fig = R._new_fig(); ax = R._ax(fig, 40, 120, 1264, 720); pos = np.arange(3 * W)
    for v, c in zip(rows, K.COLORS): ax.plot(pos, v, color=c, lw=2.2 * R.PT, zorder=2)
    for t in (W, 2 * W): ax.axvline(t - .5, color=R.MARK, lw=2 * R.PT, zorder=3)
    for i, c in enumerate("XYZ"): fig.text((40 + 1264 * (2 * i + 1) / 6) / R.W_PX, 1 - 90 / R.H_PX, c, ha="center", va="center", color=R.MARK, fontsize=26, fontweight="bold")
    ax.set_xlim(-.5, 3 * W - .5); ax.set_ylim(*R.YLIM); ax.set_yticks([]); ax.set_xticks([])
    return R._png(fig)


DRAW = dict(center=center_png, where=where_png, tol=K.overlay_png, retry=lambda rows, W: K.q1_png(rows, W))
PROMPT = dict(center="center", where="where", tol="tol", retry="odd")


def views(folder, row, W, key, kind):
    return [dict(order=o, **K.request(folder, DRAW[kind]([row[c] for c in o], W), PROMPT[kind])) for o in K.orders(key)]


def next_references(z, W, j, P, first):
    """The best two legal windows after the first pair, same distances to the target and to each other."""
    T = len(z); a = W * j - W; gap = max(3 * W, T // 10)
    from scipy.signal import fftconvolve
    c = z.mean(); q = z[a:a + 3 * W] - c; w = np.ones(3 * W); w[W:2 * W] = 0; q = q * w; s = z - c
    cost = np.round(np.maximum(fftconvolve(s * s, w[::-1], "valid") - 2 * fftconvolve(s, q[::-1], "valid") + (q * q).sum(), 0), 9); at = np.arange(len(cost)); b = np.zeros(T + 1, int)
    for s0, e0, _ in P: b[s0:e0] = 1
    k = np.r_[0, np.cumsum(b[:T])]; ok = (np.abs(at - a) >= gap) & (k[at + 2 * W] - k[at + W] == 0)
    for r in first: ok &= np.abs(at - r) >= 3 * W                                   # new evidence: no overlap with the first pair
    out = []
    while len(out) < 2 and ok.any():
        i = np.flatnonzero(ok); i = i[np.lexsort((at[i], np.abs(at[i] - a), cost[i]))[0]]; out.append(int(at[i])); ok &= np.abs(at - at[i]) >= gap
    return out if len(out) == 2 else None


def one(a):
    s, qs, dirs = a; z, d, P = K.load(s); out = defaultdict(list)
    for q, r in qs:
        if r == "not_sent": continue
        W, j = q["W"], q["j"]; row, _ = K.rows_of(z, W * j - W, q["refs"], W); base = dict(key=s[0], W=W, j=j); tag = f"{s[0]}|{W}|{j}"
        for kind in (("center", "where") if r == "different" else ("tol",) if r == "same" else ()): out[kind].append(dict(base, views=views(dirs[kind], row, W, tag, kind)))
        if r in ("unknown", "ref_odd"):
            n = next_references(z, W, j, P, q["refs"]); v = views(dirs["retry"], K.rows_of(z, W * j - W, n, W)[0], W, tag + "|2", "retry") if n else []; out["retry"].append(dict(base, refs=n, views=v))
    return out


def fixed_tol(a):
    f, b, d = a; import os, pictures; pictures.load(os.environ["V3CODE"]); D = pictures.base("CHECK", f, b)["R3"]
    return [dict(f=f, b=b, case=c, draw="tol", views=views(d, dict(zip("Q12", ro5.local([np.asarray(D[c][k]) for k in "Q12"]))), 60, f"fixed|{f}|{b}|{c}", "tol")) for c in ("000", "111", "drift", "displaced", "phase", "011")]


def build(st="mix"):
    src = K.ROOT / f"{st}/q1_outbox"; ans = K.answers(src); by = defaultdict(list)
    for q in K.lines(src / "queue.jsonl"): by[q["key"]].append((q, K.reading(q, ans)))
    dirs = {k: K.make(f"{st}/r2_{k}") for k in DRAW}
    with ProcessPoolExecutor(14) as ex:
        R0 = list(ex.map(one, [(s, by[s[0]], dirs) for s in K.source(st)])); fx = [q for r in ex.map(fixed_tol, [(f, b, K.make("fixed_tol")) for f in range(4) for b in range(16)]) for q in r]
    for k in DRAW: K.write(dirs[k], "queue.jsonl", [q for r in R0 for q in r[k]]); print("R2", k, sum(len(r[k]) for r in R0))
    K.write(K.make("fixed_tol"), "queue.jsonl", fx)
    ev = M.events(st)                                                                # how many missed events could more outside cells reach?
    reach = Counter()
    for s in K.source(st):
        z, d, P = K.load(s); T = len(d); inside = lambda j: any(p < 60 * j + 60 and 60 * j < q for p, q, _ in P); o = [j for j in K.pr.tile_rank(d, T) if 60 * j + 60 <= T and not inside(j)]; miss = [e for e in ev[s[0]] if not any(p < e[1] and e[0] < q for p, q, _ in P)]; reach["missed"] += len(miss)
        for n in (8, 16, 32, 64): reach[f"top{n}_outside"] += sum(any(60 * j < e[1] and e[0] < 60 * j + 60 for j in o[:n]) for e in miss)
        t = [j for j in K.pr.tile_rank(d, T) if 60 * j + 60 <= T][:16]; reach["top16_all"] += sum(any(60 * j < e[1] and e[0] < 60 * j + 60 for j in t) for e in miss)
    print("REACH", dict(reach))


def score(st="mix"):
    ev = M.events(st)
    def lab(q):
        a, b = q["W"] * q["j"], q["W"] * q["j"] + q["W"]; return "event" if any(e[0] < b and a < e[1] for e in ev[q["key"]]) else "flank" if any(e[0] < b + q["W"] and a - q["W"] < e[1] for e in ev[q["key"]]) else "clean"
    for k in DRAW:
        d = K.ROOT / f"{st}/r2_{k}"; a = K.answers(d); n = Counter()
        for q in K.lines(d / "queue.jsonl"):
            if not q["views"]: n[lab(q), "not_sent"] += 1; continue
            v = [a[x["body"]] for x in q["views"]]; n[lab(q), K.reading(q, a) if k in ("center", "retry") else ("Y in both" if all("Y" in x and x not in ("UNSURE",) for x in v) else "no Y in both" if not any("Y" in x for x in v) else "split") if k == "where" else "aligned" if K.aligned(q, a) else "stopped"] += 1
        print(k); [print("   ", *x, c) for x, c in sorted(n.items())]
    a = K.answers(K.ROOT / "fixed_tol"); n = Counter((q["case"], "pass" if K.aligned(q, a) else "stop") for q in K.lines(K.ROOT / "fixed_tol/queue.jsonl")); print("fixed tol", dict(n))


if __name__ == "__main__":
    dict(build=build, score=score)[sys.argv[1]]()
