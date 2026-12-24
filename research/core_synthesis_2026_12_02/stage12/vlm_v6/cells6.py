"""vit-vlm/2.0-draft in code: cells, references, Q1 and Q2 pictures, requests, cell readings. No truth is read here.

    cells6.py q1 SET REF        cells and Q1 requests         (REF: far or outbox)
    cells6.py q2 SET REF DRAW   Q2 for cells answered SAME twice (DRAW: grid or overlay)
    cells6.py fixed             Q2 capability on the exposed v4 CHECK bases, both drawings
    cells6.py ask FOLDER...     send every distinct request once (folders below private/v6)
"""
import json, os, sys, threading, time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
import numpy as np
from scipy.signal import fftconvolve

import ro5, vp_common as C, propose as pr
import render as R, panels3 as PN
B4, sha = ro5.B4, ro5.sha
LEVELS, PER_BOX, TOP = (60, 240, 960), 12, 16
ROOT = C.WORK / "private/v6"
Q2A = ["ALIGNED", "SHIFTED", "NO_FEATURE", "UNSURE"]
B4.CFG["prompts"].update(
    grid=dict(answers=Q2A, user="Look only at the right panel of the three rows. The faint vertical lines mark the same horizontal positions in every row. Find the distinct features, such as peaks, drops or steps, ignoring small noise. Choose ALIGNED if every distinct feature occurs at the same horizontal position in all three rows. Choose SHIFTED if a feature is displaced in at least one row or has no counterpart at that position. Choose NO_FEATURE if all three rows are smooth. Choose UNSURE if this cannot be judged.\n"),
    overlay=dict(answers=Q2A, user="Three traces with different colors are drawn in one frame on the same scale. Find the distinct features, such as peaks, drops or steps, ignoring small noise. Choose ALIGNED if every distinct feature of all three traces occurs at the same horizontal position. Choose SHIFTED if a feature of at least one trace is displaced sideways or has no counterpart at that position. Choose NO_FEATURE if all three traces are smooth. Choose UNSURE if this cannot be judged.\n"))
COLORS = ("#0057b7", "#d1410c", "#1b8a3a")


# ---------------------------------------------------------------- inputs and cells
def source(st):
    """[(key, x path, score path, d field, box field)]"""
    if st == "u":
        return [(k, x, s, "M2_NONE", "M2_Bi_0.10") for k, x, s, _ in ro5.source("u")]
    r = C.WORK if st not in ("dev",) else C.env("V2WORK")
    return [(k, r / f"inputs/synth/{st}/T/{k}.npy", r / f"private/n0/{st}/{k}.npz", "a", "") for k in sorted((r / f"inputs/synth/{st}/keys_T.txt").read_text().split())]


def load(s):
    key, xp, sp, field, box = s; f = np.load(sp); d = f[field]
    P = f[box].reshape(-1, 3) if box else np.c_[f["seg__Bi__0.1"], f["peak__Bi__0.1"]].reshape(-1, 3)
    return R.normalize(np.load(xp)), d, P.astype(int)


def fits(T, W):
    return T >= 3 * W + 2 * max(3 * W, T // 10)


def schedule(d, P):
    """{(W, j): roles} and one record per box: level and coverage."""
    T = len(d); cells, boxes = {}, []
    for j in [j for j in pr.tile_rank(d, T) if 60 * j + 60 <= T][:TOP]: cells.setdefault((60, j), []).append("top")
    for i, (a, b, p) in enumerate(P.tolist()):
        W = next((w for w in LEVELS if fits(T, w) and (b - 1) // w - a // w + 1 <= PER_BOX), None); full = W is not None
        W = W or max(w for w in LEVELS if fits(T, w)); lo, hi = a // W, (b - 1) // W
        J = list(range(lo, hi + 1)) if full else sorted({lo, hi, p // W} | set(np.linspace(lo, hi, PER_BOX - 1).astype(int).tolist()))
        J = [j for j in J if W * j + W <= T]
        for j in J: cells.setdefault((W, j), []).append(f"box{i}")
        boxes.append(dict(interval=[a, b], peak=p, level=W, coverage="full" if full and len(J) == hi - lo + 1 else "partial", cells=J))
    return cells, boxes


def references(z, W, j, P, outbox):
    """Two 3W views with the most similar outer parts, target and references at least max(3W, T//10) apart."""
    T = len(z); a = W * j - W; n = 3 * W; gap = max(n, T // 10)
    if a < 0 or a + n > T: return None, "edge"
    c = z.mean(); q = z[a:a + n] - c; w = np.ones(n); w[W:2 * W] = 0; q = q * w; s = z - c
    cost = fftconvolve(s * s, w[::-1], "valid") - 2 * fftconvolve(s, q[::-1], "valid") + (q * q).sum(); cost = np.round(np.maximum(cost, 0), 9)
    at = np.arange(len(cost)); far = np.abs(at - a) >= gap; tries = [far]
    if outbox:
        m = np.zeros(T + 1, int)
        for s0, e0, _ in P: m[s0:e0] = 1
        k = np.r_[0, np.cumsum(m[:T])]; tries = [far & (k[at + 2 * W] - k[at + W] == 0), far]
    for t, ok in enumerate(tries):
        ok, out = ok.copy(), []
        while len(out) < 2 and ok.any():
            i = np.flatnonzero(ok); i = i[np.lexsort((at[i], np.abs(at[i] - a), cost[i]))[0]]; out.append(int(at[i])); ok &= np.abs(at - at[i]) >= gap
        if len(out) == 2: return out, "far" if outbox and t else "ok"
    return None, "no_reference"


# ---------------------------------------------------------------- pictures
def q1_png(rows, W, grid=False):
    if W == 60 and not grid: return PN.r3(rows)
    g, n = R.R_GEOM, 3 * W; fig = R._new_fig(); pos = np.arange(n); step = W // 6
    for r, v in enumerate(rows):
        y0 = g["top"] + r * (g["row_h"] + g["gap"]); axl = R._ax(fig, g["left_x"], y0, g["left_w"], g["row_h"]); R._series(axl, pos, v, (-.5, n - .5), step, markers=W == 60); R._bracket(axl, W, 2 * W, g["row_h"])
        axr = R._ax(fig, g["right_x"], y0, g["right_w"], g["row_h"]); R._series(axr, pos[W:2 * W], v[W:2 * W], (W - .5, 2 * W - .5), step, markers=W == 60)
        if grid:
            for t in range(W, 2 * W, step): axr.axvline(t, color="#9fb6d0", lw=1, zorder=1)
        fig.text(g["label_x"] / R.W_PX, 1 - (y0 + g["row_h"] / 2) / R.H_PX, "ABC"[r], ha="center", va="center", fontsize=22, fontweight="bold", color="black")
    return R._png(fig)


def overlay_png(rows, W):
    """The middle part and a quarter on both sides in one frame."""
    fig = R._new_fig(); ax = R._ax(fig, 40, 120, 1264, 720); q = W // 4; pos = np.arange(W - q, 2 * W + q)
    for v, c in zip(rows, COLORS): ax.plot(pos, v[W - q:2 * W + q], color=c, lw=2.2 * R.PT, marker="o" if W == 60 else None, ms=4 * R.PT, zorder=2)
    ax.set_xlim(pos[0] - .5, pos[-1] + .5); ax.set_ylim(*R.YLIM); ax.set_yticks([]); ax.set_xticks(np.arange(pos[0], pos[-1] + 1, W // 6)); ax.tick_params(axis="x", labelbottom=False, top=True)
    return R._png(fig)


def orders(key):
    o = "".join(sorted("Q12", key=lambda c: sha(f"v6|{key}|{c}"))); return [o, o[1:] + o[:1]]


def request(folder, png, prompt):
    h = sha(png)[:32]; p = folder / "png" / f"{h}.png"
    if not p.exists():
        t = p.with_suffix(f".{os.getpid()}"); t.write_bytes(png); os.replace(t, p)
    return dict(png=h, prompt=prompt, body=sha(B4.payload(prompt, png)))


def rows_of(z, a, refs, W):
    v = [z[s:s + 3 * W] for s in [a] + refs]; return dict(zip("Q12", ro5.local(v))), v


# ---------------------------------------------------------------- queues
def q1_key(a):
    s, out, outbox = a; z, d, P = load(s); assert len(z) == len(d); cells, boxes = schedule(d, P); rec = []
    for (W, j), roles in sorted(cells.items()):
        r, why = references(z, W, j, P, outbox); q = dict(key=s[0], W=W, j=j, roles=roles, refs=r, why=why, score=float(d[W * j:W * j + W].max()), views=[]); rec.append(q)
        if r is None: continue
        row, v = rows_of(z, W * j - W, r, W); m = [x[W:2 * W] for x in v]; q["num"] = float((np.abs(m[0] - m[1]).mean() + np.abs(m[0] - m[2]).mean()) / 2 - np.abs(m[1] - m[2]).mean())
        q["views"] = [dict(order=o, **request(out, q1_png([row[c] for c in o], W), "odd")) for o in orders(f"{s[0]}|{W}|{j}")]
    return rec, dict(key=s[0], T=len(d), boxes=boxes)


def write(folder, name, rows):
    C.atomic_bytes(folder / name, "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode())


def lines(p):
    return [json.loads(l) for l in open(p)]


def make(folder):
    d = ROOT / folder; (d / "png").mkdir(parents=True, exist_ok=True); return d


def q1(st, ref):
    d = make(f"{st}/q1_{ref}")
    with ProcessPoolExecutor(14) as ex: R0 = list(ex.map(q1_key, [(s, d, ref == "outbox") for s in source(st)]))
    write(d, "queue.jsonl", [q for r, _ in R0 for q in r]); write(d, "boxes.jsonl", [b for _, b in R0])
    q = lines(d / "queue.jsonl"); print("Q1", st, ref, "cells", len(q), "by W", {w: sum(x["W"] == w for x in q) for w in LEVELS}, "sent", sum(bool(x["views"]) for x in q), "requests", len({v["body"] for x in q for v in x["views"]}), flush=True)


def answers(d):
    return {r["body"]: r["answer"] for r in lines(d / "answers.jsonl")} if (d / "answers.jsonl").exists() else {}


def reading(q, ans):
    if not q["views"]: return "not_sent"
    m = [v["order"]["ABC".index(ans[v["body"]])] if ans[v["body"]] in ("A", "B", "C") else ans[v["body"]] for v in q["views"]]
    return "unknown" if m[0] != m[1] else dict(Q="different", SAME="same", DIFFERENT="mixed").get(m[0], "ref_odd" if m[0] in "12" else "unknown")


def q2_views(folder, row, W, key, draw):
    return [dict(order=o, **request(folder, q1_png([row[c] for c in o], W, True) if draw == "grid" else overlay_png([row[c] for c in o], W), draw)) for o in orders(key)]


def q2_key(a):
    s, out, draw, qs = a; z, *_ = load(s); rec = []
    for q in qs:
        row, _ = rows_of(z, q["W"] * q["j"] - q["W"], q["refs"], q["W"]); rec.append(dict(key=s[0], W=q["W"], j=q["j"], views=q2_views(out, row, q["W"], f"{s[0]}|{q['W']}|{q['j']}", draw)))
    return rec


def q2(st, ref, draw):
    src = make(f"{st}/q1_{ref}"); ans = answers(src); by = {}
    for q in lines(src / "queue.jsonl"):
        if reading(q, ans) == "same": by.setdefault(q["key"], []).append(q)
    d = make(f"{st}/q2_{ref}_{draw}")
    with ProcessPoolExecutor(14) as ex: rec = [q for r in ex.map(q2_key, [(s, d, draw, by[s[0]]) for s in source(st) if s[0] in by]) for q in r]
    write(d, "queue.jsonl", rec); print("Q2", st, ref, draw, len(rec), flush=True)


def aligned(q, ans):
    a = {ans[v["body"]] for v in q["views"]}; return a in ({"ALIGNED"}, {"NO_FEATURE"})


def fixed_one(a):
    f, b, draw, d = a
    import pictures
    pictures.load(os.environ["V3CODE"]); D = pictures.base("CHECK", f, b)["R3"]
    return [dict(f=f, b=b, case=c, draw=draw, views=q2_views(d, dict(zip("Q12", ro5.local([np.asarray(D[c][k]) for k in "Q12"]))), 60, f"fixed|{f}|{b}|{c}", draw)) for c in ("000", "111", "drift", "displaced", "phase", "100", "011")]


def fixed():
    d = make("fixed")
    with ProcessPoolExecutor(14) as ex: rec = [q for r in ex.map(fixed_one, [(f, b, w, d) for f in range(4) for b in range(16) for w in ("grid", "overlay")]) for q in r]
    write(d, "queue.jsonl", rec); print("FIXED", len(rec), flush=True)


def ask(folder, workers=16):
    d = ROOT / folder; todo = {v["body"]: v for q in lines(d / "queue.jsonl") for v in q["views"]}; done = answers(d); left = [b for b in sorted(todo) if b not in done]
    B4.preflight(ro5.PORT); lock, t, n = threading.Lock(), time.time(), [0]
    def one(b):
        v = todo[b]; body = B4.payload(v["prompt"], (d / "png" / f"{v['png']}.png").read_bytes()); assert sha(body) == b; r = B4.transmit(ro5.PORT, body, v["prompt"])
        with lock, open(d / "answers.jsonl", "a") as f: f.write(json.dumps(dict(r, body=b)) + "\n"); n[0] += 1
    with ThreadPoolExecutor(workers) as ex: list(ex.map(one, left))
    print("ASKED", folder, len(left), round(time.time() - t), "s", flush=True)


if __name__ == "__main__":
    f, *a = sys.argv[1:]
    [ask(x) for x in a] if f == "ask" else dict(q1=q1, q2=q2, fixed=fixed)[f](*a)
