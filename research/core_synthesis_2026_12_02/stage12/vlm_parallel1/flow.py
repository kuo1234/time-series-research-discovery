"""Question flow of vlm_parallel1. No truth is read here.

    flow.py plan SET            schedule, references and Q1 pictures
    flow.py next SET STAGE      build a follow-up stage from the stored answers: retry | center | first | micro
    flow.py fixed SET NB        fixed questions on new bases (root of the batch + 100), Q1 only; follow-ups with next SET
    flow.py ask SET STAGE       send every distinct request once
Per file at most 160 views in all: Q1 32 pairs, retry 8, center 32 (different first, then same), first 8, micro 8, each stage stops at 160.
The planned overlay question (stage over) is an extra arm of DEV only and never feeds the main route.
"""
import json, os, sys, time, threading
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
sys.path[:0] = [os.environ["VWORK"] + "/p1", os.environ["VWORK"] + "/code"]
import numpy as np
import core as C1, cells6 as K, round2 as R2, round3 as R3, ro5
import render as R

ROOT = K.C.WORK / "private/p1"; VIEWS = 160; CAP = dict(q1=32, retry=8, center=32, over=8, first=8, micro=8); PORT = int(os.environ.get("PORT", 8013))
ORDER = lambda tag: K.orders("p1|" + tag)
MICRO = list("ABCDE") + ["LEFT", "RIGHT", "MULTIPLE", "NONE", "UNSURE"]
K.B4.CFG["prompts"]["micro"] = dict(answers=MICRO, user="Two traces on the same scale show the same stretch of a repeating signal. The upper trace is a comparison. In the lower trace five samples are lettered. Compared with the upper trace, where does the lower trace have a single isolated departure, up or down? Return the letter directly under its strongest sample. Choose LEFT or RIGHT if the departure lies outside the lettered samples on that side, MULTIPLE if there are two or more separate departures, NONE if the traces agree, UNSURE if this cannot be judged.\n")


def micro_png(up, low, letters):
    fig = R._new_fig()
    for v, top in ((up, 60), (low, 480)):
        ax = R._ax(fig, 60, top, 1224, 380); R._series(ax, np.arange(13), v, (-.5, 12.5), 1, markers=True)
    for i, c in enumerate(letters): fig.text((60 + 1224 * (4 + i + .5) / 13) / R.W_PX, 1 - 905 / R.H_PX, c, ha="center", va="center", color=R.MARK, fontsize=24, fontweight="bold")
    return R._png(fig)


def folder(st, stage):
    d = ROOT / st / stage; (d / "png").mkdir(parents=True, exist_ok=True); return d


def load(st, stage):
    d = ROOT / st / stage
    return (K.lines(d / "queue.jsonl"), K.answers(d)) if (d / "queue.jsonl").exists() else ([], {})


def rows_of(z, W, j, refs):
    v = [z[s:s + 3 * W] for s in [W * j - W] + refs]
    if any(len(x) != 3 * W or not np.isfinite(x).all() for x in v): return None
    return dict(zip("Q12", ro5.local(v)))


def views(d, row, W, tag, kind):
    draw = dict(odd=K.q1_png, center=R2.center_png, overlay=K.overlay_png, first=R3.section_png)[kind]
    v = [dict(order=o, **K.request(d, draw([row[c] for c in o], W), kind)) for o in ORDER(tag)]
    return v if v[0]["png"] != v[1]["png"] else []


# ---------------------------------------------------------------- series
def plan_one(a):
    s, d = a; z, x, P = K.load(s); bad = C1.check_input(z, x, P); cells, boxes = C1.schedule(x, P) if not bad else ([], []); n = 0
    for c in cells:
        c.update(key=s[0], refs=None, views=[])
        if bad or c["why"]: continue
        if n == CAP["q1"]: c["why"] = "budget"; continue
        r, how = C1.references(z, c["W"], c["j"], P); c["how"] = how
        if r is None: c["why"] = how; continue
        row = rows_of(z, c["W"], c["j"], r)
        if row is None: c["why"] = "gap"; continue
        W = c["W"]; m = [z[t + W:t + 2 * W] for t in [W * c["j"] - W] + r]; c["num"] = float((np.abs(m[0] - m[1]).mean() + np.abs(m[0] - m[2]).mean()) / 2 - np.abs(m[1] - m[2]).mean())
        c["refs"] = r; c["views"] = views(d, row, W, f"{s[0]}|{W}|{c['j']}", "odd"); n += bool(c["views"])
        if not c["views"]: c["why"] = "same_picture"
    return cells, dict(key=s[0], T=len(x), boxes=boxes, bad=bad)


def route(st):
    """{(key, W, j): dict(first, how, refs, center, over, sec, micro, sign)} in schedule order."""
    out = {}; Q, a = load(st, "q1")
    for q in Q: out[q["key"], q["W"], q["j"]] = dict(q, q1=C1.row_reading(q["views"], a) if q["views"] else "not_sent", ref=q["refs"], via="q1")
    for stage in ("retry", "center", "over", "first", "micro"):
        Q, a = load(st, stage)
        for q in Q:
            t = out[q["key"], q["W"], q["j"]]
            if stage == "first":
                v = [a.get(x["body"]) for x in q["views"]]; t["first"] = v[0] if len(set(v)) == 1 and v[0] in list(R3.SEC) else "split" if len(set(v)) > 1 else v[0]
            elif stage == "micro": t["seed"] = q["seed"]; t["micro"] = micro_read(q, a)
            elif stage == "over": t["over"] = C1.time_reading(q["views"], a) if q["views"] else "not_sent"
            else:
                r = C1.row_reading(q["views"], a) if q["views"] else "not_sent"; t[stage] = r
                if stage == "retry" and r in ("D", "S"): t.update(ref=q["refs"], how=q["how"], via="retry")
    for t in out.values():
        t["verdict"] = t["q1"] if t["q1"] in ("D", "S") else t.get("retry") if t.get("retry") in ("D", "S") else "keep"
    return out


def micro_read(q, a):
    m = []
    for v in q["views"]:
        x = a.get(v["body"])
        m.append(q["seed"] - 2 + v["slots"]["ABCDE".index(x)] if x in list("ABCDE") else x)
    return m[0] if len(m) == 2 and m[0] == m[1] else "split"


def sign(t, gate="veto"):
    """1 raise, -1 lower, 0 keep. veto: a consistent answer pointing at one row in the middle part cancels the lowering."""
    c = t.get("center")
    if t["verdict"] == "D": return int(c == "D")
    if t["verdict"] != "S" or t.get("how") == "fallback" or c is None or c in ("not_sent", "missing", "invalid"): return 0
    ok = dict(veto=c not in ("D", "ref_odd", "mixed"), same=c == "S", strict=c == "S" and t.get("over") == "ALIGNED", over=t.get("over") == "ALIGNED", off=True)[gate]
    return -int(ok)


def next_one(a):
    s, d, stage, T1, used = a; z, x, P = s if isinstance(s[0], np.ndarray) else K.load(s); out = []; n = 0
    pick = dict(retry=lambda t: t["q1"] in ("unknown", "ref_odd") and t["views"], center=lambda t: t["verdict"] in ("D", "S"), over=lambda t: t["verdict"] == "S" and t.get("center") is not None,
                first=lambda t: t["W"] == 60 and sign(t) == 1, micro=lambda t: t.get("first") in list(R3.SEC))[stage]
    T1 = [t for t in T1 if pick(t)]
    if stage == "center": T1.sort(key=lambda t: t["verdict"] != "D")
    for t in T1:
        if n == CAP[stage] or (stage != "over" and used + 2 * n + 2 > VIEWS): break
        W, j, ref, how = t["W"], t["j"], t["ref"], t.get("how"); tag = f"{t['key']}|{W}|{j}|{stage}"; q = dict(key=t["key"], W=W, j=j, refs=ref, how=how, views=[])
        if stage == "retry":
            ref, how = C1.references(z, W, j, P, avoid=t["refs"]) if "given" not in t else (t["given"], "outbox"); q.update(refs=ref, how=how)
        row = rows_of(z, W, j, ref) if ref else None
        if row and stage != "micro": q["views"] = views(d, row, W, tag, dict(retry="odd", center="center", over="overlay", first="first")[stage])
        elif row:
            i = R3.SEC.index(t["first"]); q["seed"] = seed = 60 * j + 5 * i + 2; o = seed - (60 * j - 60)           # offset inside the 180-point rows
            up, low = row["1"][o - 6:o + 7], row["Q"][o - 6:o + 7]
            for k in (0, 2):
                sl = [(i0 + k) % 5 for i0 in range(5)]; L = [""] * 5
                for c, p in zip("ABCDE", sl): L[p] = c
                q["views"].append(dict(slots=sl, **K.request(d, micro_png(up, low, L), "micro")))
        out.append(q); n += bool(q["views"])
    return out


def series(st): return K.source(st)


def plan(st):
    d = folder(st, "q1")
    with ProcessPoolExecutor(8) as ex: A = list(ex.map(plan_one, [(s, d) for s in series(st)]))
    K.write(d, "queue.jsonl", [c for x, _ in A for c in x]); K.write(d, "boxes.jsonl", [b for _, b in A]); report(st, "q1")


def nxt(st, stage):
    d = folder(st, stage); by = defaultdict(list)
    for t in route(st).values(): by[t["key"]].append(t)
    used = defaultdict(int)
    for g in ("q1", "retry", "center", "first", "micro"):
        if g == stage: break
        for q in load(st, g)[0]: used[q["key"]] += len(q["views"])
    src = {s[0]: s for s in series(st)} if not st.startswith("fix") else fixed_src(st)
    with ProcessPoolExecutor(8) as ex: A = list(ex.map(next_one, [(src[k], d, stage, v, used[k]) for k, v in by.items()]))
    K.write(d, "queue.jsonl", [q for x in A for q in x]); report(st, stage)


def report(st, stage):
    q, _ = load(st, stage); print("BUILT", st, stage, "items", len(q), "asked", sum(bool(x["views"]) for x in q), "requests", len({v["body"] for x in q for v in x["views"]}), flush=True)


# ---------------------------------------------------------------- fixed questions
CASES = ("000", "111", "100", "011", "110", "101", "010", "001", "drift", "phase", "displaced", "weak", "oneref", "bothref", "wings")


def fixed_rows(st, f, b):
    """{case: (Q, 1, 2, spare 1, spare 2)}: five 180-point rows, the last two only for a second pair of references."""
    batch = st[3:]; root = dict(dev=7422401, check=7422402)[batch] + 100; r = np.random.Generator(np.random.PCG64(np.random.SeedSequence([root, f, b, 5])))
    import gen_synth as G
    amp, sd, w, sg = r.uniform(.1, .18), r.uniform(.003, .012), (5, 11, 19, 7)[(f + b) % 4], 1. if b % 2 == 0 else -1.; sh = .5 + amp * G.shape(dict(dev="dev", check="confirm")[batch], f, 180); at = int(r.integers(72, 100)); bump = np.zeros(180); bump[at - w // 2:at - w // 2 + w] = sg * .2 * G.pulse(w)
    N = r.normal(0, sd, (5, 180)); B = [sh + n for n in N]; row = lambda bits: [B[i] + bump * int(c) for i, c in enumerate(bits)]; out = {c: row(c + c[1:]) for c in CASES[:8]}
    out["drift"] = [.5 + (x - .5) * k for x, k in zip(row("00000"), (1, 1.05, .95, 1.03, .97))]; x = row("00000"); x[2] = np.roll(sh, 22) + N[2]; x[4] = np.roll(sh, 22) + N[4]; out["phase"] = x
    x = row("11111"); x[2] = B[2] + np.roll(bump, 12); x[4] = B[4] + np.roll(bump, 12); out["displaced"] = x
    p = np.zeros(180); p[int(r.integers(65, 115))] = sg * .09; x = row("00000"); x[0] = x[0] + p; out["weak"] = x
    e = np.zeros(180); q = int(r.integers(66, 108)); e[q:q + 7] = -sg * .2 * G.pulse(7); x = row("11111"); x[1] = x[1] + e; x[3] = x[3] + e; out["oneref"] = x; x = row("11111"); x = [x[0]] + [v + e for v in x[1:]]; out["bothref"] = x
    k = np.zeros(180); k[20:27] = sg * .2 * G.pulse(7); x = row("11111"); x[0] = x[0] + k; out["wings"] = x; return out


def fixed_src(st):
    """The five rows of a case as one series: target 0, references 540 and 900, spares 1260 and 1620; separated by unused values."""
    out = {}
    for s in K.lines(ROOT / st / "q1/queue.jsonl"):
        f, b, c = s["f"], s["b"], s["case"]; out[s["key"]] = glue(fixed_rows(st, f, b)[c])
    return out


def glue(rows):
    z = np.full(1800, .5)
    for v, a in zip(rows, (0, 540, 900, 1260, 1620)): z[a:a + 180] = v
    return z, np.zeros(1800), np.zeros((0, 3), int)


def fixed_one(a):
    st, f, b, d = a; out = []
    for c, rows in fixed_rows(st, f, b).items():
        z = glue(rows)[0]; key = f"{st}-{f}{b:02d}-{c}"; out.append(dict(key=key, f=f, b=b, case=c, W=60, j=1, role=0, top=0., why="", how="outbox", refs=[540, 900], given=[1260, 1620], views=views(d, rows_of(z, 60, 1, [540, 900]), 60, f"{st}|{f}|{b}|{c}", "odd")))
    return out


def fixed(st, nb):
    d = folder(st, "q1")
    with ProcessPoolExecutor(8) as ex: A = list(ex.map(fixed_one, [(st, f, b, d) for f in range(4) for b in range(int(nb))]))
    K.write(d, "queue.jsonl", [q for x in A for q in x]); report(st, "q1")


# ---------------------------------------------------------------- requests
def ask(st, stage, workers=int(os.environ.get("WORKERS", 16))):
    d = ROOT / st / stage; todo = {v["body"]: v for q in K.lines(d / "queue.jsonl") for v in q["views"]}; done = K.answers(d); left = [b for b in sorted(todo) if b not in done]
    if not left: return print("ASKED", st, stage, 0, flush=True)
    K.B4.preflight(PORT); lock, t = threading.Lock(), time.time()
    def one(b):
        v = todo[b]; body = K.B4.payload(v["prompt"], (d / "png" / f"{v['png']}.png").read_bytes()); assert ro5.sha(body) == b; r = K.B4.transmit(PORT, body, v["prompt"])
        with lock, open(d / "answers.jsonl", "a") as f: f.write(json.dumps(dict(r, body=b)) + "\n")
    with ThreadPoolExecutor(workers) as ex: list(ex.map(one, left))
    print("ASKED", st, stage, len(left), round(time.time() - t), "s", flush=True)


if __name__ == "__main__":
    f, *a = sys.argv[1:]; dict(plan=plan, next=nxt, fixed=fixed, ask=ask)[f](*a)
