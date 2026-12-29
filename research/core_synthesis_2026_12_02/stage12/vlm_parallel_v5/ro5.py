"""VLM v5: "which row differs" on the highest-scoring 60-point cells. No truth is read here.

    ro5.py build SET VARIANT     cells, references, pictures and request list (CPU)
    ro5.py ask SET VARIANT       send every distinct request once to the local model
SET: dev, conf (exposed v2 synthetic splits), long (exploration, long events), new (fresh synthetic split), u (TSB-AD-U Eva 350).
VARIANT: near|align|far + glob|loc, for example far-loc. "far" keeps the target and both references T/10 apart.
"""
import argparse, hashlib, itertools, json, os, sys, threading, time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
import numpy as np
from scipy.signal import fftconvolve

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), os.environ["V4PLAN"], os.environ["V3CODE"]]
import batch as B4
import panels3 as PN, render as R, propose as pr, vp_common as C

CELLS, REACH, FLOOR, PORT = 16, 20000, .15, 8013
sha = lambda b: hashlib.sha256(b.encode() if isinstance(b, str) else b).hexdigest()


def source(st):
    """[(key, x path, unsmoothed score loader)]"""
    if st == "u":
        d = C.env("U_PREV") / "private/inputs"
        return [(k, d / f"{k}.npy", Path.home() / "m2_n0_cpu_v1/private" / f"{k}.npz", "M2_NONE") for k in (f"u{i:04d}" for i in range(1, 351))]
    r, s = (C.WORK, dict(new="confirm", long="long")[st]) if st in ("new", "long") else (C.env("V2WORK"), dict(dev="dev", conf="confirm")[st])
    return [(k, r / f"inputs/synth/{s}/T/{k}.npy", r / f"private/n0/{s}/{k}.npz", "a") for k in sorted((r / f"inputs/synth/{s}/keys_T.txt").read_text().split())]


def cells(d):
    return [j for j in pr.tile_rank(d, len(d)) if 60 * j + 60 <= len(d)][:CELLS]


def aligned(z, a, reach, gap):
    """Two disjoint 180-point views whose outer 60+60 points look most like those of [a, a+180). The middle is never used."""
    T = len(z); lo, hi = max(0, a - reach), min(T, a + 180 + reach); s = z[lo:hi]; n = len(s) - 180 + 1
    q = z[a:a + 180].copy(); w = np.ones(180); w[60:120] = 0
    c = z.mean(); s, q = s - c, (q - c) * w
    cost = fftconvolve(s * s, w[::-1], "valid") - 2 * fftconvolve(s, q[::-1], "valid") + (q * q).sum()
    cost = np.round(np.maximum(cost, 0), 9); at = lo + np.arange(n); ok = np.abs(at - a) >= gap; out = []
    while len(out) < 2 and ok.any():
        i = np.flatnonzero(ok); i = i[np.lexsort((at[i], np.abs(at[i] - a), cost[i]))[0]]
        out.append(int(at[i])); ok &= np.abs(at - at[i]) >= gap
    return out


def refs(z, j, how):
    a = 60 * j - 60
    if a < 0 or a + 180 > len(z):
        return None                       # the program refuses incomplete pictures, the model never sees them
    r = [60 * i - 60 for i in pr.references(j, len(z))[0]] if how == "near" else aligned(z, a, REACH, 180) if how == "align" else aligned(z, a, len(z), max(180, len(z) // 10))
    return r if len(r) == 2 else None


def local(rows):
    v = np.concatenate(rows); lo, hi = v.min(), v.max(); span = max(hi - lo, FLOOR)
    return [.5 + .9 * (r - (lo + hi) / 2) / span for r in rows]


def layouts(key, j):
    o = "".join(sorted("Q12", key=lambda c: sha(f"v5|{key}|{j}|{c}")))
    return [o, o[1:] + o[:1]]


def build_key(a):
    key, xp, sp, field, how, scale, out = a
    z = R.normalize(np.load(xp)); d = np.load(sp)[field]; assert len(z) == len(d); rec = []
    for rank, j in enumerate(cells(d)):
        r = refs(z, j, how); q = dict(key=key, cell=j, rank=rank, refs=r, views=[])
        rec.append(q)
        if r is None:
            continue
        v = [z[s:s + 180] for s in [60 * j - 60] + r]
        if not all(np.isfinite(x).all() for x in v):
            q["refs"] = None; continue
        m = [x[60:120] for x in v]; q["num"] = [float(np.abs(m[0] - m[1]).mean()), float(np.abs(m[0] - m[2]).mean()), float(np.abs(m[1] - m[2]).mean())]
        if scale == "loc":
            v = local(v)
        row = dict(zip("Q12", v))
        for o in layouts(key, j):
            png = PN.r3([row[c] for c in o]); h = sha(png); p = Path(out) / f"{h[:32]}.png"
            if not p.exists():
                C.atomic_bytes(p.with_suffix(f".{os.getpid()}"), png); os.replace(p.with_suffix(f".{os.getpid()}"), p)
            q["views"].append(dict(order=o, png=h[:32], body=sha(B4.payload("odd", png))))
    return rec


def place(st, var):
    d = C.WORK / "private/q" / st / var; d.mkdir(parents=True, exist_ok=True); return d


def build(st, var, procs=14):
    d = place(st, var); how, scale = var.split("-"); (d / "png").mkdir(exist_ok=True)
    if (d / "queue.jsonl").exists():
        return
    with ProcessPoolExecutor(procs) as ex:
        rows = [q for x in ex.map(build_key, [(*s, how, scale, str(d / "png")) for s in source(st)], chunksize=2) for q in x]
    C.atomic_bytes(d / "queue.jsonl", "".join(json.dumps(q, sort_keys=True) + "\n" for q in rows).encode())
    print("BUILT", st, var, "cells", len(rows), "sent", sum(bool(q["views"]) for q in rows), "requests", len({v["body"] for q in rows for v in q["views"]}), sha((d / "queue.jsonl").read_bytes()), flush=True)


def ask(st, var, workers=16):
    d = place(st, var); todo = {v["body"]: v["png"] for q in map(json.loads, open(d / "queue.jsonl")) for v in q["views"]}; log = d / "answers.jsonl"
    done = {json.loads(l)["body"] for l in open(log)} if log.exists() else set(); left = [b for b in sorted(todo) if b not in done]
    B4.preflight(PORT); lock, t, n = threading.Lock(), time.time(), [0]

    def one(b):
        body = B4.payload("odd", (d / "png" / (todo[b] + ".png")).read_bytes()); assert sha(body) == b
        r = B4.transmit(PORT, body, "odd")
        with lock, open(log, "a") as f:
            f.write(json.dumps(dict(r, body=b)) + "\n"); n[0] += 1
            if n[0] % 500 == 0:
                print(st, var, n[0], len(left), round(time.time() - t), "s", flush=True)
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, left))
    print("ASKED", st, var, len(left), round(time.time() - t), "s", flush=True)


def actions(st, var):
    """{key: [(cell, rank, e, reading of both views, picture distances)]}; +1 only the target differs, -1 all rows match."""
    d = place(st, var); ans = {}
    for r in map(json.loads, open(d / "answers.jsonl")):
        assert r["body"] not in ans; ans[r["body"]] = r["answer"]
    out = {s[0]: [] for s in source(st)}
    for q in map(json.loads, open(d / "queue.jsonl")):
        m = [v["order"]["ABC".index(a)] if (a := ans[v["body"]]) in ("A", "B", "C") else a for v in q["views"]] or ["NOT_SENT"] * 2
        e = 0 if m[0] != m[1] else 1 if m[0] == "Q" else -1 if m[0] == "SAME" else 0
        out[q["key"]].append((q["cell"], q["rank"], e, m, q.get("num")))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("do", choices=("build", "ask")); ap.add_argument("set"); ap.add_argument("var"); a = ap.parse_args()
    dict(build=build, ask=ask)[a.do](a.set, a.var)
