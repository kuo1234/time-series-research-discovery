"""#94 real-data paired intervention runner (semi-synthetic). Render -> dedupe -> encode (frozen CLIP, cuda) -> score M0/OEWK.
Scoring is label-free; labels (events) are used ONLY to place injections (offline design) and are written to meta for the evaluator.
Reuses R3 @9f7f8fe r3_common.draw and r3_run.{setup,make_scorer,encode,gates} unchanged.
Usage: python3 i94_semisyn_run.py <smoke|inj|nat> <out_dir>   (env: R3_DEVICE=cuda)"""
import sys, os, json, time, hashlib, glob
from pathlib import Path
import numpy as np
from scipy.signal import detrend
HERE = Path(__file__).resolve().parent
MODE, OUT = sys.argv[1], Path(sys.argv[2]).resolve()
R = os.path.expanduser("~/vlm4ts_phase_r")
SRC = f"{R}/VLM4TS/src"; WEIGHTS = os.path.expanduser("~/.claude-science-scratch/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt")
sys.path.insert(0, str(HERE))
import i94_common as C
sys.argv = ["x", "smoke", SRC, WEIGHTS, str(OUT)]      # r3_run parses argv at import
import r3_common as rc
import r3_run as rr

DIL = 16; EPS = 1e-9
RS = (4, 16); LS = (4, 32, 128); POS = ("FAR", "NEAR"); NEAR_GAP = 60
SEL_SEED = 94
QUOTA = {"A1": 8, "A2": 4, "A3": 9, "A4": 9, "NAB_Art": 2, "NAB_AdEx": 5, "NAB_AWS": 2, "NAB_Traffic": 3}
MIN_EV = {"A1": 2, "A2": 1, "A3": 2, "A4": 2, "NAB_Art": 1, "NAB_AdEx": 1, "NAB_AWS": 1, "NAB_Traffic": 1}
MAX_T = 4100

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

def coverage(T):
    st = C.starts(T); return len(st), (len(st) - 1) * C.STEP + C.WIN

def norm(x, mode):
    y = detrend(x); lo0, hi0 = y.min(), y.max(); Rf = hi0 - lo0
    if mode == "OWN":
        return (y - lo0) / Rf if Rf > 0 else np.zeros_like(y)
    lo, hi = np.quantile(y, [0.005, 0.995]); Rq = hi - lo
    if Rq <= EPS * Rf:                        # D1 safe handling: zero/near-zero robust range -> OWN min-max
        return (y - lo0) / Rf if Rf > 0 else np.zeros_like(y)
    return 0.1 + 0.8 * (y - lo) / Rq

def windows_of(z, T):
    return [z[s:s + C.WIN] for s in C.starts(T)]

def shape(L):
    if L == 4: return np.ones(4)
    k = np.arange(L); return 0.5 * (1 - np.cos(2 * np.pi * (k + 0.5) / L))

def free_gap(c, L, ev, Tc):
    a, b = c - L // 2, c - L // 2 + L           # injection span [a,b)
    if a < DIL + 2 or b > Tc - DIL - 2: return None
    g = min([max(e0 - b, a - (e1 + 1), -1) for e0, e1 in ev] or [10 ** 9])
    return g if g >= DIL else None

def place(ev, L, Tc, pos, name):
    cands = []
    for c in range(L // 2 + DIL + 4, Tc - L // 2 - DIL - 4, 5):
        g = free_gap(c, L, ev, Tc)
        if g is not None: cands.append((c, g))
    if not cands: return None
    if pos == "FAR":
        c, g = max(cands, key=lambda t: (t[1], -abs(t[0] - Tc // 2)))
        return c, g
    tgt = [t for t in cands if abs(t[1] - NEAR_GAP) <= 8]
    if not tgt: return None
    h = int(hashlib.sha256(name.encode()).hexdigest()[:8], 16)
    return tgt[h % len(tgt)]

def event_info(x, ev, Tc):
    y = detrend(x)[:]; Rf = y.max() - y.min(); lo, hi = np.quantile(y, [0.005, 0.995]); Rq = hi - lo
    info = []
    for e0, e1 in ev:
        a, b = max(0, e0 - 60), min(len(y), e1 + 61)
        ctx = np.concatenate([y[a:e0], y[e1 + 1:b]]); m = np.median(ctx) if len(ctx) else np.median(y)
        amp = float(np.abs(y[e0:e1 + 1] - m).max())
        info.append(dict(s=int(e0), e=int(e1), amp=amp, h_px=float(240 * amp / Rf), amp_over_Rq=float(amp / max(Rq, EPS * Rf))))
    return info, float(Rf), float(Rq)

def build_series(name, bench, key, inject):
    x = C.load_values(name, key); T = len(x); nw, Tc = coverage(T)
    ev = [(a, b) for a, b in C.load_events(name, key) if a < Tc]
    ev = [(a, min(b, Tc - 1)) for a, b in ev]
    einfo, Rf0, Rq0 = event_info(x, ev, Tc)
    sign = 1.0 if int(hashlib.sha256((name + "sgn").encode()).hexdigest()[:2], 16) % 2 == 0 else -1.0
    conds = {"BASE": x}; meta = dict(series=name, bench=bench, T=T, Tc=Tc, n_win=nw, events=einfo, R_full0=Rf0, R_q0=Rq0, sign=sign, inj={})
    if inject:
        line0 = x - detrend(x)
        for L in LS:
            for pos in POS:
                pl = place(ev, L, Tc, pos, name + f"|{L}|{pos}")
                if pl is None:
                    meta["inj"][f"L{L}_{pos}"] = None; continue
                c, gap = pl; a = c - L // 2
                for r in RS:
                    xi = x.copy(); xi[a:a + L] += sign * r * Rq0 * shape(L)
                    yi = detrend(xi); lq = np.quantile(yi, [0.005, 0.995])
                    conds[f"INJ_L{L}_{pos}_r{r}"] = xi
                    meta["inj"][f"L{L}_{pos}_r{r}"] = dict(L=L, pos=pos, r=r, a=int(a), b=int(a + L), gap=int(gap),
                        kappa_own=float((yi.max() - yi.min()) / Rf0), kappa_q=float((lq[1] - lq[0]) / Rq0),
                        line_shift=float(np.abs((xi - yi) - line0)[:Tc].max() / Rq0))
    return conds, meta

def render_task(t):
    name, bench, key, inject, out = t
    t0 = time.time(); fix = (inject == "fix"); conds, meta = build_series(name, bench, key, True if fix else inject)
    uniq, keys, index = [], {}, {}
    if fix:      # FIX0 oracle diagnostic (= R3 FULLFIX): injected series drawn with the UNINJECTED series' detrend line and min-max map
        x0 = conds["BASE"]; yb = detrend(x0); lo0, Rf0 = yb.min(), yb.max() - yb.min(); line0 = x0 - yb; T = len(x0)
        for cn, x in conds.items():
            z = (x - line0 - lo0) / Rf0
            ids = []
            for s_, w in zip(C.starts(T), windows_of(z, T)):
                im = rc.draw(w, s_); k = hashlib.sha1(im.tobytes()).hexdigest()
                if k not in keys: keys[k] = len(uniq); uniq.append(im)
                ids.append(keys[k])
            index[f"{cn}|{'OWN' if cn == 'BASE' else 'FIX0'}"] = ids
        conds = {}
    for cn, x in conds.items():
        for mode in ("OWN", "D1"):
            ids = []
            T = len(x)
            for s, w in zip(C.starts(T), windows_of(norm(x, mode), T)):
                im = rc.draw(w, s); k = hashlib.sha1(im.tobytes()).hexdigest()
                if k not in keys: keys[k] = len(uniq); uniq.append(im)
                ids.append(keys[k])
            index[f"{cn}|{mode}"] = ids
    p = Path(out) / "img"; p.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p / f"{name}.npz", imgs=np.stack(uniq))
    (p / f"{name}.json").write_text(json.dumps(index))
    mp = Path(out) / "meta"; mp.mkdir(exist_ok=True); (mp / f"{name}.json").write_text(json.dumps(meta))
    return name, len(uniq), sum(len(v) for v in index.values()), round(time.time() - t0, 1)

def select():
    import pandas as pd
    reg = C.registry(); rs = np.random.RandomState(SEL_SEED)
    sel, nat = [], []
    for b in QUOTA:
        pool = []
        for (bb, s, k) in reg:
            if bb != b: continue
            T = len(C.load_values(s, k))
            if T > MAX_T or T < C.WIN: continue
            n_ev = len([1 for e in C.load_events(s, k) if e[0] < coverage(T)[1]])
            if n_ev >= MIN_EV[b]: pool.append((bb, s, k))
        idx = rs.permutation(len(pool))[:QUOTA[b]]
        sel += [pool[i] for i in sorted(idx)]
    selnames = {s for _, s, _ in sel}
    for (bb, s, k) in reg:
        if bb in ("A1", "A2", "A3", "A4") and s not in selnames and C.load_events(s, k): nat.append((bb, s, k))
    return sel, nat

def main():
    OUT.mkdir(parents=True, exist_ok=True); t0 = time.time()
    sel, nat = select()
    if MODE == "smoke":
        sel = [t for t in sel if t[1] in ([s for b, s, k in sel if b == "A1"][:1] + [s for b, s, k in sel if b == "A3"][:1])]; nat = []
    tasks = [(s, b, k, True, str(OUT)) for b, s, k in sel]
    if MODE == "nat": tasks = [(s, b, k, False, str(OUT)) for b, s, k in nat]
    if MODE == "fix": tasks = [(s, b, k, "fix", str(OUT)) for b, s, k in sel]
    (OUT / "selection.json").write_text(json.dumps(dict(sel=[list(t) for t in sel], nat=[list(t) for t in nat], seed=SEL_SEED, quota=QUOTA, min_ev=MIN_EV), indent=1))
    torch, mu, msa, MASK, model = rr.setup()
    arms_fn, harmonic_fast, member, scales, fuse = rr.make_scorer(torch, mu, msa, MASK)
    ok, g = rr.gates(torch, mu, msa, MASK, model, arms_fn, harmonic_fast, member, scales, fuse)
    print("GATES", ok, json.dumps(g), flush=True)
    if not ok: (OUT / "gate.json").write_text(json.dumps({"status": "TECH_STOP", **g})); sys.exit(7)
    import multiprocessing as mp
    tr = time.time()
    with mp.get_context("spawn").Pool(10) as pool:
        res = pool.map(render_task, tasks, chunksize=1)
    print("RENDER_DONE", len(res), "unique", sum(r[1] for r in res), "cells", sum(r[2] for r in res), round(time.time() - tr, 1), flush=True)
    sd = OUT / "scores"; sd.mkdir(exist_ok=True); timing = {}; n_enc = 0
    for (name, _, _, _, _) in tasks:
        tb = time.time(); imgs = np.load(OUT / "img" / f"{name}.npz")["imgs"]; index = json.loads((OUT / "img" / f"{name}.json").read_text())
        P_all = rr.encode(torch, model, imgs); n_enc += len(imgs); te = time.time() - tb; out = {}
        for cn, ids in index.items():
            a = arms_fn(P_all[ids], P_all[ids])
            for arm in ("M0", "OEWK"):
                assert np.isfinite(a[arm]).all(); out[f"{cn}#{arm}"] = a[arm]
        np.savez(sd / f"{name}.npz", **out)
        timing[name] = dict(unique=int(len(imgs)), encode_s=round(te, 1), score_s=round(time.time() - tb - te, 1)); print(name, timing[name], flush=True)
        del P_all
    man = {p.name: sha(p) for p in sorted(sd.glob("*.npz"))}
    summ = dict(mode=MODE, gates=g, n_series=len(tasks), encodes=n_enc, wall_s=round(time.time() - t0, 1), timing=timing, scores_manifest=man,
                sha=dict(run=sha(Path(__file__)), common=sha(HERE / "i94_common.py"), r3_common=sha(HERE / "r3_common.py"), r3_run=sha(HERE / "r3_run.py")),
                weights_sha256=rr.WEIGHTS_SHA, device=rr.DEVICE)
    (OUT / "run_summary.json").write_text(json.dumps(summ, indent=1)); print("DONE", MODE, n_enc, round(time.time() - t0, 1), flush=True)

if __name__ == "__main__":
    main()
