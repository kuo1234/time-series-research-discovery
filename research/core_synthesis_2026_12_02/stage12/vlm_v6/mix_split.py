"""Exploration set with every situation in one series (v2 DEV waveforms, 60 cycles, own root).

    mix_split.py [STAGE ROOT BASES SHAPES]     default: mix 6236201 8 dev
Nine blocks of six cycles, shuffled: a pair 60-300 points apart, three short events, a moved and a missing pulse,
one long event in every other series. Boxes are whatever the detector gives.
"""
import csv, os, sys
from pathlib import Path
import numpy as np
import gen_synth as G

W = Path(os.environ["VWORK"])


def series(root, f, b, shapes):
    u = G.full_base(shapes, root, f, b); x = u["mother"].copy(); p = u["params"]; T = len(x); r = G.rng(root, f, b, 9); sg, w = p["polarity"], p["reg_width"]
    L = [G.period(p["mode"], i) for i in range(G.CYCLES)]; at = np.r_[0, np.cumsum(L)]; cen = [int(at[i]) + L[i] // 2 + p["jitter"][i] for i in range(G.CYCLES)]
    reg = sg * G.NORMAL * G.pulse(w); m = np.zeros(T, bool); info = []; block = r.permutation(9)

    def put(s, h, kind):
        x[s:s + len(h)] += h; m[s:s + len(h)] = True; info.append((s, s + len(h), kind))
    def free(i, n):                                          # a spot between two regular pulses
        c = 3 + 6 * int(block[i]) + 2; return cen[c] + w // 2 + 12 + int(r.integers(0, max(1, L[c] - w - 24 - n)))
    s = free(0, 30); n1, n2 = (int(v) for v in r.integers(3, 25, 2)); gap = int((60, 120, 240)[b % 3] + r.integers(0, 60))
    put(s, sg * G.NORMAL * G.pulse(n1), "pair"); put(s + n1 + gap, sg * G.NORMAL * G.pulse(n2), "pair")
    for i, n in enumerate((1, 7, 20), 1): put(free(i, n), (sg if i != 2 else -sg) * G.NORMAL * G.pulse(n), "short")
    for i, kind in ((4, "moved"), (5, "missing")):
        c = 3 + 6 * int(block[i]) + 2; s = cen[c] - w // 2; x[s:s + w] -= reg; m[s:s + w] = True; info.append((s, s + w, kind))
        if kind == "moved": put(s + max(12, w) + int(r.integers(0, 18)), reg, kind)
    if b % 2 == 0:
        c = 3 + 6 * int(block[6]); n = (300, 600, 900)[(f + b // 2) % 3]; s = int(at[c]) + int(r.integers(0, 40)); seg = x[s:s + n].copy(); kind = ("shift", "damped", "faster", "noisy")[(f + b // 2) % 4]
        x[s:s + n] = dict(shift=seg + .2 * sg, damped=seg.mean() + .25 * (seg - seg.mean()), faster=x[(s + 2 * np.arange(n)) % T], noisy=seg + r.normal(0, .06, n))[kind]
        m[s:s + n] = True; info.append((s, s + n, "long_" + kind))
    return x, G.runs(m), info


def main(stage="mix", root=6236201, bases=8, shapes="dev"):
    G.CYCLES = 60; inp, prv = W / f"inputs/synth/{stage}/T", W / f"private/synth/{stage}"; inp.mkdir(parents=True); prv.mkdir(parents=True); keys, ev = [], []
    for f in range(4):
        for b in range(int(bases)):
            x, runs, info = series(int(root), f, b, shapes); assert np.isfinite(x).all(); key = f"T-{stage}-{f}{b:02d}"; np.save(inp / f"{key}.npy", x); keys.append(key)
            for s, e in runs: ev.append(dict(key=key, start=s, end=e, kind=";".join(sorted({k for a, z, k in info if a < e and s < z})), family=f, base=b))
    (inp.parent / "keys_T.txt").write_text("".join(k + "\n" for k in keys))
    with open(prv / "events_T.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(ev[0])); w.writeheader(); w.writerows(ev)
    print("SPLIT", stage, len(keys), "events", len(ev), "last T", len(x))


if __name__ == "__main__":
    main(*sys.argv[1:])
