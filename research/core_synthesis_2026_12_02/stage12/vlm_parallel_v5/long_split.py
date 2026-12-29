"""Exploration set with long events (v2 DEV waveforms, 60 cycles, own root). One event of 300-1200 points per series."""
import csv, os
from pathlib import Path
import numpy as np
import gen_synth as G

W, KINDS, LEN = Path(os.environ["VWORK"]), ("shift", "damped", "faster", "noisy"), (300, 600, 900, 1200)
if __name__ == "__main__":
    G.CYCLES = 60; inp, prv = W / "inputs/synth/long/T", W / "private/synth/long"; inp.mkdir(parents=True); prv.mkdir(parents=True); keys, ev = [], []
    for f in range(4):
        for b in range(4):
            u = G.full_base("dev", 6235201, f, b); x0 = u["mother"]; T = len(x0); r = G.rng(6235201, f, b, 9)
            for k, kind in enumerate(KINDS):
                n = LEN[(b + k) % 4]; s = int(r.integers(T // 5, 4 * T // 5 - n)); x = x0.copy(); m = x[s:s + n].mean(); seg = x[s:s + n]
                if kind == "shift": seg = seg + .2 * (1 if b % 2 else -1)
                if kind == "damped": seg = m + .25 * (seg - m)
                if kind == "faster": seg = x0[(s + 2 * np.arange(n)) % T]
                if kind == "noisy": seg = seg + r.normal(0, .06, n)
                x[s:s + n] = seg; key = f"T-long-{f}{b}{k}"; np.save(inp / f"{key}.npy", x); keys.append(key); ev.append(dict(key=key, start=s, end=s + n, kind=kind))
    (inp.parent / "keys_T.txt").write_text("".join(k + "\n" for k in keys))
    with open(prv / "events_T.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, ["key", "start", "end", "kind"]); w.writeheader(); w.writerows(ev)
    print("LONG", len(keys), T)
