"""Synthetic batches of plan parallel-20261224.1: T0-T7 as before plus D0-D5 on a 60-cycle mother of the same family and base.

    synth1.py dev|check|shift      writes inputs/synth/p1<batch> and private/synth/p1<batch>
"""
import csv, os, sys
from pathlib import Path
import numpy as np
import gen_synth as G

W = Path(os.environ["VWORK"])
BATCH = dict(dev=(7422401, 4, "dev"), check=(7422402, 16, "confirm"), shift=(7422403, 8, "confirm"))
GAPS = (1, 4, 12, 32, 60, 120); WIDTH = ((1, 1), (1, 3), (3, 3), (5, 5), (7, 20), (20, 7)); LONG = (300, 600, 900, 1200); HOLE = (60, 120, 240); MODE = ("shift", "damped", "faster", "noisy")
PERIOD = G.period


def mother(batch, f, b, cycles):
    """gen_synth base with the given number of cycles; SHIFT stretches the periods by .9 / 1.1 and brings the noise to 1.5 sd."""
    root, _, split = BATCH[batch]; G.CYCLES = cycles
    G.period = (lambda mode, i: int(round(PERIOD(mode, i) * (.9 if i < cycles / 2 else 1.1)))) if batch == "shift" else PERIOD
    u = G.full_base(split, root, f, b); extra = G.rng(root, f, b, 72, cycles).normal(0, u["params"]["noise_sd"] * np.sqrt(1.25), len(u["mother"])) if batch == "shift" else 0
    G.CYCLES = 20; per, G.period = G.period, PERIOD; L = [per(u["params"]["mode"], i) for i in range(cycles)]; at = np.r_[0, np.cumsum(L)]
    cen = [int(at[i]) + L[i] // 2 + u["params"]["jitter"][i] for i in range(cycles)]
    return u, extra, at, L, cen


def series(batch, f, b):
    """{variant: (x, [(start, end, kind)])}, pair records, mother digests"""
    u, extra, *_ = mother(batch, f, b, 20); out = {v: (q["x"] + extra, [(e["start"], e["end"], e["kind"]) for e in q["events"]]) for v, q in u["variants"].items()}; dg = [G.digest(u["mother"] + extra)]
    pairs = [dict(variant=v, slot=p["slot"], gap=p["gap"], place="T", s1=p["s1"], e1=p["e1"], s2=p["s2"], e2=p["e2"]) for v in ("T4", "T5") for p in u["pairs"]]
    u, extra, at, L, cen = mother(batch, f, b, 60); m = u["mother"] + extra; T = len(m); dg.append(G.digest(m)); r = G.rng(BATCH[batch][0], f, b, 71); sg, w = float(u["params"]["polarity"]), u["params"]["reg_width"]; reg = sg * G.NORMAL * G.pulse(w)
    x0, x1, e0, e1 = m.copy(), m.copy(), [], []
    for i, g in enumerate(GAPS):
        n1, n2 = WIDTH[(b + i) % 6]; n = n1 + g + n2; h = sg * (1 if i % 2 == 0 else -1); amp = (.6, 1.) if b % 2 == 0 else (1., .6); want = ("same", "cross", "border")[(b + f + i) % 3]; base = 60 * (int(at[10 * i + 4]) // 60 + int(r.integers(0, 3)))
        place = "NA_same" if want == "same" and n > 54 else want
        s = base + (3 if place == "same" else 0 if place == "border" else 60 - n1 - (g + 1) // 2)
        assert not (place == "same" and (s // 60) != (s + n - 1) // 60) and s > 60 and s + n < T - 60
        for x in (x0, x1): x[s:s + n1] += h * amp[0] * G.NORMAL * G.pulse(n1); x[s + n1 + g:s + n] += h * amp[1] * G.NORMAL * G.pulse(n2)
        x1[s + n1:s + n1 + g] += h * .6 * G.NORMAL; e0 += [(s, s + n1, "pair"), (s + n1 + g, s + n, "pair")]; e1.append((s, s + n, "held"))
        pairs += [dict(variant=v, slot=i, gap=g, place=place, s1=s, e1=s + n1, s2=s + n1 + g, e2=s + n) for v in ("D0", "D1")]
    x2 = m + .05 * np.sin(2 * np.pi * 1.5 * np.arange(T) / T); a, z = int(at[30]), int(at[38]); t = np.clip(np.minimum(np.arange(z - a), np.arange(z - a)[::-1]) / 200, 0, 1); x2[a:z] += .5 * t * (x2[a:z] - x2[a:z].mean())
    x3 = x2.copy(); e3 = []; c = [(4, 12, 20, 44, 52)[(b + i) % 5] + int(r.integers(0, 3)) for i in range(4)]
    free = lambda k, n: cen[k] + w // 2 + 14 + int(r.integers(0, max(1, L[k] // 2 - w // 2 - 20 - n)))
    s = free(c[0], 1); x3[s] += sg * G.WEAK; e3.append((s, s + 1, "weak_point"))
    s = cen[c[1]] - w // 2; x3[s:s + w] -= reg; e3.append((s, s + w, "missing_pulse"))
    s = cen[c[2]] - w // 2; x3[s:s + w] -= reg; x3[s + 12:s + 12 + w] += reg; e3 += [(s, s + w, "moved_pulse"), (s + 12, s + 12 + w, "moved_pulse")]
    n = 2 + b % 4; s = free(c[3], n); x3[s:s + n] += sg * G.NORMAL * G.pulse(n); e3.append((s, s + n, "short_pulse"))
    n, mode, hole = LONG[(f + b) % 4], MODE[(f + b // 4) % 4], HOLE[b % 3]; s = int(at[22]) + int(r.integers(0, 60)); q = m[s:s + n]
    new = dict(shift=lambda: q + .2 * sg, damped=lambda: q.mean() + .25 * (q - q.mean()), faster=lambda: m[(s + 2 * np.arange(n)) % T], noisy=lambda: q + r.normal(0, .06, n))[mode]()
    x4, x5 = m.copy(), m.copy(); x4[s:s + n] = x5[s:s + n] = new; h = s + (n - hole) // 2; x5[h:h + hole] = m[h:h + hole]
    for v, x, e in (("D0", x0, e0), ("D1", x1, e1), ("D2", x2, []), ("D3", x3, e3), ("D4", x4, [(s, s + n, "long_" + mode)]), ("D5", x5, [(s, h, "long_" + mode), (h + hole, s + n, "long_" + mode)])):
        lab = np.zeros(T, bool)
        for p, q1, _ in e: lab[p:q1] = True
        ref = x2 if v in ("D2", "D3") else m; assert np.isfinite(x).all() and not (x != ref)[~lab].any() and (x != ref)[lab].mean() > .9 if lab.any() else np.isfinite(x).all()
        out[v] = (x, [(p, q1, ";".join(sorted({k for a1, z1, k in e if a1 < q1 and p < z1}))) for p, q1 in G.runs(lab)])
    mid = x0 != x1; assert mid.sum() == sum(GAPS) and len(out["D0"][1]) == 12 and len(out["D1"][1]) == 6 and len(out["D5"][1]) == 2
    return out, pairs, dg


def main(batch):
    root, nb, _ = BATCH[batch]; st = "p1" + batch; inp, prv = W / f"inputs/synth/{st}/T", W / f"private/synth/{st}"; inp.mkdir(parents=True); prv.mkdir(parents=True); kr = G.rng(root, 255, 255, 255, 2); used, rows, ev, prs, digs = set(), [], [], [], set()
    for f in range(4):
        for b in range(nb):
            S, P, dg = series(batch, f, b); ks = {}
            for v, (x, e) in S.items():
                while (h := kr.bytes(4).hex()) in used: pass
                used.add(h); ks[v] = k = f"T-{st}-{h}"; np.save(inp / f"{k}.npy", x); dig = G.digest(x, 6); assert dig not in digs; digs.add(dig)
                rows.append(dict(key=k, family=f, base=b, variant=v, T=len(x), mother=dg[v[0] == "D"][:16])); ev += [dict(key=k, start=s, end=z, kind=q) for s, z, q in e]
            prs += [dict(key=ks[p["variant"]], **p) for p in P]
    (inp.parent / "keys_T.txt").write_text("".join(k + "\n" for k in sorted(used and [r["key"] for r in rows])))
    for n, t in (("map.csv", rows), ("events_T.csv", ev), ("pairs.csv", prs)):
        with open(prv / n, "w", newline="") as fh: w = csv.DictWriter(fh, list(t[0])); w.writeheader(); w.writerows(t)
    print("BATCH", batch, len(rows), "series", len(ev), "events", "T", min(r["T"] for r in rows), max(r["T"] for r in rows), "value range", round(min(float(np.load(inp / (r["key"] + ".npy")).min()) for r in rows), 3), round(max(float(np.load(inp / (r["key"] + ".npy")).max()) for r in rows), 3))


if __name__ == "__main__":
    main(sys.argv[1])
