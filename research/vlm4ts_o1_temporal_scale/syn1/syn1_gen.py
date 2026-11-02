"""SYN-1 data generator (SYN1_PROTOCOL.md section 2). CPU, deterministic.
Writes <OUT>/data/raw/{<series>.csv (timestamp,value), anomalies.csv, datasets_multivariate.csv} and <OUT>/syn1_design.json.
Per background cell c and seed s one process path of length 2T is drawn: x[:T] = test background, x[T:] = memory segment
(same generator, disjoint, used only by memory condition b). For each of the 16 anomaly conditions the SAME test
background and the SAME 3 event starts (seed-level) are used; only the injected perturbation differs.
Series: <c>_s<ss>_<type>_<L>_k<k> (test), <c>_s<ss>_CLEAN (test background, no anomaly), <c>_s<ss>_MEM (memory segment)."""
import csv, json, pathlib, sys, numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from syn1_bg_sanity import feats, ar1, match, P

import os
SMOKE = os.environ.get("SYN1_SMOKE") == "1"          # smoke: 1 seed, different BASE (never the real draws)
T, NSEED, BASE = 12000, (1 if SMOKE else 10), (20261030 if SMOKE else 20261029)
LEVELS = {"LOW": (0.3, 0.8), "HIGH": (0.7, 0.8)}            # SEAS (sig, phin); PERS matched on acf_peak/rough
TYPES = ["SPIKE", "LEVEL", "RAMP", "VARB"]; LENS = ["Ls", "Ll"]; KS = [2, 4]
LEN = {"Ls": 30, "Ll": 240}; SPIKE_LEN = {"Ls": 1, "Ll": 3}

def seas_path(n, sig, phin, g):
    return np.sin(2 * np.pi * np.arange(n) / P + g.uniform(0, 2 * np.pi)) + sig * ar1(n, phin, g)

def pers_path(n, phi, s2, g):
    return ar1(n, phi, g) + np.sqrt(s2) * g.standard_normal(n)

def starts(s):
    g = np.random.default_rng([BASE, 99, s]); out = []
    while len(out) < 3:
        a = int(g.integers(int(0.3 * T), int(0.9 * T) - 240))
        if all(abs(a - b) >= 500 for b in out): out.append(a)
    return sorted(out)

def inject(bg, st, typ, Lk, k, g):
    x = bg.copy(); sd = bg.std(); ev = []
    for a in st:
        L = SPIKE_LEN[Lk] if typ == "SPIKE" else LEN[Lk]; b = a + L - 1
        if typ in ("SPIKE", "LEVEL"): x[a:b + 1] += k * sd
        elif typ == "RAMP": x[a:b + 1] += np.linspace(0, k * sd, L)
        elif typ == "VARB": x[a:b + 1] += g.standard_normal(L) * (k / 2) * sd
        ev.append([a, b])
    return x, ev

def main(out):
    raw = pathlib.Path(out) / "data" / "raw"; raw.mkdir(parents=True, exist_ok=True)
    design = {"T": T, "NSEED": NSEED, "period": P, "levels": {}, "cells": {}, "bg_features": {}}
    lists, events = {}, {}
    for lvl, (sig, phin) in LEVELS.items():
        cal = np.mean([[feats(seas_path(T, sig, phin, np.random.default_rng(1000 + i)))[k] for k in ("acf_peak", "rough")] for i in range(20)], axis=0)
        phi, s2 = match(*cal); design["levels"][lvl] = {"SEAS": {"sig": sig, "phin": phin}, "PERS": {"phi": phi, "s2": s2}}
        for per in ("SEAS", "PERS"):
            c = f"{per}{lvl}"; ds = f"SYN_{c}"; lists[ds] = []; fs = []
            for s in range(NSEED):
                g = np.random.default_rng([BASE, list(LEVELS).index(lvl), ("SEAS", "PERS").index(per), s])
                x2 = seas_path(2 * T, sig, phin, g) if per == "SEAS" else pers_path(2 * T, phi, s2, g)
                bg, mem = x2[:T], x2[T:]; fs.append(feats(bg)); st = starts(s)
                def put(name, v, ev):
                    pd.DataFrame({"timestamp": np.arange(T), "value": v}).to_csv(raw / f"{name}.csv", index=False)
                    lists[ds].append(name); events[name] = ev
                put(f"{c}_s{s:02d}_CLEAN", bg, []); put(f"{c}_s{s:02d}_MEM", mem, [])
                for typ in TYPES:
                    for Lk in LENS:
                        for k in KS:
                            gv = np.random.default_rng([BASE, 7, s, TYPES.index(typ), LENS.index(Lk), k])
                            v, ev = inject(bg, st, typ, Lk, k, gv); put(f"{c}_s{s:02d}_{typ}_{Lk}_k{k}", v, ev)
            design["bg_features"][c] = {k: [round(float(np.mean([f[k] for f in fs])), 4), round(float(np.std([f[k] for f in fs])), 4)] for k in fs[0]}
    with open(raw / "datasets_multivariate.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        for d, sigs in lists.items(): w.writerow([d, str(tuple(sigs))])
    with open(raw / "anomalies.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["signal", "events"])
        for d, sigs in lists.items():
            for s_ in sigs: w.writerow([s_, json.dumps(events[s_])])
    design["n_series"] = sum(len(v) for v in lists.values()); design["windows"] = design["n_series"] * (int((T - 240) / 60) + 1)
    (pathlib.Path(out) / "syn1_design.json").write_text(json.dumps(design, indent=1)); print(json.dumps({k: design[k] for k in ("n_series", "windows", "bg_features")}, indent=1))

if __name__ == "__main__":
    main(sys.argv[1])
