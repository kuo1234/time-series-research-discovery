"""MM-1 synthetic generator (deterministic, CPU). T=1680 (= Yahoo A3 length; 25 windows at w240/s60).
Backgrounds: SEAS P in {30,60 (1 start phase), 40,120 (2), 80 (4), 100 (5)}: sin(2*pi*t/P + phi0) + 0.3*AR1(0.8, unit var);
             AR: smooth aperiodic AR1(0.97, unit var) (no period; phase arms must fall back).
Anomaly types (amplitudes in units of the background SD): SPIKE (1 pt, +4 SD), LEVEL (30 pts, +2 SD),
             PHASE (30 pts where the seasonal component is replaced by its half-period-shifted copy; AR bg: sign flip of
             the de-meaned segment). Recurrence R in {1,4,12} events per series (uniform starts in [120, T-150], gap>=40).
Per (bg, seed): one CLEAN series + 9 anomalous series that share the same background draw.
Writes <out>/data/raw/{series.csv, anomalies.csv, datasets_multivariate.csv} and <out>/mm1_design.json."""
import csv, json, pathlib, sys, numpy as np, pandas as pd
T, NSEED, BASE = 1680, 5, 20261031
BGS = ["P30", "P60", "P40", "P120", "P80", "P100", "AR"]
TYPES = {"SPIKE": (1, 4.0), "LEVEL": (30, 2.0), "PHASE": (30, None)}; RS = [1, 4, 12]

def ar1(n, phi, g):
    e = g.standard_normal(n) * np.sqrt(1 - phi ** 2); x = np.empty(n); x[0] = g.standard_normal()
    for t in range(1, n): x[t] = phi * x[t - 1] + e[t]
    return x

def background(bg, g):
    t = np.arange(T)
    if bg == "AR": return ar1(T, 0.97, g), None, None
    P = int(bg[1:]); ph = g.uniform(0, 2 * np.pi); seas = np.sin(2 * np.pi * t / P + ph)
    return seas + 0.3 * ar1(T, 0.8, g), seas, P

def starts(R, L, g):
    ok = np.zeros(T, bool); ok[120:T - 150] = True; out = []
    for _ in range(R):
        a = int(g.choice(np.flatnonzero(ok))); out.append(a); ok[max(0, a - L - 40):a + L + 40] = False
    return sorted(out)

def inject(x, seas, P, typ, R, g):
    L, k = TYPES[typ]; y = x.copy(); sd = x.std(); ev = []
    for a in starts(R, L, g):
        b = a + L - 1
        if typ in ("SPIKE", "LEVEL"): y[a:b + 1] += k * sd
        elif seas is not None:                             # PHASE: seasonal part shifted by half a period
            y[a:b + 1] = x[a:b + 1] - 2 * seas[a:b + 1]          # seasonal part -> sin(.+pi) = -sin(.)
        else:
            seg = x[a:b + 1]; y[a:b + 1] = 2 * seg.mean() - seg
        ev.append([a, b])
    return y, ev

def main(out):
    raw = pathlib.Path(out) / "data" / "raw"; raw.mkdir(parents=True, exist_ok=True)
    lists, events = {}, {}
    for bi, bg in enumerate(BGS):
        ds = f"SYNMM_{bg}"; lists[ds] = []
        for s in range(NSEED):
            x, seas, P = background(bg, np.random.default_rng([BASE, bi, s]))
            def put(name, v, ev):
                pd.DataFrame({"timestamp": np.arange(T), "value": v}).to_csv(raw / f"{name}.csv", index=False)
                lists[ds].append(name); events[name] = ev
            put(f"{bg}_s{s}_CLEAN", x, [])
            for ti, typ in enumerate(TYPES):
                for R in RS:
                    y, ev = inject(x, seas, P, typ, R, np.random.default_rng([BASE, bi, s, 7, ti, R]))
                    put(f"{bg}_s{s}_{typ}_R{R}", y, ev)
    with open(raw / "datasets_multivariate.csv", "w", newline="") as fh:
        w = csv.writer(fh); [w.writerow([d, str(tuple(v))]) for d, v in lists.items()]
    with open(raw / "anomalies.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["signal", "events"])
        for d, v in lists.items():
            for s_ in v: w.writerow([s_, json.dumps(events[s_])])
    design = {"T": T, "NSEED": NSEED, "BASE": BASE, "BGS": BGS, "TYPES": {k: list(v) for k, v in TYPES.items()}, "RS": RS,
              "n_series": sum(len(v) for v in lists.values())}
    design["windows"] = design["n_series"] * (int((T - 240) / 60) + 1)
    (pathlib.Path(out) / "mm1_design.json").write_text(json.dumps(design, indent=1)); print(json.dumps(design))

if __name__ == "__main__":
    main(sys.argv[1])
