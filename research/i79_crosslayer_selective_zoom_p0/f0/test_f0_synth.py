"""Synthetic end-to-end test of f0_core + f0_stats (no real data, no real labels). Plants a D6 signal at events in mode 'signal'."""
import sys, pathlib, shutil, subprocess, json
import numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).parent)); import f0_core as fc
BENCH = ["A1","A2","A3","A4","MSL","NAB_AWS","NAB_AdEx","NAB_Art","NAB_Traffic","NAB_Tweets","SMAP"]
def run(mode, out):
    out = pathlib.Path(out); shutil.rmtree(out, ignore_errors=True); (out/"phaseA").mkdir(parents=True); (out/"phaseB").mkdir()
    rng = np.random.default_rng(1); SR, EV, MT = [], [], []
    for b in BENCH:
        for k in range(8):
            f = f"s{k}"; T = int(rng.integers(900, 2000)); base = rng.normal(size=T)
            INC, FINP, B6P, B3P, B9P, T60, DIFF = [rng.normal(size=T) for _ in range(7)]
            iv = []; lab = np.zeros(T, bool)
            for e in range(4):
                a = int(rng.integers(0, T-20)); L = int(rng.choice([2, 8, 20])); iv.append((a, min(T-1, a+L-1))); lab[a:a+L] = True
                T60[a:a+L] += 8  # fine view sees it -> rescuable
                if mode == "signal": B6P[a:a+L] += 3; FINP[a:a+L] -= 3
            Sc, Sf, R = fc.signals(INC, FINP, B6P, B3P, B9P, T60, DIFF); A = fc.phaseA_series(b, f, T, Sc, Sf, R)
            rows, pos, harm = fc.events_outcome(T, iv, Sc, Sf, A["Qc"], A["Qf"], A, lab)
            nres = {d: sum(r[f"{d}_rescuable"] for r in rows) for d in ("exact","pm8")}
            met = fc.series_metrics(A, pos, nres)
            for r in rows: r.update(benchmark=b, series=f)
            for r in met: r.update(benchmark=b, series=f)
            EV += rows; MT += met; SR.append(dict(benchmark=b, series=f, split="DEV" if k%2==0 else "HOLD"))
    pd.DataFrame(SR).to_csv(out/"phaseA"/"series.csv", index=False); pd.DataFrame(EV).to_csv(out/"phaseB"/"per_event.csv", index=False)
    pd.DataFrame(MT).to_csv(out/"phaseB"/"per_series_metrics.csv", index=False)
    r = subprocess.run([sys.executable, str(pathlib.Path(__file__).parent/"f0_stats.py"), str(out), "2000"], capture_output=True, text=True)
    print(mode, r.stdout.strip(), r.stderr[-1500:])
    d = json.load(open(out/"stats"/"f0_decision.json")); print(" gate0", d["gate0"]); print(" C1", {k:(round(v["point"],3), v["p_holm"]) for k,v in d["conditions"]["C1"].items()}, "C2", d["conditions"]["C2"])
for m in ("null", "signal"): run(m, f"/tmp/f0test_{m}")
# holm sanity
print(fc.holm({"a":0.01,"b":0.04,"c":0.03}))
print(fc.auroc([1,0,0,1],[0.9,0.1,0.5,0.4]))
