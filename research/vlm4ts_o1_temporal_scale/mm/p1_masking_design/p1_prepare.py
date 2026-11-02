"""Write P1 synthetic series in the upstream layout (MM-1 convention) and the scorer job list. Label-free except
anomalies.csv, which upstream preprocess.py reads only to draw masks (it does not change the line images).
Usage: python p1_prepare.py <E>"""
import sys, json, csv, pathlib, numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent)); import p1_gen as G
E = pathlib.Path(sys.argv[1]).resolve(); raw = E / "data" / "raw"; raw.mkdir(parents=True, exist_ok=True)
gen = E / "gen"; des, man = G.gen(str(gen)); lists = {}
for m in man:
    ds = f"SYNP1_{m['bg']}"; x = np.load(gen / f"{m['name']}.npy")
    pd.DataFrame({"timestamp": np.arange(len(x)), "value": x}).to_csv(raw / f"{m['name']}.csv", index=False)
    lists.setdefault(ds, []).append(m["name"])
with open(raw / "datasets_multivariate.csv", "w", newline="") as fh:
    w = csv.writer(fh); [w.writerow([d, str(tuple(v))]) for d, v in lists.items()]
with open(raw / "anomalies.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["signal", "events"]); [w.writerow([m["name"], json.dumps(m["events"])]) for m in man]
(E / "jobs.json").write_text(json.dumps([[f"SYNP1_{m['bg']}", m["name"]] for m in man]))
print(json.dumps(des))
