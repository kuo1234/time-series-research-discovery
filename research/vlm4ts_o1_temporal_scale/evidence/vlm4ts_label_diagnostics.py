"""Label-only diagnostics for the VLM4TS audit (CPU, no model inference).
Inputs: datasets.csv and anomalies.csv from the Orion S3 bucket (small text files).
Series lengths are NOT downloaded: Yahoo A2/A3/A4 use constant T (1421/1680/1680, = Table 4 total points / 100 signals).
Usage: python vlm4ts_label_diagnostics.py <dir with datasets.csv and anomalies.csv>
"""
import ast, sys, pathlib
import numpy as np, pandas as pd

d = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
datasets = {}
for ln in (d / "datasets.csv").read_text().strip().splitlines():
    name, rest = ln.split(",", 1)
    datasets[name] = list(ast.literal_eval(rest.strip().strip('"')))
an = pd.read_csv(d / "anomalies.csv"); an["events"] = an["events"].apply(ast.literal_eval)
ev = dict(zip(an.signal, an.events))

def events_df(name):
    rows = []
    for s in datasets[name]:
        for i, (a, b) in enumerate(sorted(ev.get(s, []), key=lambda x: x[0])):
            rows.append((s, i, a, b))
    return pd.DataFrame(rows, columns=["signal", "i", "start", "end"])

# (1) events per dataset (compare with paper Table 4)
for k in ["SMAP","MSL","YAHOOA1","YAHOOA2","YAHOOA3","YAHOOA4","artificialWithAnomaly","realAdExchange","realAWSCloudwatch","realTraffic","realTweets"]:
    n = [len(ev.get(s, [])) for s in datasets[k]]
    print(f"{k:24s} signals={len(n):3d} events={sum(n):4d} events/signal={np.mean(n):.2f}")

# (2) Yahoo event geometry (Yahoo timestamps are integer indices, unit step)
Tconst = {"YAHOOA2": 1421, "YAHOOA3": 1680, "YAHOOA4": 1680}
for k in ["YAHOOA1","YAHOOA2","YAHOOA3","YAHOOA4"]:
    e = events_df(k); e["len"] = e.end - e.start + 1
    gaps = []
    for s, g in e.groupby("signal"):
        st, en = g.start.values, g.end.values
        for j in range(len(g)):
            nb = []
            if j > 0: nb.append(st[j] - en[j-1])
            if j < len(g) - 1: nb.append(st[j+1] - en[j])
            gaps.append(min(nb) if nb else np.inf)
    gaps = np.array(gaps)
    print(k, "mean_len=%.2f len1=%.3f nb<=15:%.3f nb<=60:%.3f nb<=240:%.3f" % (e["len"].mean(), (e["len"]==1).mean(), (gaps<=15).mean(), (gaps<=60).mean(), (gaps<=240).mean()))

# (3) fraction of windows containing >=1 / >=2 events, per window length (stride = w/4)
print("dataset w step frac_win>=1 frac_win>=2")
for k, T in Tconst.items():
    e = events_df(k)
    for w, step in [(240,60),(224,56),(112,28),(56,14),(28,7)]:
        cnts = []
        for s, g in e.groupby("signal"):
            st, en = g.start.values, g.end.values
            for ws in range(1, T - w + 2, step):
                cnts.append(((st <= ws + w - 1) & (en >= ws)).sum())
        c = np.array(cnts)
        print(f"{k} {w:3d} {step:2d} {np.mean(c>=1):.3f} {np.mean(c>=2):.3f}")
