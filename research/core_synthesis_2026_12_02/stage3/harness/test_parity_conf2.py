"""Parity: Stage 3 harness on re-encoded CONF2 vs Stage 2 recorded absolute_metric_summary.csv."""
import sys
from pathlib import Path
import pandas as pd, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import s3_eval as E
items, labels = E.load_cache("conf2")
methods = {**E.BASELINES, **E.stage2_methods()}
df, taus = E.outer_lobo(items, labels, methods)
s = E.summary(df, methods=list(methods))
print(E.fmt(s, "WS"))
ref = pd.read_csv(E.CS / "stage2/confirm_results/absolute_metric_summary.csv")
worst = 0
for _, r in ref.iterrows():
    g = r["group"]
    if g not in set(s.group) or r["method"] not in methods or r["metric"] not in s:
        continue
    v = s[(s.group == g) & (s.method == r["method"])][r["metric"]]
    if len(v):
        worst = max(worst, abs(float(v.iloc[0]) - r["mean"]))
print("max |delta| vs Stage 2 recorded summary over matched (group, method, metric):", worst)
