"""PR #123 b618ff9 | Summarise existing Stage 12 results. No training, inference or writes.

Usage: python3 pr123_audit.py /path/to/research/core_synthesis_2026_12_02/stage12
Requires numpy and pandas. The final two sensitivity checks are exploratory.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]


def csv(path):
    return pd.read_csv(root / path, dtype={"id": str})

def macro(df, columns):
    return df.groupby("group_id")[columns].mean().mean()

events = csv("S12_TAXONOMY/full/events.csv")
single = events[events.n_events == 1]
miss = single[single.B0_hit == 0]
print("單事件漏報的分類轉移")
print(pd.crosstab(miss["class"], miss.class_pseudo, margins=True))
for label in ("class", "class_pseudo"):
    for hit in (0, 1):
        x = single[(single.B0_hit == hit) & (single[label] != "UNKNOWN")]
        share = x[label].isin(["LONG", "CYCLE"])
        ge = share.groupby(x.group_id).mean().mean()
        print(label, "B0_hit", hit, "CYCLE+LONG", share.sum(), "/", len(x), "組等權", ge)

period = csv("S12_PERIOD/series.csv")
p = period.merge(events.drop_duplicates("id")[["id","period"]],on="id",validate="1:1")
p["d"] = p["PER1_VUS-PR"] - p["FIX240_VUS-PR"]
p = p[p.d.notna()]
for k, d in (("全部", p), ("週期估計一致",p[p.period == "consistent"])):
    for tag, sub in (("all",d),("<240",d[d.P0<240]),("=240",d[d.P0==240]),(">240",d[d.P0>240])):
        print(k,tag,"序列",len(sub),"來源組",sub.group_id.nunique(),"ΔVUS",macro(sub,["d"]).iloc[0])

print("P4 各組等權，依序為偵測率與正常點超標率")
v = csv("S12_PROBES/P4.csv")
v = v[v.a.notna() & v.expert.isin(["V0-PER", "V0-PREF"])]
for kind in ["SPIKE","SHAPE","SCALE","PER×2"]:
    for expert in ["V0-PER","V0-PREF"]:
        x = v[(v.kind == kind) & (v.expert == expert)]
        for band, sub in (("all",x),("<60",x[x.p<60]),(">=60",x[x.p>=60])):
            print(kind,expert,band,len(sub),"無覆蓋",int((sub.valid==0).sum()),
                  macro(sub,["detected","fpr"]).round(6).to_list())

print("F1 前綴內部無合法參考的視窗")
for r in period[period["FIX240-PREF_status"]=="ok"].to_dict("records"):
    # With eight or more full prefix windows, even a central query has an
    # eligible endpoint. Both endpoints are retained by uniform reference_ids.
    cut = r["train_end"]
    if cut >= 660:
        continue
    t = np.arange(0,cut-240+1,60)
    counts = (np.abs(t[:,None]-t[None,:]) >= 240).sum(1)
    print(r["id"],cut,counts.tolist())

print("A0 與 PER1 重放候選數")
for r in csv("S12_X/A/series.csv").to_dict("records"):
    p0,n,c = r["P0"],r["T"],r["train_end"]
    if p0 < 60 or r["layer"]=="診斷":
        continue
    print(r["id"],*((stop-c-240)//60+1 for stop in [n//60*60,(n-p0)//60*60+p0]))

print("C 共同區間的基準與 C1，逐序列等權")
c = root / "S12_X/C"
base = json.loads((c/"pilot.json").read_text())
anc = csv("S12_X/C/anchor.csv")
ci = anc[anc.arm=="C1"]
print(ci[["id","B0","hit","shift_hit"]].to_string(index=False))
for metric in ["AP","VUS","hit"]:
    print(metric, np.mean([m["B0_common"][metric] for m in base.values()]),
          ci[metric].mean(),ci["shift_"+metric].mean())
for sid in sorted(base):
    meta = json.loads((c / f"artifacts/{sid}.json").read_text())
    a,b = meta["event"] # inclusive
    starts = np.arange(meta["cut"],meta["hi"]-239,60)
    starts = starts[starts>=meta["lo"]]
    print(sid,"重疊候選",((starts<=b)&(starts+240>a)).sum(),"/",len(starts),
          "C1 命中窗最早資料備齊點距起點",meta["metrics"]["C1"]["delay"],"事件長",b-a+1)

print("正常穩定週期門檻移至相同設定的正常抖動序列，逐條等權")
with np.load(root/"S12_X/fixture/points.npz",allow_pickle=False) as ar:
    for method in ["L12p_patch","L12p_NN","L12p_fixed","L12p_perm","L12p_roll"]:
        rates = []
        for i in range(4):
            period = (120,240)[i%2]
            normal = ar[f"normal_{i}__{method}"][period:-period]
            jitter = ar[f"jitter_{i}__{method}"][period:-period]
            threshold = np.sort(normal)[-1-len(normal)//100]
            rates.append((jitter>threshold).mean())
        print(method,np.round(rates,6),np.mean(rates))

print("固定 240 點告警窗一對一配對敏感度")
series = csv("S12_X/pooling/series.csv").set_index("id")
rows = []
for line in (root/"S12_X/pooling/alerts.jsonl").read_text().splitlines():
    sid, intervals, arms = json.loads(line)
    for arm, alarms in arms.items():
        alarms = sorted(alarms)
        i = j = pairs = 0
        # Sorted non-overlapping events, fixed-width alarms. Match the
        # earliest overlapping pair, otherwise discard the earlier interval.
        while i < len(intervals) and j < len(alarms):
            a,b = intervals[i]
            s = alarms[j]
            if s+240<=a:
                j+=1
            elif b<=s:
                i+=1
            else:
                pairs+=1
                i+=1
                j+=1
        rows.append([series.at[sid,"group_id"],arm,series.at[sid,arm+"_hits"],
                     pairs,pairs/len(intervals) if intervals else np.nan])
df = pd.DataFrame(rows,columns=["group_id","arm","hits","pairs","recall"])
print(df.groupby("arm")[["hits","pairs"]].sum())
print(df.groupby(["group_id","arm"]).recall.mean().unstack().mean())
