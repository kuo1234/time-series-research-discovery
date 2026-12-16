"""python analyze.py --scores: CPU recomputation. No arguments: JSON -> markdown/CSV."""
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parent
POLICIES = ("top1","equal","joint","p99")
ARMS = ["B0"]+[f"{op}_{layer}_{m}" for op in ("avg","max","solo")
              for layer in ("L12","L6") for m in ("perm","fixed")]


def episodes(mask):
    import numpy as np
    ids = np.flatnonzero(mask)
    return [(int(v[0]),int(v[-1]+1)) for v in np.split(ids,np.flatnonzero(np.diff(ids)>9)+1) if len(v)]


def thresholds(cal):
    """Include tied groups atomically. Stop at first episode or time overflow."""
    import numpy as np
    x = np.array(cal)
    order = np.argsort(-x.ravel(),kind="stable")
    cap = x.size//100
    limit = 8*x.size//10000
    p99 = float(x.flat[order[cap]])
    mask = np.zeros_like(x,bool)
    count = 0
    for i,ix in enumerate(order[:cap+1]):
        value = float(x.flat[ix])
        if i==cap:
            break
        r,j = divmod(int(ix),x.shape[1])
        count += 1-int(mask[r,max(0,j-9):j].any())-int(mask[r,j+1:j+10].any())
        # When both neighbors belong to one episode they were already linked.
        if mask[r,max(0,j-9):j].any() and mask[r,j+1:j+10].any():
            left = np.flatnonzero(mask[r,:j])[-1]
            right = j+1+np.flatnonzero(mask[r,j+1:])[0]
            count += int(right-left<=9)
        mask.flat[ix] = True
        if value!=x.flat[order[i+1]] and count>limit:
            break
    seg = sum(len(episodes(v>value)) for v in x)
    assert seg<=limit and (x>value).sum()<=cap
    return dict(joint=value,p99=p99,n=int(x.size),joint_points=int((x>value).sum()),joint_segments=seg)


def alarms(x,thr):
    import numpy as np
    # Only 21/45 candidates => ceil(1%)=1. NMS does not change the first.
    cand = np.arange(0,len(x)-239,60)
    assert math.ceil(.01*len(cand))==1
    best = int(cand[np.argmax([x[j:j+240].mean() for j in cand])])
    duration = len(x)//100
    a = min(max(0,int(x.argmax())-duration//2),len(x)-duration)
    out = {}
    for k in POLICIES:
        if k=="top1" or k=="equal":
            mask = np.zeros(len(x),bool)
            mask[best:best+240] = k=="top1"
            if k=="equal":
                mask[a:a+duration] = True
        else:
            mask = x>thr[k]
        out[k] = mask
    return out


def rebuild():
    import numpy as np
    from sklearn.metrics import average_precision_score
    from TSB_AD.evaluation.basic_metrics import generate_curve
    from run import PERIODS,NOISES,OUT,digest,fingerprint
    results = dict(events=[],negative=[],rotation=[],calibration={},audit={})
    for p in PERIODS:
        for n in NOISES:
            cfg = f"P{p}_n{n:.2f}"
            md = json.loads((OUT/(cfg+".json")).read_text())
            path = OUT/(cfg+".npz")
            assert md["sha"]==digest(path) and md["code"]==fingerprint()
            cases = md["cases"]
            assert len(cases)==48 and md["m"]==4*len(md["starts"])
            with np.load(path) as z:
                raw = {k:v[p:-p].astype(float) for k,v in z.items()}
            assert len(raw)==44*7 and all(np.isfinite(v).all() for v in raw.values())
            results["audit"][cfg] = {k:md[k] for k in ("seconds","peak","images","cycle_images","m")}
            cids = [k for k,c in cases.items() if c["role"]=="C"]
            eids = [k for k,c in cases.items() if c["role"]=="E"]
            assert len(cids)==16 and len(eids)==28
            assert not {cases[k]["seed"] for k in cids}&{cases[k]["seed"] for k in eids}
            for layer in (6,12):
                rr = [r for r in md["rotation"] if r["layer"]==layer]
                cut = max(r["cost"] for r in rr if r["role"]=="C")
                orig = {(r["seed"],r["ph"],r["e"]):r["cost"] for r in rr if r["kind"]=="orig"}
                for r in rr:
                    if r["role"]!="E":
                        continue
                    delta = r["cost"]-orig[r["seed"],r["ph"],r["e"]]
                    if r["kind"]=="token4":
                        assert abs(delta)<1e-10 and r["shift"]==4
                    results["rotation"].append(dict(r,cfg=cfg,delta=delta,alarm=r["cost"]>cut))
            info = results["calibration"][cfg] = dict(scale={},cut={})
            scaled = {}
            for m in ["B0"]+[f"L{l}_{k}" for l in (6,12) for k in ("perm","fixed","roll")]:
                q1,mid,q3 = np.quantile(np.concatenate([raw[u+"|"+m] for u in cids]),[.25,.5,.75])
                assert q3>q1
                info["scale"][m] = [mid,q3-q1]
                scaled[m] = {u:(raw[u+"|"+m]-mid)/(q3-q1) for u in cids+eids}
            for arm in ARMS+["solo_L12_roll","solo_L6_roll"]:
                x = scaled["B0"]
                if arm!="B0":
                    op,m = arm.split("_",1)
                    f = {"avg":lambda a,b:(a+b)/2,"max":np.maximum,"solo":lambda a,b:b}[op]
                    x = {u:f(x[u],scaled[m][u]) for u in x}
                cut = info["cut"][arm] = thresholds([x[u] for u in cids])
                alarm = {u:alarms(x[u],cut) for u in eids}
                for u in eids:
                    c = cases[u]
                    if c["kind"]!="swap":
                        row = dict(cfg=cfg,arm=arm,name=u,kind=c["kind"],n=len(x[u]))
                        for k,mask in alarm[u].items():
                            row[k]=dict(points=int(mask.sum()),episodes=episodes(mask))
                        results["negative"].append(row)
                        continue
                    base = c["base"]
                    rot = u.replace("_swap","_rot")
                    assert cases[rot]["span"]==c["span"] and cases[base]["starts"]==cases[u]["starts"]
                    a,l,h,b = c["span"]
                    sl = slice(l-p,h-p)
                    y = np.zeros(len(x[u]),int)
                    y[sl] = 1
                    r = dict(cfg=cfg,arm=arm,id=cfg+"_"+u,span=c["span"],
                             ap=float(average_precision_score(y,x[u])),
                             vus=float(generate_curve(y,x[u],30,thre=100)[-1]),
                             peaks=[float(x[v][sl].max()) for v in (u,base,rot)])
                    for k in POLICIES:
                        hit,jit,benign = [bool(alarm[v][k][sl].any()) for v in (u,base,rot)]
                        r[k] = dict(hit=hit,jitter=jit,rot=benign,clean=hit and not jit and not benign,
                                    start=int(np.argmax(alarm[u][k]))+p if alarm[u][k].any() else None)
                    results["events"].append(r)
    assert len(results["events"])==72*15
    (ROOT/"results.json").write_text(json.dumps(results,allow_nan=False))


def render():
    data = json.loads((ROOT/"results.json").read_text())
    events,neg = defaultdict(dict),defaultdict(list)
    for r in data["events"]:
        events[r["arm"]][r["id"]]=r
    for r in data["negative"]:
        neg[r["arm"]].append(r)
    def refarm(m):
        return m.replace("_fixed","_perm") if m.startswith(("avg","max")) else "B0"
    with (ROOT/"pairs.csv").open("w",newline="") as fp:
        w = csv.writer(fp)
        w.writerow(["id","policy","arm","start","end","hit","jitter","rotation","clean","vs_B0",
                    "vs_perm","solo_hit","selected_start"])
        for m in ARMS:
            for uid,r in events[m].items():
                for k in POLICIES:
                    d = r[k]
                    def change(other):
                        if events[other][uid][k]["hit"]:
                            return "kept" if d["hit"] else "lost"
                        return "saved" if d["hit"] else "miss"
                    solo = "solo_"+m.split("_",1)[1] if m!="B0" else m
                    w.writerow([uid,k,m,*r["span"][1:3],d["hit"],d["jitter"],d["rot"],d["clean"],
                                change("B0"),change(refarm(m)) if refarm(m)!=m and m.endswith("fixed") and
                                not m.startswith("solo") else "",events[solo][uid][k]["hit"],d["start"]])
    text = ["# v3 逐法比較","", "交換、同段抖動、同段旋轉、淨辨識件數分母各 72。淨辨識＝只交換過線。",
            "負擔等權混合兩類正常（抖動底波各算三次、配對旋轉各一次）；段長含 ≤8 點缺口。"]
    for k in POLICIES:
        text += ["",f"## {k}","","讀出|交換|救回/新漏 vs B0|救回/新漏 vs 排列|同段抖動|同段旋轉|淨辨識|正常時間%|段/萬|平均段長|AP|VUS-PR",
                 "---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:"]
        for m in events:
            rows = events[m]
            def diff(other):
                ds = [r[k]["hit"]-events[other][uid][k]["hit"] for uid,r in rows.items()]
                return f"+{ds.count(1)}/−{ds.count(-1)}"
            burden = [r for r in neg[m] for _ in range(3 if r["kind"]=="jitter" else 1)]
            n = sum(r["n"] for r in burden)
            pts = sum(r[k]["points"] for r in burden)
            dur = [b-a for r in burden for a,b in r[k]["episodes"]]
            counts = [str(sum(r[k][v] for r in rows.values())) for v in ("hit","jitter","rot","clean")]
            text.append("|".join([m,counts[0],diff("B0"),diff(refarm(m)) if m.endswith("fixed") and
                not m.startswith("solo") else "—",*counts[1:],f"{100*pts/n:.3f}",f"{10000*len(dur)/n:.2f}",
                f"{mean(dur) if dur else 0:.1f}",*[f"{mean(r[v] for r in rows.values()):.3f}" for v in ("ap","vus")]]))
    text += ["","## W=P 單圈最佳循移（每格 C 最大值）","",
             "層|條件|過線/72|成本上升 >1e-10|平均自配殘差|最佳移4欄/72","---|---|---:|---:|---:|---:"]
    for layer in (12,6):
        for label in ("orig","token4","raw4","quarter"):
            rs = [r for r in data["rotation"] if r["layer"]==layer and r["kind"]==label]
            text.append(f"{layer}|{label}|{sum(r['alarm'] for r in rs)}|{sum(r['delta']>1e-10 for r in rs)}|"
                        f"{mean(r['residual'] for r in rs):.6g}|{sum(r['shift']==4 for r in rs)}")
    text += ["","## 獨立校準後的正常負擔（各序列只算一次）","",
             "政策|讀出|類別|超標點/總點|段數|段/萬點|平均長|最長",
             "---|---|---|---:|---:|---:|---:|---:"]
    for k in ("p99","joint"):
        for m in events:
            for kind in ("jitter","rot"):
                rows = [r for r in neg[m] if r["kind"]==kind]
                pts = sum(r[k]["points"] for r in rows)
                n = sum(r["n"] for r in rows)
                dur = [b-a for r in rows for a,b in r[k]["episodes"]]
                text.append(f"{k}|{m}|{kind}|{pts}/{n}|{len(dur)}|{10000*len(dur)/n:.2f}|"
                            f"{mean(dur) if dur else 0:.1f}|{max(dur,default=0)}")
    text += ["","## W240/S60 跨界窗：最佳循移分支單用","",
             "政策|層|同半圈抖動|同半圈良性旋轉|交換|僅交換命中","---|---|---:|---:|---:|---:"]
    for k in POLICIES:
        for layer in (12,6):
            rs = events[f"solo_L{layer}_roll"].values()
            text.append(f"{k}|{layer}|"+"|".join(str(sum(r[k][v] for r in rs))
                                                  for v in ("jitter","rot","hit","clean")))
    (ROOT/"TABLES.md").write_text("\n".join(text)+"\n")


if __name__=="__main__":
    if "--scores" in sys.argv:
        rebuild()
    render()
