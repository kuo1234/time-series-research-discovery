"""CPU: --points reads fixed/; default rebuilds TABLES.md from results.json."""
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
B0 = "L12p_patch"


def calculate():
    import numpy as np
    from sklearn.metrics import average_precision_score
    from TSB_AD.evaluation.basic_metrics import generate_curve
    from frozen import dataset, fingerprint, PERIODS, NOISES, OUT, hashlib
    from tables import runs
    results, tokens, audit = [], [], {}
    for p in PERIODS:
        for noise in NOISES:
            cfg = f"P{p}_n{noise:.2f}"
            info = json.loads((OUT/(cfg+".json")).read_text())
            path = OUT/(cfg+".npz")
            assert hashlib.sha256(path.read_bytes()).hexdigest()==info["points"]
            assert info["code"]==fingerprint() and info["dtypes"]==["torch.float32"]*2
            rows = list(dataset(p,noise))
            assert set(info["series"])=={row[0] for row in rows}
            assert info["n_ref"]==4*len(info["starts"])
            audit[cfg] = {k:info[k] for k in ("n_ref","seconds","checks","peak","window_images")}
            with np.load(path) as z:
                assert len(z.files)==360
                scores = {k:v[p:-p] for k,v in z.items()}
            assert all(len(v)==12*p and np.isfinite(v).all() for v in scores.values())
            methods = sorted({k.split("|")[1] for k in scores})
            for method in methods:
                ref = np.concatenate([scores[n+"|"+method] for n,r,*_ in rows if r=="C"])
                threshold = float(np.sort(ref)[-1-len(ref)//100])
                for n,r,k,c,s in rows:
                    if r!="E":
                        continue
                    x = scores[n+"|"+method]
                    y = s.y[p:-p]
                    exc = x>threshold
                    episodes = runs(exc)
                    row = dict(cfg=cfg,kind=k,method=method,name=n,settings=c,
                               threshold=threshold,cal_fp=int((ref>threshold).sum()),
                               points=len(x),exc=int(exc.sum()),episodes=episodes)
                    if k=="rotation":
                        row["local"] = bool(exc[y].any())
                    if k=="swap":
                        ix = np.arange(0,len(x)-239,60)
                        best = int(ix[np.argmax([x[a:a+240].mean() for a in ix])])
                        row.update(hit=bool(exc[y].any()),top1=bool(y[best:best+240].any()),
                                   start=best+p,event=s.event,ap=float(average_precision_score(y,x)),
                                   vus=float(generate_curve(y.astype(int),x,30,thre=100)[-1]),
                                   off=int(exc[~y].sum()))
                    results.append(row)
            ids = info["segment_ids"]
            for method,vals in info["segments"].items():
                threshold = max(v for i,v in zip(ids,vals) if i["role"]=="C")
                orig = {(i["name"],i["e"]):v for i,v in zip(ids,vals) if i["var"]=="orig"}
                for i,v in zip(ids,vals):
                    if i["role"]!="E":
                        continue
                    delta = v-orig[i["name"],i["e"]]
                    if method.startswith("stage") and (method.endswith(("NN","perm")) or
                            (method.endswith("roll") and i["var"]=="rot")):
                        assert abs(delta)<1e-10
                    tokens.append(dict(i,cfg=cfg,method=method,score=v,threshold=threshold,
                                       alarm=v>threshold,delta=delta))
    assert len(results)==1920 and len(tokens)==3456
    (ROOT/"results.json").write_text(json.dumps(dict(window=results,token=tokens,audit=audit),
                                                  allow_nan=False))


def render():
    data = json.loads((ROOT/"results.json").read_text())
    by = defaultdict(list)
    for r in data["window"]:
        by[r["method"],r["kind"]].append(r)
    methods = [f"L{layer}p_{m}" for layer in (12,6) for m in ("patch","NN","fixed","roll","perm")]
    text = ["# 固定正常校準：整窗 240/60", "",
            "每列 72 件交換。救回／新增漏報以同預算 top1 對照 L12p_patch。","",
            "讀出|top1|救回|新漏|門檻命中|AP|VUS-PR|標記外超標點/條",
            "---|---:|---:|---:|---:|---:|---:|---:"]
    b = {r["name"]:r["top1"] for r in by[B0,"swap"]}
    for m in methods:
        a = by[m,"swap"]
        text.append(f"{m}|{sum(r['top1'] for r in a)}|{sum(r['top1'] and not b[r['name']] for r in a)}|"
                    f"{sum(not r['top1'] and b[r['name']] for r in a)}|{sum(r['hit'] for r in a)}|"
                    f"{mean(r['ap'] for r in a):.3f}|{mean(r['vus'] for r in a):.3f}|{mean(r['off'] for r in a):.1f}")
    for k in ("normal","jitter","rotation"):
        text += ["",f"## {k}（負例，整段）","",
                 "讀出|超標點%（逐條均）|超標點%（合併）|段/萬點|平均段長|最長段長|旋轉圈告警",
                 "---|---:|---:|---:|---:|---:|---:"]
        for m in methods:
            rows = by[m,k]
            den = sum(r["points"] for r in rows)
            dur = [b-a for r in rows for a,b in r["episodes"]]
            local = str(sum(r["local"] for r in rows))+"/72" if k=="rotation" else "—"
            text.append(f"{m}|{100*mean(r['exc']/r['points'] for r in rows):.2f}|"
                        f"{100*sum(r['exc'] for r in rows)/den:.2f}|{1e4*len(dur)/den:.2f}|"
                        f"{mean(dur) if dur else 0:.1f}|{max(dur,default=0)}|{local}")
    text += ["","## 獨立段交換與整圈重編（各 72 對）","",
             "讀出|正常超標|交換超標|旋轉超標|交換分數上升 >1e−10|最大交換絕對差",
             "---|---:|---:|---:|---:|---:"]
    t = defaultdict(list)
    for r in data["token"]:
        t[r["method"],r["var"]].append(r)
    for m in sorted({r["method"] for r in data["token"]}):
        v = [str(sum(r["alarm"] for r in t[m,k])) for k in ("orig","swap","rot")]
        changes = [r["delta"] for r in t[m,"swap"]]
        text.append("|".join([m,*v,str(sum(x>1e-10 for x in changes)),f"{max(map(abs,changes)):.4g}"]))
    text += ["","## 條件分解","","讀出|P / σ|交換 top1 / 12|門檻命中 / 12|穩定超標%|抖動超標%|旋轉超標%",
             "---|---|---:|---:|---:|---:|---:"]
    for m in methods:
        for cfg in data["audit"]:
            a = [r for r in by[m,"swap"] if r["cfg"]==cfg]
            vals = [f"{100*mean(r['exc']/r['points'] for r in by[m,k] if r['cfg']==cfg):.2f}"
                    for k in ("normal","jitter","rotation")]
            text.append(f"{m}|{cfg}|{sum(r['top1'] for r in a)}|{sum(r['hit'] for r in a)}|"+"|".join(vals))
    text += ["","## 相同層、相同池化、相同告警數：固定欄相對其他欄讀出","",
             "層|對照|救回|新漏|共同命中|共同漏報|抖動超標差（百分點）",
             "---|---|---:|---:|---:|---:|---:"]
    for layer in ("L6p","L12p"):
        fixed = layer+"_fixed"
        for arm in ("NN","roll","perm"):
            other = layer+"_"+arm
            ref = {r["name"]:r["top1"] for r in by[other,"swap"]}
            pairs = [(r["top1"],ref[r["name"]]) for r in by[fixed,"swap"]]
            counts = [str(pairs.count(v)) for v in ((1,0),(0,1),(1,1),(0,0))]
            fp = [mean(r["exc"]/r["points"] for r in by[m,"jitter"]) for m in (fixed,other)]
            text.append("|".join([layer,arm,*counts,f"{100*(fp[0]-fp[1]):+.2f}"]))
    text += ["","## 交換 top1：各交叉因子的邊際件數","",
             "讀出|e4 /24|e6 /24|e8 /24|phase 0 /36|phase .37P /36|7000 /36|7001 /36",
             "---|---:|---:|---:|---:|---:|---:|---:"]
    for m in methods:
        rows = by[m,"swap"]
        groups = [(k,v) for k,vs in (("event_cycle",(4,6,8)),("phase",(False,True)),
                                     ("seed",(7000,7001))) for v in vs]
        counts = [sum(r["top1"] for r in rows if
                      (bool(r["settings"][k]) if k=="phase" else r["settings"][k])==v)
                  for k,v in groups]
        text.append(m+"|"+"|".join(map(str,counts)))
    (ROOT/"TABLES.md").write_text("\n".join(text)+"\n")


if __name__=="__main__":
    if "--points" in sys.argv:
        calculate()
    render()
