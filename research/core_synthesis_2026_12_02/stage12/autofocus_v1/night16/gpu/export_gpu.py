"""Open only paired seals. Emit counts without keys or absolute coordinates."""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
import sys
import numpy as np
from run_gpu import ARMS, REFS, SEEDS, HERE, g, save
from lock_gpu import checked

def row(panel,arm,reference,policy,n,**kw):
    return dict(version="16.1",mode="synthetic",panel=panel,arm=arm,reference=reference,
                policy=policy,n=n,missing=0,status="EXPLORE",**kw)

def write(path,rows):
    with path.open("x",newline="",encoding="ascii") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def measures(pred,p,gap,kind,policy,paid):
    s = pred["start"]
    pts = [pred["point"]] if paid else []
    if policy in ("two3","two1"):
        pts.append(pred["extra"+policy[-1]])
        assert abs(pts[0]-pts[1])>=int(policy[-1])
    assert all(s<=q<s+61 for q in pts)
    target = [p,p+gap] if kind=="pair" else [p] if kind in ("single","mixed") else []
    dist = min((abs(q-t) for q in pts for t in target),default=9999)
    length = max(0,min(s+61,p-35)-max(s,p-120)) if kind=="mixed" and paid else 0
    long = kind=="mixed" and any(p-120<=q<p-35 for q in pts)
    return dict(sent=int(paid),marks=len(pts),visible=int(paid and any(s<=t<s+61 for t in target)),
                exact=int(dist==0),within1=int(dist<=1),within2=int(dist<=2),
                both=int(kind=="pair" and set(target)<=set(pts)),long_visible=int(length>0),
                coverage=length,long_peak=int(long),width=pred["width"],flat=int(pred["width"]>1),
                saturated=int(pred["strength"]==1),strength=pred["strength"])

def groups(period,sign,p,gap,kind):
    yield "all"
    yield f"period{period}"
    yield f"sign{sign}"
    yield f"cell{period}_{sign}"
    if kind in ("single","pair"):
        yield "offset"+str(p%60)
    if kind=="pair":
        yield "gap"+str(gap)
        delta = g.cf.column((p+gap)%60,60)-g.cf.column(p%60,60)
        yield "boundary" if p//60!=(p+gap)//60 else ("same","adjacent","far")[min(delta,2)]

def aggregate(panel,records,thresholds):
    counts = defaultdict(Counter)
    seeds = []
    for seed in SEEDS[panel]:
        hits = Counter()
        for k,_,p,gap in g.fixtures(seed):
            _,period,sign,kind = k
            result = records[str(k)]
            for policy in ("fixed","trim","two3","two1","refuse","prefix"):
                preds = result["trim" if policy=="trim" else "full"]
                def send(a):
                    test = "G16" if policy=="prefix" else a
                    return policy not in ("refuse","prefix") or preds[test]["strength"]>thresholds[test]
                values = {a:measures(preds[a],p,gap,kind,policy,send(a)) for a in ARMS}
                if kind=="single" and policy=="fixed":
                    hits.update({a:v["exact"] for a,v in values.items()})
                base = values["G16"]
                for a,v in values.items():
                    diff = dict(n=1,move=int(preds[a]["point"]!=preds["G16"]["point"]),
                        window_move=int(preds[a]["start"]!=preds["G16"]["start"]),
                        gain=max(0,base["exact"]-v["exact"]),loss=max(0,v["exact"]-base["exact"]),
                        lost_visible=max(0,v["long_visible"]-base["long_visible"]),
                        lost_peak=max(0,v["long_peak"]-base["long_peak"]),
                        lost_coverage=int(v["coverage"]>base["coverage"]))
                    for group in groups(period,sign,p,gap,kind):
                        counts[policy,kind,group,a].update({**v,**diff})
        seeds.append([hits[a] for a in ARMS])
    rows = []
    for (policy,kind,group,a),v in sorted(counts.items()):
        n = v.pop("n")
        rows.append(row(panel,a,"G16",policy,n,kind=kind,group=group,threshold=thresholds[a],
                        rate=v["sent"]/n,move_rate=v["move"]/n,**v))
    return rows,np.array(seeds)

def paired(panel,hits):
    n = len(hits)
    draws = np.random.default_rng(16).integers(n,size=(10000,n))
    pairs = []
    for a in REFS:
        d = hits[:,0]-hits[:,ARMS.index(a)]
        b = d[draws].sum(1)
        total = int(d.sum())
        lo,hi = np.percentile(b/(4*n),[2.5,97.5])
        p = (1+int((abs(b-total)>=abs(total)).sum()))/10001
        pairs.append(row(panel,"G16",a,"fixed",n,metric="single_exact",delta=total/(4*n),
                         lo=lo,hi=hi,p=p,holm=None,wins=int(sum(d>0)),ties=int(sum(d==0)),
                         losses=int(sum(d<0)),drop1=(total-int(d.max()))/(4*(n-1)) if n>1 else "NA",
                         drop2=int(np.sort(d)[:-2].sum())/(4*(n-2)) if n>2 else "NA",
                         histogram=":".join(map(str,np.bincount(d+4,minlength=9)))))
    prev = 0
    for i,o in enumerate(sorted(pairs,key=lambda r:r["p"])):
        o["holm"] = prev = max(prev,min(1,(3-i)*o["p"]))
        if panel=="holdout":
            o["status"] = "PASS" if o["lo"]>0 and prev<.05 and min(o["drop1"],o["drop2"])>0 else "FAIL"
    return pairs

def export(work,out,lockpin,donepin):
    assert g.digest(work/"lock.json")==lockpin and g.digest(work/"holdout.json")==donepin
    lock,done = [json.loads((work/(n+".json")).read_text()) for n in ("lock","holdout")]
    assert done["lock"]==lockpin and done["state"]==lock["state"]
    assert lock["locked"]<done["startup"]["start"]
    assert all(g.digest(HERE/k)==v for k,v in lock["analysis"].items())
    out.mkdir()
    controls,cost,pairs = [],[],[]
    for panel in SEEDS:
        source = done if panel=="holdout" else lock
        data = source[panel]
        records = checked(work,panel,data)
        rows,hits = aggregate(panel,records,lock["dev"]["thresholds"])
        assert dict(zip(ARMS,hits.sum(0)))==data["hits"]
        controls.extend(rows)
        pairs.extend(paired(panel,hits))
        for x in data["costs"]:
            cost.append(row(panel,"G16+redraw","none",x["direction"],len(records),
                       images=x["calls"]*8,renders=x["calls"]*8,calls=x["calls"],
                       views_per_case=192,redraw_per_case=192,reused_images=0,
                       **{k:x[k] for k in ("wall","cpu","peak","start","end","pin")}))
        if panel!="dev":
            s = source["startup"]
            cost.append(row(panel,"geometry","none","startup",120,images=0,renders=s["renders"],
                        calls=0,views_per_case=0,redraw_per_case=0,reused_images=0,
                        **{k:s[k] for k in ("wall","cpu","peak","start","end")},pin="NA"))
    for name,rows in (("controls",controls),("cost",cost),("paired",pairs)):
        write(out/f"gpu_{name}.csv",rows)
    assert save(out/"gpu_lock.json",lock)==lockpin
    assert save(out/"gpu_done.json",done)==donepin

if __name__=="__main__":
    export(Path(sys.argv[1]),Path(sys.argv[2]),*sys.argv[3:])
