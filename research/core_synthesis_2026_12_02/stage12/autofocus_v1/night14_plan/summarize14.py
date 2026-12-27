"""First-pass aggregates from an authenticated score receipt. Review before distribution."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
import numpy as np
from seal14 import get


def interval(z,key,ref):
    src = sorted(set(s for s,_ in z))
    if len(src)!=23:
        raise ValueError("require all sources")
    idx = {name:i for i,name in enumerate(src)}
    groups = [idx[s] for s,_ in z]
    delta = np.asarray([r[key]-(r[ref] if ref else 0.) for _,r in z])
    sums = np.bincount(groups,weights=delta)
    n = np.bincount(groups)
    draws = np.random.default_rng(14).integers(0,len(src),size=(10000,len(src)))
    ci = np.quantile(sums[draws].sum(1)/n[draws].sum(1),[.025,.975])
    return dict(estimate=float(delta.mean()),equal_source=float((sums/n).mean()),
                lower=float(ci[0]),upper=float(ci[1]),loo_min=float(((sums.sum()-sums)/(len(z)-n)).min()))


def rates(rows,fields):
    by = defaultdict(lambda:np.zeros(3))
    for s,r in rows:
        by[s] += [r[k] for k in fields]
    return {s:float(2*t/max(1.,2*t+p+n)) for s,(t,p,n) in by.items()}


def tables(mode,records):
    grouped = defaultdict(list)
    for prior in records:
        panel = "CLEAN16" if prior["clean"] else "U350"
        s,z = prior["source"],prior["result"]
        if mode=="native":
            grouped[panel,"NONE","all"].append((s,z))
        elif mode=="alarm":
            for readout,arms in z.items():
                for label,row in arms.items():
                    if not label.endswith("/private_flow"):
                        grouped[panel,readout,label].append((s,row))
        elif mode=="marks":
            for label,row in z["rows"].items():
                row = dict(row)
                if "/" in label and label.split("/")[0] in z["windows"]:
                    kind = label.split("/")[0]
                    ref = z["rows"][kind+"/ink_g3_r5"]
                    x,b = [set(a["private_hits"])&set(z["private_missed"]) for a in (row,ref)]
                    row.update(single_gain=len(x-b),single_lost=len(b-x))
                grouped[panel,"marks",label].append((s,row))
        else:
            raise ValueError(mode)
    out = []
    for (panel,policy,label),rows in sorted(grouped.items()):
        if len(rows)!=(350 if panel=="U350" else 16):
            raise ValueError("partial table")
        base = dict(panel=panel,policy=policy,arm=label,files=len(rows))
        if mode=="native":
            for arm in sorted(rows[0][1]):
                for ref in [None,"LOCAL","M2","W2","R7"]:
                    if ref and (ref==arm or ref not in rows[0][1]):
                        continue
                    out.append(dict(base,arm=arm,reference=ref or "absolute",**interval(rows,arm,ref)))
        elif mode=="alarm":
            keys = ("points","normal","boxes","empty","triggered","tp_points","single","short2","long",
                    "peak_single","peak_short2","peak_long","lost_long","lost_short","lost_peak_single",
                    "lost_peak_short2","lost_peak_long","gain_peak_single","gain_long","gain_short",
                    "less_long","covered_long","fragments_long","full_long")
            item = dict(base,**{k:sum(row[k] for _,row in rows) for k in keys})
            if panel=="U350":
                auth = rates(rows,["edges","empty","missed"])
                one = rates(rows,["tp11","fp11","fn11"])
                if len(auth)!=23:
                    raise ValueError("source count")
                item.update(author_f1=np.mean(list(auth.values())),one_f1=np.mean(list(one.values())),
                            point_f1=np.mean([r["point_f1"] for _,r in rows]))
                if label.endswith("/alpha0.1"):
                    arm = label.split("/")[0]
                    trials = [rates(grouped[panel,policy,arm+"/alpha"+a],["edges","empty","missed"])
                              for a in ("0.1","0.01","0.001")]
                    item["author_max"] = np.mean([max(t[s] for t in trials) for s in auth])
            out.append(item)
        else:
            item = dict(base,**{k:sum(r[k] for _,r in rows) for k in
                               ("sent","normal","repeats","old_events","repeated_d0")})
            item["zero_files"] = sum(not r["sent"] for _,r in rows)
            item["max_sent"] = max(r["sent"] for _,r in rows)
            for name in ("outside","new","inside_fix","d0_added"):
                for i,group in enumerate(("single","short2","long")):
                    item[name+"_"+group] = sum(r[name][i] for _,r in rows)
            for k in ("single_gain","single_lost","fill"):
                if k in rows[0][1]:
                    item[k] = sum(r[k] for _,r in rows)
            out.append(item)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("receipt")
    p.add_argument("out",type=Path)
    a = p.parse_args()
    receipt = get(a.root/"receipt.json",a.receipt)
    op = get(a.root/"opened.json",receipt["opening"])
    count = 350 if op["mode"]=="native" else 366
    if len(receipt["files"])!=count:
        raise ValueError("expected full receipt")
    records = (get(a.root/f"{k}.json",h) for k,h in receipt["files"].items())
    rows = tables(op["mode"],records)
    with a.out.open("x",newline="",encoding="utf-8") as f:
        writer = csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    main()
