"""Run on the scoring host. Export aggregate statistics without private file identifiers."""
from collections import Counter,defaultdict
import csv
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from native16 import HERE,io,opened,prev,NAMES,require
from rank16 import LIBRARY,EXTENDED
from stats16 import paired,holm
from evidence16 import oracle

V = "VUS-PR"
FIELDS = (V,"AP","Standard-F1")
LIBS = dict(old=LIBRARY,new=EXTENDED,union=tuple(dict.fromkeys(LIBRARY+EXTENDED)))


def head(arm,reference="absolute",policy="get_metrics",n=350,panel="U350",mode="NONE",status="OK"):
    return dict(version="16.1",panel=panel,arm=arm,reference=reference,mode=mode,policy=policy,
                n=n,missing=0,status=status)


def save(root,tables):
    root.mkdir()
    for name,rows in tables.items():
        require(rows,name)
        fields = list(dict.fromkeys(k for row in rows for k in row))
        with (root/(name+".csv")).open("x",newline="",encoding="utf8") as f:
            w = csv.DictWriter(f,fieldnames=fields,restval="NA")
            w.writeheader()
            w.writerows(rows)


def inference(x,sources,direction):
    v = paired(x,sources,direction)
    if v.get("status")!="OK":
        return dict(status="INSUFFICIENT",delta=x.mean() if len(x) else "NA")
    v["delta"] = v.pop("mean")
    _,ix = np.unique(sources,return_inverse=True)
    sums = np.bincount(ix,weights=x)
    return dict(v,total=x.sum(),ties=len(x)-v["wins"]-v["losses"],
                positive=int((direction*sums>0).sum()),negative=int((direction*sums<0).sum()),
                drop_file=np.delete(x,np.argmax(x*direction)).mean())


def contrast(tables,arm,ref,metric,x,sources,direction=1,family="explore",mode="NONE"):
    h = dict(head(arm,ref,mode=mode),metric=metric,family=family,direction=direction)
    row = dict(h,**inference(x,sources,direction))
    tables["source_ci"].append(row)
    _,ix,n = np.unique(sources,return_inverse=True,return_counts=True)
    y = np.bincount(ix,weights=x)
    omit = (y.sum()-y)/(len(x)-n)
    tables["leave_out"].append(dict(h,**{f"omit_{i+1}":v for i,v in enumerate(sorted(omit))}))
    tables["tail"].append(dict(h,**{f"worst_{i+1}":v for i,v in enumerate(sorted(x,key=lambda t:t*direction)[:10])}))
    for i,(total,num) in enumerate(zip(y,n)):
        tables["rank_sources"].append(dict(h,n=num,group=f"S{i+1:02}",sum=total,mean=total/num,
                   contribution=total/len(x),share=total/y.sum() if y.sum() else "NA",omit=omit[i],
                   gap_to_target=.70-total/num if ref=="absolute" and metric==V else "NA"))
    return row


def adjust(tables,family,n):
    rows = [r for r in tables["source_ci"] if r["family"]==family]
    require(len(rows)==n,family)
    for r,p in zip(rows,holm([r["p"] for r in rows])):
        r["holm"] = p


def collect(pin,lanes,keys,tables):
    import cache
    files = io.read(HERE/"rank/sealed.json",lanes["rank"])["files"]
    extra = io.read(HERE/"controls/sealed.json",lanes["controls"])["files"]
    native,meta,controls,ledger = [],[],[],{}
    require({p.stem for p in (HERE/"native").glob("*.json")}==set(keys),"roster")
    for k in keys:
        path = HERE/f"native/{k}.json"
        ledger[k] = io.sha(path)
        row = io.read(path,ledger[k])
        require((row["pin"],row["opened"],row["book"],row["job"])==
                (lanes["rank"],pin,prev.BOOK,"native") and set(row["data"])==set(NAMES),"receipt")
        meta.append(io.read(HERE/f"rank/{k}.json",files[k]["meta"]))
        controls.append(io.read(HERE/f"controls/{k}.json",extra[k]["meta"])["routes"])
        seen = set()
        with np.load(io.check(HERE/f"rank/{k}.npz",files[k]["pred"])) as z:
            for a in NAMES:
                r = row["data"][a]
                require(cache.digest(z[a])==r["curve"] and set(r["metrics"])==cache.native_keys
                        and max(r["errors"])<=1e-9 and abs(r["metrics"][V]-r["opt"])<=1e-9
                        and (r["independent"]=="shared")==(r["curve"] in seen),"curve check")
                seen.add(r["curve"])
        native.append(row["data"])
    for a in NAMES:
        rows = [d[a] for d in native]
        vals = {f:np.mean([r["metrics"][f] for r in rows]) for f in sorted(cache.native_keys)}
        counts = Counter(r["state"] for r in rows)
        opt = Counter(r["independent"] for r in rows)
        require(counts["HIT"]+counts["MISS"]==opt["historical"]+opt["new"]+opt["shared"]==350,"coverage")
        tables["official_metrics"].append(dict(head(a),**vals))
        tables["ranking"].append(dict(head(a),**{f:vals[f] for f in FIELDS},
                                      changed=sum(d[a]["curve"]!=d["J14"]["curve"] for d in native)))
        err = np.max([r["errors"] for r in rows],axis=0)
        tables["preflight"].append(dict(head(a),reuse=counts["HIT"],fresh=counts["MISS"],
                    opt_reuse=opt["historical"]+opt["shared"],opt_shared=opt["shared"],opt_new=opt["new"],
                    opt_missing=0,opt_error=err[0],ap_error=err[1],f1_error=err[2],check=err[3]))
        tables["rank_cost"].append(dict(head(a),seconds=sum(r["seconds"] for r in rows),
                    check_seconds=sum(r["check_s"] for r in rows),forward=0))
        for field in FIELDS:
            for val in sorted(r["metrics"][field] for r in rows):
                tables["rank_values"].append(dict(head(a,n=1),metric=field,value=val))
    return native,meta,controls,ledger


def routing(tables,sources,native,meta,controls,z,alarms,masks):
    ceilings = [oracle(d,a,LIBS) for d,a in zip(native,alarms,strict=True)]
    for key in ceilings[0]:
        rows = [r[key] for r in ceilings]
        lib,policy = key.split("/")
        x = np.array([r["value"] for r in rows])
        falls = sum(r["fallback"] for r in rows)
        if lib=="old":
            require(abs(x.mean()-dict(free=.717317,cover=.716452,cover_peak=.716100)[policy])<1e-6,
                    "historical ceiling")
            if policy=="cover_peak":
                require(falls==14,"historical fallback")
        h = head(lib,"J14",policy)
        row = dict(h,mean=x.mean(),delta=(x-z["J14"]).mean(),fallback=falls,
                   eligible=sum(r["eligible"] for r in rows))
        for a in (*LIBS[lib],"M2"):
            row[a] = sum(r["choice"]==a for r in rows)
        tables["oracle"].append(row)
        contrast(tables,"oracle_"+key,"J14",V,x-z["J14"],sources)
    for lib,arm,field in (("old","R_PICK","picked"),("new","R_PICK16","picked16")):
        best = np.maximum.reduce([z[a] for a in LIBS[lib]])
        fixed = max(LIBS[lib],key=lambda a:z[a].mean())
        for name,mask in masks.items():
            if not mask.any():
                continue
            delta = (z[arm]-z["J14"])[mask]
            gap = (best-z[arm])[mask]
            tables["route_groups"].append(dict(head(arm,"J14","main",len(delta),name),
                delta=delta.mean(),contribution=delta.sum()/350,regret=gap.mean(),
                fixed=fixed,headroom=(best-z[fixed])[mask].mean(),correct=int((gap==0).sum()),
                wins=int((delta>0).sum()),losses=int((delta<0).sum())))
        for variant in ("main",*controls[0][lib]):
            choices = [r[field] for r in meta] if variant=="main" else [r[lib][variant] for r in controls]
            score = np.array([z[a][i] for i,a in enumerate(choices)])
            if variant=="main":
                require(np.array_equal(score,z[arm]),"routing score")
            else:
                contrast(tables,arm,lib+"_"+variant,V,z[arm]-score,sources,family="route13")
            regret = best-score
            tables["routing"].append(dict(head(arm,"J14",variant),mean=score.mean(),regret=regret.mean(),
                 correct=int((regret==0).sum()),changed=sum(d[a]["curve"]!=d["J14"]["curve"]
                 for d,a in zip(native,choices)),**{a:choices.count(a) for a in LIBS[lib]},
                 **{f"worst_{i+1}":v for i,v in enumerate(sorted(regret,reverse=True)[:10])}))
    contrast(tables,"R_PICK16","R16",V,z["R_PICK16"]-z["R16"],sources,family="route13")
    adjust(tables,"route13",13)


def report(pin,moves_pin,alarm_pin,review_pin,dest):
    lanes = opened(pin)
    import opening14 as op
    import score14, rankwork
    import stats14
    import cache
    keys = sorted(k for k,v in op.load(prev.BOOK)["rows"].items() if not v["clean"])
    book = op.load(prev.BOOK)
    rows = [book["rows"][k] for k in keys]
    sources = np.array([r["source"] for r in rows])
    moves = io.read(HERE/"moves.json",moves_pin)
    require(moves["pin"]==pin and set(moves["features"])==set(keys),"moves")
    features = [moves["features"][k] for k in keys]
    tables = defaultdict(list)
    for name,counts in moves["totals"].items():
        mode,stage,a,b = name.split("/")
        tables["turnover"].append(dict(head(a,b,stage,mode=mode),**counts))
    native,meta,controls,ledger = collect(pin,lanes,keys,tables)
    masks = stats14.groups(rows)
    for key in ("close","sparse"):
        masks[key] = np.array([r[key] for r in features])
    masks["high_g"] = np.array([v["parent"]["gate"]>=.5 for v in meta])
    masks["c_eq_c2"] = np.array([v["parent"]["duplicate_scale"] for v in meta])
    for w in (1.,.5,.25,.125,.0625,0.):
        masks["safe_"+str(w)] = np.array([r["safe_weight"]==w for r in meta])
    for h in ("8","30","60"):
        tables["scales"].append(dict(head("L"+h,"R_FLOOR"),valid=sum(r["passes"][h] for r in controls),
                                     chosen=sum(r["eligible"][h] for r in meta)))
    tables["scales"].append(dict(head("R16","R_FLOOR"),added=sum(r["added"] for r in meta),
               lift=sum(r["lift"] for r in meta),identical=sum(not r["added"] for r in meta),
               **{f:sum(r[f] for r in features) for f in ("moved","mass","tied","tiny")}))
    for field in FIELDS:
        z = {a:np.array([d[a]["metrics"][field] for d in native]) for a in NAMES}
        for a in NAMES:
            for ref in (("absolute",*NAMES) if a=="R16" else ("absolute","J14","M2")):
                if ref==a:
                    continue
                x = z[a] if ref=="absolute" else z[a]-z[ref]
                family = "explore"
                if field==V and a=="R16":
                    if ref=="J14":
                        family = "primary"
                    elif ref in ("R_FLOOR","L8","L30","L60","R_NOF","R_SHIFT","R_SAFE16"):
                        family = "rank7"
                contrast(tables,a,ref,field,x,sources,family=family)
                if ref!="J14":
                    continue
                for panel,mask in masks.items():
                    sub = x[mask]
                    row = head(a,ref,n=len(sub),panel=panel)
                    tables["subgroups"].append(dict(row,metric=field,contribution=sub.sum()/350,
                                                     **inference(sub,sources[mask],1)))
        if field==V:
            for a,v in dict(M2=.6775200208320329,J14=.6948496263364365,R_FLOOR=.695833364).items():
                require(abs(z[a].mean()-v)<1e-9,"baseline")
            adjust(tables,"rank7",7)
            path = HERE/"alarm"
            receipt = io.read(path/"private_alarm_receipt.json",alarm_pin)
            require(receipt["pin"]==lanes["rank"] and len(receipt["files"])==366,"alarm")
            alarms = []
            for k in keys:
                r = io.read(path/f"private_a/{k}.json",receipt["files"][k])
                require((r["book"],r["pin"],r["job"])==(prev.BOOK,lanes["rank"],"alarm"),"row")
                alarms.append(r["data"])
            routing(tables,sources,native,meta,controls,z,alarms,masks)
    main = io.read(HERE/"review/run/private/main.json",review_pin)
    require(set(main)==set(keys) and all(main[k]["source"]==r["source"] and main[k]["n"]==r["n"]
            for k,r in zip(keys,rows)),"B/C source alignment")
    for arm,metric,direction in (("B16","single",1),("CTX_C16","repeat_global",-1)):
        x = np.array([main[k][arm][metric]-main[k]["CTX"][metric] for k in keys],float)
        r = contrast(tables,arm,"CTX",metric,x,sources,direction,"primary","K5")
        r["policy"] = "25 marks"
    adjust(tables,"primary",3)
    tables["paired"] = [r for r in tables["source_ci"] if r["family"]!="explore"]
    out = HERE/dest
    save(out,tables)
    print("LEDGER",io.save(HERE/(dest+"_ledger.json"),dict(pin=pin,files=ledger,moves=moves_pin,
          alarm=alarm_pin,review=review_pin,report=io.sha(Path(__file__)),tables={p.name:io.sha(p) for p in out.glob("*.csv")})))


if __name__=="__main__":
    report(*sys.argv[1:])
