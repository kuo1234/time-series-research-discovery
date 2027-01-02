"""Post-seal five-panel aggregation. Retain identities and all row evidence on site."""
from collections import Counter,defaultdict
import csv
from pathlib import Path as P
import sys
import numpy as np
sys.path.insert(0,str(P(__file__).resolve().parent))
from score870 import HERE,ROOT,io,ARMS,registry,inputs,opened,UOPEN
from stats16 import paired


def header(panel,arm,n,reference="M2",mode="NONE",policy="native"):
    return dict(version="16.1-870",panel=panel,arm=arm,n=n,reference=reference,mode=mode,
                policy=policy,missing=0,status="OK")


def panels(reg,keys):
    scope = np.array([reg[k]["scope"] for k in keys])
    src = np.array([reg[k]["source"] for k in keys])
    masks = dict(U350=scope=="old",New472=scope=="extra",Full822=scope!="tune",
                 Tuning48=scope=="tune",All870=np.ones(len(keys),bool))
    assert [int(m.sum()) for m in masks.values()]==[350,472,822,48,870]
    assert dict(Counter(src[masks["New472"]]))==dict(Stock=10,UCR=152,WSD=86,YAHOO=224)
    masks["New248"] = masks["New472"] & (src!="YAHOO")
    for name in ("Stock","UCR","WSD","YAHOO"):
        masks["New472_"+name] = masks["New472"] & (src==name)
    return {p:np.flatnonzero(mask) for p,mask in masks.items()},src


def save(dest,tables):
    dest.mkdir()
    for name,rows in tables.items():
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with (dest/(name+".csv")).open("x",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=keys,restval="NA")
            writer.writeheader()
            writer.writerows(rows)


def compare(tables,h,f,values,src,direction=1):
    result = paired(values,src,direction)
    delta = values.mean()
    if result["status"]=="OK":
        assert abs(result.pop("mean")-delta)<1e-10
    if result.get("trim","NA") is None:
        result["trim"] = "NA"
    tables["paired"].append(dict(h,metric=f,delta=delta,direction=direction,**result))


def read_rank(pin,ledger,rec,reg,keys):
    import opening14 as op
    import score14,rankwork,cache
    prior = io.read(ROOT/"night16/rank_pub_ledger.json",ledger)
    assert prior["pin"]==UOPEN
    old = opened(UOPEN)
    labels = io.read(op.VP/"out/REAL_opened.json",rec["truth"])["truth"]
    book = op.load(io.read(ROOT/"night16/opened.json",UOPEN)["book"])
    data,files = [],{}
    for k in keys:
        row = rec["files"][k]
        j = row["u350"]
        h = labels[reg[k]["key"]]
        if j:
            assert book["rows"][j]["truth"]==h and book["rows"][j]["key"]==reg[k]["key"]
            assert book["rows"][j]["source"]==reg[k]["source"]
            oldrow = io.read(ROOT/f"night16/native/{j}.json",prior["files"][j])
            assert oldrow["opened"]==UOPEN and oldrow["pin"]==old["rank"]
            raw = oldrow["data"]
        else:
            path = HERE/f"native/{k}.json"
            files[k] = io.sha(path)
            scored = io.read(path,files[k])
            assert (scored["pin"],scored["pred"],scored["truth"],scored["job"])==(pin,row["pred"],h,"native")
            raw = scored["data"]
        assert set(raw)==set(ARMS)
        with np.load(io.check(HERE/row["lane"]/f"{k}.npz",row["pred"])) as z:
            for arm,r in raw.items():
                v = r["metrics"]
                assert cache.digest(z[arm])==r["curve"] and set(v)==cache.native_keys
                assert abs(v["VUS-PR"]-r["opt"])<=1e-9 and max(r["errors"])<=1e-9
                assert np.isfinite(list(v.values())).all()
        data.append(raw)
    assert len(files)==520
    return data,files


def rank_tables(tables,data,masks,src):
    fields = sorted(data[0]["M2"]["metrics"])
    z = {a:{f:np.array([d[a]["metrics"][f] for d in data]) for f in fields} for a in ARMS}
    for panel,ix in masks.items():
        for a in ARMS:
            h = header(panel,a,len(ix),"absolute")
            avg = {f:y[ix].mean() for f,y in z[a].items()}
            tables["ranking"].append(dict(h,**avg,reach70=int(avg["VUS-PR"]>=.7)))
            rows = [data[i][a] for i in ix]
            new = [data[i][a] for i in ix if i not in masks["U350"]]
            fresh = sum(r["state"]=="MISS" for r in new)
            checks = sum(r["independent"]=="new" for r in new)
            tables["preflight"].append(dict(h,prediction_reuse=len(rows)-len(new),prediction_new=len(new),
                native_reuse=len(rows)-fresh,native_new=fresh,opt_reuse=len(rows)-checks,opt_new=checks,
                opt_shared=sum(r["independent"]=="shared" for r in new),opt_missing=0,native_missing=0,
                max_error=max(max(r["errors"]) for r in rows),new_seconds=sum(r["seconds"]+r["check_s"] for r in new)))
            for f in ("VUS-PR","AP","Standard-F1"):
                for ref in ("absolute","M2","J14","R_FLOOR"):
                    if a==ref:
                        continue
                    values = z[a][f][ix]-(0 if ref=="absolute" else z[ref][f][ix])
                    compare(tables,dict(h,reference=ref),f,values,src[ix])
            if panel in ("U350","New472","Tuning48"):
                for f in ("VUS-PR","AP","Standard-F1"):
                    for value in sorted(z[a][f][ix]):
                        tables["rank_values"].append(dict(h,n=1,metric=f,value=value))


F1 = dict(author=("edges","empty","missed"),one=("tp11","fp11","fn11"),point=("tp_points","normal","fn_points"))
BASE = "points normal normal_total boxes hit_boxes empty split_events merged_boxes events d0_centers long_points covered_long full_long less_long fragments_long sum_fraction_long".split()
BASE += "dense_groups dense_all dense_one dense_merged dense_exact_all dense_exact_one total truth_points".split()
BASE += list(dict.fromkeys(f for t in F1.values() for f in t if f not in BASE))
BASE += [p+t for p in ("truth_","d0_","","gain_","lost_","peak_","gain_peak_","lost_peak_")
         for t in ("single","short2","short","long")]


def f1(row,fields):
    a,b,c = (row[k] for k in fields)
    return 2*a/(2*a+b+c) if a else 0.


def summarize_alarm(tables,rows,src,masks):
    for key in rows[0]:
        mode,policy,a,ref = key.split("/")
        if ref!="M2" and a!="R16":
            continue
        metrics = np.array([[r[key][f] for f in BASE] for r in rows],float)
        for panel,ix in masks.items():
            h = header(panel,a,len(ix),ref,mode,policy)
            names,labels = np.unique(src[ix],return_inverse=True)
            total = np.zeros((len(names),len(BASE)))
            np.add.at(total,labels,metrics[ix])
            row = {k:int(v) if k!="sum_fraction_long" else v for k,v in zip(BASE,total.sum(0))}
            group = []
            for j,line in enumerate(total):
                raw = dict(zip(BASE,line))
                g = dict(h,group=f"S{j+1:02}",n=int((labels==j).sum()),
                         **{k:int(raw[k]) for fields in F1.values() for k in fields})
                for kind,fields in F1.items():
                    g[kind] = f1(raw,fields)
                group.append(g)
            tables["f1_source"].extend(group)
            for kind,fields in F1.items():
                row[kind+"_macro"] = np.mean([g[kind] for g in group])
                row[kind+"_micro"] = f1(row,fields)
            row["fpr"] = row["normal"]/row["normal_total"]
            row["coverage_long"] = row["covered_long"]/row["long_points"] if row["long_points"] else "NA"
            row["event_long"] = row["sum_fraction_long"]/row["truth_long"] if row["truth_long"] else "NA"
            tables["alarm"].append(dict(h,sources=len(names),**row))
    source = defaultdict(dict)
    for r in tables["f1_source"]:
        if r["reference"]=="M2":
            source[r["panel"],r["mode"],r["policy"],r["arm"]][r["group"]] = r
    for (p,m,b,a),data in source.items():
        if a=="M2":
            continue
        ref = source[p,m,b,"M2"]
        for metric in ("author","one"):
            x = np.array([data[k][metric]-ref[k][metric] for k in sorted(data)])
            h = header(p,a,len(x),"M2",m,b)
            compare(tables,h,metric+"_macro",x,sorted(data))


def alarm_tables(pin,rec,reg,keys,masks,src,tables):
    import opening14 as op
    labels = io.read(op.VP/"out/REAL_opened.json",rec["truth"])["truth"]
    alarm,outside,checks = [],[],{}
    for k in keys:
        path = HERE/f"alarm/{k}.json"
        checks[k] = io.sha(path)
        r = io.read(path,checks[k])
        assert r["pin"]==pin and r["pred"]==rec["files"][k]["pred"] and r["job"]=="alarm"
        assert r["truth"]==labels[reg[k]["key"]]
        assert len(r["data"]["alarm"])==510 and len(r["data"]["outside"])==12
        alarm.append({a:{f:v[f] for f in BASE} for a,v in r["data"]["alarm"].items()
                      if a.endswith("/M2") or "/R16/" in a})
        outside.append(r["data"]["outside"])
    summarize_alarm(tables,alarm,src,masks)
    summarize_review(tables,outside,src,masks)
    return checks


def report(pin,ledger,dest):
    rec,cfg = inputs(pin)
    reg = registry()
    keys = sorted(reg)
    masks,src = panels(reg,keys)
    tables = defaultdict(list)
    data,files = read_rank(pin,ledger,rec,reg,keys)
    rank_tables(tables,data,masks,src)
    checks = alarm_tables(pin,rec,reg,keys,masks,src,tables)
    out = HERE/dest
    save(out,tables)
    print("LEDGER",io.save(HERE/(dest+"_ledger.json"),dict(pin=pin,u350=ledger,native=files,
         alarm=checks,tables={p.name:io.sha(p) for p in out.glob("*.csv")})))


def summarize_review(tables,outside,src,masks):
    for key in outside[0]:
        a,k = key.split("/")
        for panel,ix in masks.items():
            h = header(panel,a,len(ix),"CTX","Bi","K"+k)
            counts = Counter()
            for i in ix:
                counts.update(outside[i][key])
            tables["outside"].append(dict(h,**counts))
            if a!="CTX":
                for f in ("single","visible_single","new","normal","repeat_global"):
                    values = np.array([outside[i][key][f]-outside[i]["CTX/"+k][f] for i in ix])
                    compare(tables,h,f,values,src[ix],-1 if f in ("normal","repeat_global") else 1)


if __name__=="__main__":
    assert __debug__
    report(*sys.argv[1:])
