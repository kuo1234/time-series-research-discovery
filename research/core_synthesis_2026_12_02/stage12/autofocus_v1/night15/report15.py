"""Anonymous complete-suite tables from the private, post-seal score ledger."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import sys
import time
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from native15 import ARMS, BASE, io, opened, s, validate
from analysis15 import cluster, family, stats, head, save, gate, select

FIELDS = ("VUS-PR","AP","Standard-F1")
POOL = ("J14","R_IN","R_OUT","R15","R_TAPER","R_ALL")
TARGETS = dict(M2=.6775200208320329,J14=.6948496263364365,LOCAL=.6917874136363409)


def read_results(pin, keys, op, tables):
    import rankwork, cache
    old = op.get(op.OLD/"roster.json",op.PRIOR)["rows"]
    out, receipts = HERE/"native",{}
    assert len(list(out.glob("*.json"))) == len(ARMS)*350
    values = {a:[] for a in (*ARMS,"N0")}
    costs = defaultdict(Counter)
    errors = defaultdict(list)
    for k in keys:
        seen = Counter()
        values["N0"].append(old[k]["historical"]["N0"])
        for a in ARMS:
            path = out/f"{k}_{a}.json"
            h = receipts[path.name] = io.sha(path)
            row = io.read(path,h)
            assert (row["key"],row["arm"],row["pin"]) == (k,a,pin)
            val = row["value"]
            validate(val)
            assert set(val)==cache.native_keys and max(row["errors"]) <= 1e-9
            values[a].append(val)
            assert row["native"] in ("HIT","MISS") and row["quick"] in ("HIT","MISS")
            seen[row["curve"]] += int(row["independent"])
            costs[a].update({row["native"]:1,"quick_"+row["quick"]:1,
                   "independent":int(row["independent"]), **{t:row[t] for t in ("seconds","q_seconds","check_seconds")}})
            errors[a].append(row["errors"])
        assert all(v==1 for v in seen.values())
    for a in values:
        v = values[a]
        policy = "get_metrics" if a!="N0" else "VP2_reproduction"
        metrics = {f:np.mean([r[f] for r in v]) for f in rankwork.METRICS}
        tables["official_metrics"].append(dict(head(a,policy=policy),**metrics,max_check=max(r["check"] for r in v)))
        if a == "N0":
            continue
        if a in BASE:
            assert abs(metrics["VUS-PR"]-TARGETS[a]) <= 1e-9
        err = np.max(errors[a],axis=0)
        tables["ranking"].append(dict(head(a),**{f:metrics[f] for f in FIELDS},
                worst=min(r["VUS-PR"] for r in v),
                **{k:costs[a][k] for k in ("HIT","MISS","quick_HIT","quick_MISS","independent",
                                          "seconds","q_seconds","check_seconds")},
                independent_error=err[0],quick_error=err[1],ap_error=err[2],standard_error=err[3]))
    return {f:{a:np.array([u[f] for u in v]) for a,v in values.items()} for f in FIELDS},receipts


def contrasts(tables,vectors,rows):
    c = cluster([r["source"] for r in rows])
    ix,count,_ = c
    assert len(count)==23
    sort = np.argsort(np.bincount(ix,weights=vectors["VUS-PR"]["J14"])/count)
    tests = []
    for field,z in vectors.items():
        for arm in (*z,"interaction"):
            refs = ["absolute","J14","M2"]
            if arm=="R15":
                refs.extend(a for a in ARMS if a not in (*refs,arm))
            elif arm=="interaction":
                refs = ["additivity"]
            for ref in refs:
                if arm==ref:
                    continue
                x = ((z["R15"]-z["R_IN"])-(z["R_OUT"]-z["J14"]) if arm=="interaction"
                     else z[arm] if ref=="absolute" else z[arm]-z[ref])
                info = dict(head(arm,ref),metric=field)
                row = dict(info, **stats(c,x))
                tables["source_ci"].append(row)
                if field=="VUS-PR" and ((arm not in (*BASE,"R15","N0") and ref=="J14")
                                      or (arm=="R15" and ref in ("R_ALL","R_SWAP"))):
                    tests.append(row)
                sums = np.bincount(ix,weights=x)
                omit = (sums.sum()-sums)/(len(x)-count)
                tables["leave_out"].append(dict(info,**{f"omit_{i+1}":v for i,v in enumerate(sorted(omit))}))
                tables["tail"].append(dict(info,**{f"worst_{i+1}":v for i,v in enumerate(sorted(x)[:10])}))
                if ref not in ("J14","M2") or field!="VUS-PR":
                    continue
                for j,g in enumerate([a for a in sort if count[a]>1]+[-1],1):
                    mask = ix==g if g>=0 else count[ix]==1
                    if mask.any():
                        tables["rank_sources"].append(dict(head(arm,ref,n=int(mask.sum())),
                                  group=f"G{j:02}" if g>=0 else "pooled",mean=x[mask].mean(),
                                  contribution=x[mask].sum()/350,drop=x[~mask].mean()))
    assert len(tests) == 11
    family(tests,"rank")


def panels(tables,z,rows,meta):
    from stats14 import groups
    masks = groups(rows)
    n = np.array([r["n"] for r in rows])
    masks.update(lt10k=n<10000,mid10k100k=(n>=10000)&(n<100000),ge100k=n>=100000)
    gates = gate([r["gate"] for r in meta])
    for i,name in enumerate(("off","low","high","full")):
        masks[name] = gates==i
    for w in (1.,.5,.25,.125,.0625,0.):
        masks["safe_"+str(w)] = np.array([t["safe_weight"]==w for t in meta])
    for panel,mask in masks.items():
        for arm in ARMS:
            diff = (z[arm]-z["J14"])[mask]
            row = head(arm,"J14",panel=panel,n=int(mask.sum()))
            if len(diff):
                row.update(vus=z[arm][mask].mean(),delta=diff.mean(),contribution=diff.sum()/350,
                           wins=int((diff>0).sum()),losses=int((diff<0).sum()),worst=diff.min())
            tables["subgroups"].append(row)
    return masks


def fixed(z,y):
    """Small independent check of the fixed-mask safety used by the two oracle filters."""
    from judge13 import event_table
    import rank15 as r
    rows = {}
    for mode in ("Bi","CAP240"):
        for name in ARMS:
            v = r.smooth(z[name],mode=="CAP240")
            mask = v > v.mean()+r.ndtri(.9)*v.std()
            boxes = r.runs(mask)
            peaks = [a+v[a:b].argmax() for a,b in boxes]
            event = event_table(y,mask,peaks)
            long = event["length"]>=61
            hit = (event["covered"]>0)&long
            peak = event["exact"]&long
            if name=="M2":
                old,anchors = hit,peak
            rows[mode,name] = dict(points=int(mask.sum()),normal=int((mask&~y).sum()),boxes=len(peaks),
                 empty=sum(not y[a:b].any() for a,b in boxes),lost=int((old&~hit).sum()),
                 gain=int((hit&~old).sum()),peak_lost=int((anchors&~peak).sum()),
                 peak_gain=int((peak&~anchors).sum()))
        assert not rows[mode,"R_SAFE"]["lost"]
    return rows


def collect_masks(pin):
    pub,files = opened(pin)
    import opening14 as op
    book = op.load(s.BOOK)
    result = {}
    for k,p,y,_,_,_ in op.cases(book):
        if not p["clean"]:
            z = dict(op.curves(book,k),**op.array(HERE/f"rank/{k}.npz",files[k]["pred"]))
            result[k] = {f"{m}/{a}":t for (m,a),t in fixed(z,y).items()}
    assert len(result)==350
    print("FIXED",io.save(HERE/"fixed.json",dict(pin=pin,files=result)))


def routing(tables,z,masks,fixed_rows,meta):
    modes = ("Bi","CAP240")
    def values(mode,a,key):
        return np.array([r[f"{mode}/{a}"][key] for r in fixed_rows])
    for panel in ("U350","off","low","high","full","short","mixed","long1_5","long6"):
        mask = masks[panel]
        for a,ref in [("R_ALL","J14"),("R15","J14"),("R15","R_ALL"),("R_SAFE","J14"),
                      ("R_IN","J14"),("R_OUT","J14")]:
            d = (z[a]-z[ref])[mask]
            for mode in modes:
                row = dict(head(a,ref,mode,panel,len(d)))
                if len(d):
                    row.update(delta=d.mean(),wins=int((d>0).sum()),losses=int((d<0).sum()),
                               worst=d.min(),contribution=d.sum()/350,
                               active=sum(int(r["inner"]+r["outer"]>0) for r,k in zip(meta,mask) if k))
                    for key in ("points","normal","empty","boxes","lost","gain","peak_lost","peak_gain"):
                        x = values(mode,a,key)[mask]
                        row[key] = x.sum()
                        if key in ("points","normal","empty","boxes"):
                            row["delta_"+key] = (x-values(mode,ref,key)[mask]).sum()
                        else:
                            row["max_"+key] = x.max()
                tables["routing"].append(row)
    ok = np.ones((len(POOL),len(fixed_rows)),bool)
    for policy,field in (("free",None),("cover","lost"),("cover_peak","peak_lost")):
        if field:
            for j,arm in enumerate(POOL):
                for mode in modes:
                    ok[j] &= values(mode,arm,field)==0
        names,v = select(z,POOL,ok)
        for panel in ("U350","short","mixed","long1_5","long6"):
            m = masks[panel]
            d = v[m]-z["J14"][m]
            t = dict(head("oracle","J14",policy,panel,len(d)),vus=v[m].mean(),
                     baseline=z["J14"][m].mean(),delta=d.mean(),contribution=d.sum()/350,
                     j14_best=int(((d==0)&ok[0,m]).sum()),higher=int((d>0).sum()),
                     lower=int((d<0).sum()),blind=(z["R15"][m]-z["J14"][m]).mean(),
                     remaining=(v[m]-z["R15"][m]).mean(),eligible=ok[:,m].sum(),
                     **{"picked_"+a:int((names[m]==a).sum()) for a in (*POOL,"M2")})
            for mode in modes:
                for key in ("points","normal","empty","boxes","lost","peak_lost"):
                    t[mode+"_"+key] = sum(r[f"{mode}/{a}"][key]
                                          for r,a,keep in zip(fixed_rows,names,m) if keep)
            assert t["picked_M2"]==int((~ok[:,m].any(axis=0)).sum())
            tables["oracle"].append(t)


def run(pin,fixed_pin):
    pub,files = opened(pin)
    import opening14 as op
    import score14
    book = op.load(s.BOOK)
    keys = sorted(k for k,t in book["rows"].items() if not t["clean"])
    fixed_data = io.read(HERE/"fixed.json",fixed_pin)
    assert fixed_data["pin"] == pin and set(fixed_data["files"])==set(keys)
    rr = [book["rows"][k] for k in keys]
    meta = [io.read(HERE/f"rank/{k}.json",files[k]["meta"]) for k in keys]
    tables = defaultdict(list)
    vectors,receipts = read_results(pin,keys,op,tables)
    contrasts(tables,vectors,rr)
    z = vectors["VUS-PR"]
    masks = panels(tables,z,rr,meta)
    routing(tables,z,masks,[fixed_data["files"][k] for k in keys],meta)
    dest = HERE/"rank_pub"
    dest.mkdir()
    hashes = {}
    for name,rows in tables.items():
        path = dest/f"{name}.csv"
        save(path,rows)
        hashes[path.name] = io.sha(path)
    private = io.save(HERE/"ledger.json",dict(pin=pin,files=receipts))
    print("RANK",io.save(dest/"rank_receipt.json",dict(at=time.time(),opened=pin,fixed=fixed_pin,
          private=private,files=hashes,n=len(receipts),rank=pub["rank"],code=io.sha(Path(__file__)))))


if __name__ == "__main__":
    if sys.argv[1]=="fixed":
        collect_masks(sys.argv[2])
    elif sys.argv[1]=="report":
        run(*sys.argv[2:])
