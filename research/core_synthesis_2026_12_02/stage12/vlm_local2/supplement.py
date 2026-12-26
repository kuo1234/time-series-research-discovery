"""Score-only diagnostics on sealed predictions. No new point selection."""
import gzip
import json
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from predict import U,OUT,PRIVATE,L,load,STAGES


def edge_oracle(key,r,y):
    vals = Counter()
    for v in r["parents"]:
        l,h,p = v["b"]
        n = int(y[l:h].sum())
        for name,x in (("P",[]),("PQ",v["extras"]["ADD1"])):
            candidates = [L.trim(v["b"],i,j,x) for i in range(5) for j in range(5)]
            vals[name] += max(h-l-(b-a) for a,b in candidates if int(y[a:b].sum())==n)
    return dict(key=key,smooth=r["smooth"],P=vals["P"],PQ=vals["PQ"])


def diagnostics(key,y,pred):
    ev = U.runs(y)
    for r in pred["records"]:
        if r["alpha"]!="0.1" or r["smooth"]=="NONE":
            continue
        yield "oracle_only",edge_oracle(key,r,y)
        for name in ("ADD1","HEIGHT","UNION"):
            for method in ("MID","VALLEY","WIDE"):
                arm = name+"_"+method
                for j,v in enumerate(r["parents"]):
                    cut = v["cuts"][arm]
                    if not cut:
                        continue
                    z = L.split_score(ev,v["b"],cut)
                    yield "cuts",dict(key=key,smooth=r["smooth"],arm=arm,
                        parent_id=U.sha(f"{key}|{r['smooth']}|{j}")[:16],**z)
    for row in pred["thresholds"]:
        h = row["boxes"]
        def coverage(b):
            return {i for i,(a,z) in enumerate(ev) if any(l<z and a<r for l,r,_ in b)}
        prior = coverage(h["base"])
        fixed,refit = coverage(h["fixed"]),coverage(h["refit"])
        for f in (False,True):
            for g in (False,True):
                yield "refit",dict(key=key,smooth=row["smooth"],arm=row["arm"],fixed=f,refit=g,
                    count=sum((i in fixed)==f and (i in refit)==g for i in prior))


def main():
    out = defaultdict(list)
    roster = pd.read_csv(OUT/"roster_raw.csv")
    o = pd.read_csv(U.BASE/"roster.csv")
    assert roster.u279.eq(-1)[:350].tolist()==o.overlap.eq(0).tolist()
    assert roster.key[:350].equals(o.key)
    roster.loc[:349,"u279"]=o.overlap.eq(0).astype(float)
    roster["u279"]=roster.u279.astype("Int64")
    roster.to_csv(OUT/"roster.csv",index=False)
    roster = roster.set_index("key")
    truth = o.set_index("key").label_sha256
    synthetic = defaultdict(list)
    for st in STAGES:
        if st!="u":
            for r in pd.read_csv(U.W/f"private/synth/{st}/events_T.csv").itertuples():
                synthetic[r.key].append((r.start,r.end))
    for key,checksum in load(OUT/"pred_seal.json")["files"].items():
        file = PRIVATE/(key+".json.gz")
        assert U.digest(file)==checksum
        with gzip.open(file) as f:
            pred = json.load(f)
        if key in truth.index:
            y = np.load(U.versus.U/f"private/truth/{key}.npy").astype(int)
            assert U.sha(y.astype("int8").tobytes())==truth.at[key]
        else:
            y = np.zeros(roster.at[key,"T"],int)
            for a,b in synthetic[key]:
                y[a:b]=1
        for name,row in diagnostics(key,y,pred):
            out[name].append(row)
    for name,rows in out.items():
        pd.DataFrame(rows).to_csv(OUT/(name+".csv.gz"),index=False)
    a = pd.read_csv(U.OUT/"alarms.csv.gz",dtype={"alpha":str})
    f = pd.read_csv(U.OUT/"files.csv.gz")
    U.verify_baselines(f,a)
    f[f.arm.isin(["M2","N0","FULL"])].assign(inherited=True).to_csv(OUT/"ranking.csv.gz",index=False)
    ids = ["key","alpha","smooth"]
    base = pd.read_csv(OUT/"baseline.csv.gz",dtype={"alpha":str})
    z = base[base.key.isin(truth.index)].set_index(ids)
    ref = a[a.arm=="M2"].set_index(ids).loc[z.index]
    assert len(z)==3150
    for k in ["boxes","FP","FN","TP","match","points","outside","box_sha256","short_P","long_P"]:
        assert z[k].equals(ref[k]),k
    for st in ["p1check","p1shift"]:
        orig = pd.read_csv(U.PUB/(st+"_files.csv.gz")).fillna(0)
        def arm(k):
            return orig[orig.arm==k].drop(columns="arm").set_index("key").sort_index()
        assert arm("peak_old").equals(arm("peak_micro"))
        legacy = pd.read_csv(OUT/"legacy.csv.gz")
        for name,old in [("raw","FULL"),("micro","peak_micro"),("first","peak_first"),
                         ("micro_first","peak_micro_first")]:
            measured = legacy[(legacy.arm==name)&(legacy.smooth=="Bi")].set_index("key")
            for k in ("short_P","long_P"):
                np.testing.assert_array_equal(arm(old)[k],measured.loc[arm(old).index,k])
    print("Reconciled legacy ranks, boxes, synthetic peak arms and denominators")


if __name__=="__main__":
    main()
