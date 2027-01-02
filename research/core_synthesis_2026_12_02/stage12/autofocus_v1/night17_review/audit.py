"""Check the published NIGHT17 tables. No raw series, inference or detector parameters."""
from pathlib import Path
from zipfile import ZipFile
from io import StringIO
import csv
import hashlib
import json
import math
import sys

import numpy as np

PIN = "164cfc5b531641006d6ce9eaadd9ac8f479e5f9d233a38083c70a290e9fb3621"
REV = "28997d8c68034d3451c172f0ee45305baaccbc9e"
MAINS = ("R17", "A17", "C17")


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def close(x, y):
    check(math.isclose(float(x), float(y), abs_tol=1e-10, rel_tol=0), (x, y))


def load(path):
    check(hashlib.sha256(path.read_bytes()).hexdigest() == PIN ==
          Path(str(path)+".sha256").read_text().split()[0], "release")
    with ZipFile(path) as z:
        check(len(set(z.namelist())) == len(z.namelist()) and z.testzip() is None, "integrity")
        prefix = "night17_results_v1/"
        check(all(x.startswith(prefix) for x in z.namelist()), "unexpected top level")
        files = {x[len(prefix):]: z.read(x) for x in z.namelist()}
    lines = files.pop("SHA256SUMS").decode().splitlines()
    manifest = {n.removeprefix("./"): h for h, n in (s.split(None,1) for s in lines)}
    check(manifest == {n:hashlib.sha256(b).hexdigest() for n,b in files.items()}
          and len(lines)==len(files), "manifest")
    check(json.loads(files["manifest.json"])["revision"] == REV, "revision")
    print("NIGHT17 verified",len(lines),"members",REV)
    return {k[:-4]:list(csv.DictReader(StringIO(v.decode("utf-8-sig"))))
            for k,v in files.items() if k.endswith(".csv") and "/" not in k}


def select(data, name, **keys):
    return [r for r in data[name] if all(r[k] == v for k,v in keys.items())]


def one(data, name, **keys):
    row, = select(data, name, **keys)
    return row


def bootstrap(data):
    pvals = {}
    for key in MAINS:
        rows = sorted(select(data,"cluster",comparison=key),key=lambda t:int(t["group"]))
        check([int(r["group"]) for r in rows] == list(range(23)), "source groups")
        n = np.array([int(r["n"]) for r in rows])
        d = np.array([float(r["total"]) for r in rows])
        check(len(n)==23 and n.sum()==(23 if key=="A17" else 822), "unit")
        # One source weight per cluster, controlling both members of the pair.
        w = np.random.Generator(np.random.PCG64(16)).multinomial(23,[1/23]*23,size=10000)
        sample = (w @ d)/(w @ n)
        mean = d.sum()/n.sum()
        lo,hi = np.percentile(sample,[2.5,97.5])
        pvals[key] = (1+np.count_nonzero(abs(sample-mean)>=abs(mean)))/10001
        r = one(data,"paired",comparison=key)
        for k,v in dict(estimate=mean,lo=lo,hi=hi,p=pvals[key]).items():
            close(r[k],v)
        print(key, "delta CI p", *(f"{v:.9f}" for v in (mean,lo,hi,pvals[key])))
    adj = 0.
    for i,k in enumerate(sorted(pvals,key=pvals.get)):
        adj = min(1.,max(adj,(3-i)*pvals[k]))
        close(adj,one(data,"paired",comparison=k)["holm3"])
        print(k, "Holm",adj)


def audit(d):
    bootstrap(d)
    panel = "Full822"
    def metric(arm):
        return float(one(d,"ranking",arm=arm,panel=panel)["VUS-PR"])
    groups = {r["group"]:r for r in select(d,"sensitivity",panel=panel,arm="R17",reference="J14")}
    for tags in (("short","mixed","long1_5","long6plus"),("duplicate0","duplicate1")):
        total = 0.
        for tag in tags:
            n = int(groups[tag]["n"])
            diff = float(groups[tag]["delta"])
            print("R17-J14",tag,n,"mean",round(diff,7),"file sum",round(n*diff,6))
            total += n*diff
        close(total/822,metric("R17")-metric("J14"))
    for p in ("New472","New472_YAHOO","New248"):
        r=one(d,"rank_change",panel=p,arm="R17")
        print(p, "identical c/c2",r["duplicate"],"/",r["n"])
    ceiling = float(one(d,"oracle",panel=panel,mode="fixed_points",arm="extended",
                        policy="coverage")["score"])
    print("Max mean regret for .70",round(ceiling-.70,9))
    print("Peak sets: panel mode type smooth raw both smooth-only raw-only union D0")
    for r in select(d,"peak_cross",arm="M2",policy="0.1"):
        p,m = r["panel"],r["mode"]
        a = one(d,"alarm",panel=p,arm="M2",reference="M2",mode=m,policy="0.1")
        # For this self-comparison only, the code names the *missing* view.
        for tag in ("single","short2","long"):
            sm,raw,only_sm,only_raw = [int(r[k+"_"+tag]) for k in
                                       ("old_old","raw_old_old","raw_only","smooth_only")]
            overlap = sm-only_sm
            check(sm==int(a["peak_"+tag]) and overlap==raw-only_raw>=0, "intersection")
            union = overlap+only_sm+only_raw
            check(union<=int(a[tag]),"outside alarm")
            if p==panel:
                print(p,m,tag,sm,raw,overlap,only_sm,only_raw,union,a["d0_"+tag])
    guard = one(d,"guard",panel=panel,arm="A17")
    print("A17 changed / fallback",guard["changed"],guard["w5"])
    print("CTX K5: panel target-files eligible visible exact protected-ceiling exact/eligible file-mean")
    for r in select(d,"outside",arm="CTX",policy="K5"):
        p = r["panel"]
        cap = one(d,"capacity",arm="CTX",policy="K5",mode="all",panel=p)
        t,v,k = [int(r[x]) for x in ("targets","visible_single","single")]
        check(k<=v<=t and k<=int(cap["exact_optimal"]) and cap["OPTIMAL"]==r["n"],"targets")
        check(int(r["paid"])==sum(int(r[x]) for x in ("new","normal","repeat_global")),"paid")
        print(p,r["target_files"],t,v,k,cap["exact_optimal"],
              f"{k/t:.6f}" if t else "NA",r["target_recall"])
        if p==panel:
            print("not visible / visible missed / exact",t-v,v-k,k)
            extra=one(d,"swap",arm="C17",policy="K5",panel=p)
            print("protected +1 files possible / visual / chosen",extra["keep_all_possible"],
                  extra["keep_all_visual"],extra["keep_all_chosen"])
    print("G16 L4 holdout fixed window two marks: kind gap rule n visible-both hit both")
    for r in select(d,"gpu_controls",panel="holdout",window="fixed",arm="G16",layer="L4",
                    policy="fixed",budget="two"):
        if r["kind"] in ("pair","single") and r["rule"] in ("early","mean","pair"):
            print(*(r[k] for k in ("kind","group","rule","n","visible_both","exact","both")))


if __name__ == "__main__":
    audit(load(Path(sys.argv[1])))
