"""Offline review of the pinned REL4 public archive. No release code is imported."""
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
import csv
import io
import json
import sys

import numpy as np


PIN = "3bca15cd3132544b3676f700a45c5b5267843747b5a959320b06afb14ccd7635"
REV = "cd453437f8542a95881e148849a38b86df8ca00f"
PANEL = "Full822"


def require(test, message):
    if not test:
        raise ValueError(message)


def load(path):
    require(sha256(path.read_bytes()).hexdigest()==PIN==
            Path(str(path)+".sha256").read_text().split()[0], "archive")
    prefix = "vlm_rel4_results_v1/"
    with ZipFile(path) as z:
        names = z.namelist()
        require(len(names)==len(set(names)) and z.testzip() is None, "CRC or names")
        require(all(n.startswith(prefix) and ".." not in Path(n).parts for n in names), "paths")
        data = {n[len(prefix):]:z.read(n) for n in names if not n.endswith("/")}
    rows = data.pop("SHA256SUMS").decode().splitlines()
    hashes = {k:v for v,k in (r.split("  ",1) for r in rows)}
    require(len(rows)==len(data)==40 and hashes=={k:sha256(v).hexdigest() for k,v in data.items()}, "manifest")
    m = json.loads(data["manifest.json"])
    stamps = [datetime.fromisoformat(m["seals"][s]["utc"])
              for s in ("freeze","candidates","decisions","opened")]
    require(stamps[0]<stamps[1]<stamps[2]<datetime.fromisoformat(m["post_time"])<stamps[3], "order")
    require(m["commit"]==REV and m["post"]==8141963272 and m["requests"]==0 and
            m["V4"]==m["D4"]=="NOT_RUN", "scope")
    pins = {
        "freeze": "81ef0c4add592fb59622be490d58a1747fe39e218b41f799eef9a654c308e1db",
        "candidates": "863e5f28a5aede46526a18e0551b733cabe7e405023f66446a08aaa4efef0de7",
        "decisions": "85247e51a06d8460aa9c6e9c2aa0307c60a755c3e52c7fd35b983b56cd7ddd5e",
    }
    require(all(m["seals"][k]["sha256"] == v for k, v in pins.items()), "PR #129")
    require(m["paired_seed"] == 4218430 and m["draws"] == 10000, "resampling")
    print("verified", REV, len(rows), "members, zero new requests")
    return data


def read(data,table):
    return csv.DictReader(io.StringIO(data[table+".csv"].decode("utf-8-sig")))


def get(data,table,**fields):
    row, = (r for r in read(data,table) if r["panel"]==PANEL and all(r[k]==v for k,v in fields.items()))
    return row


def audit(d):
    sizes = {}
    totals = {}
    for row in read(d,"cluster"):
        if row["panel"]!=PANEL:
            continue
        s,n = row["source"],int(row["n"])
        require(sizes.setdefault(s,n)==n and n>0,"source size")
        key = s,row["table"],row["arm"],row["measure"]
        require(key not in totals,"duplicate")
        totals[key] = float(row["total"])
    ids = sorted(sizes)
    size = np.array([sizes[s] for s in ids])
    require(len(size)==23 and size.sum()==822,"panel")

    def vector(t,a,k):
        y = np.array([totals[s,t,a,k] for s in ids])
        require(np.isfinite(y).all() and (y==np.rint(y)).all(),(t,a,k))
        require(y.sum()==float(get(d,t,arm=a)[k]),(a,k))
        return y.astype(int)

    def paid(a,k):
        return vector("paid",a+"-O",k)

    def cap(a,k="single"):
        return vector("capacity",a,k)

    o,v = paid("O","single"),paid("V","single")
    gain,loss = paid("V","gain_single"),paid("V","loss_single")
    require(np.array_equal(v-o,gain-loss),"gross")
    for a in ("O","V","L"):
        require(np.array_equal(paid(a,"normal")+paid(a,"repeat")+paid(a,"new"),25*size),"payments")

    print("V-O change in normal / repeat / new",
          *((paid("V", k) - paid("O", k)).sum() for k in ("normal", "repeat", "new")))
    guard_keys = ("loss_all_single", "loss_all_short2", "loss_all_long", "edge_loss",
                  "loss_union_long", "guard_loss")
    print("V-O paid losses 1 / 2-60 / 61+ / edges / long with D0 / files failing guards",
          *(vector("safety", "V-O", k).sum() for k in guard_keys))
    print("V-O complete dense group losses and gains",
          *(vector("dense", "V-O", k).sum() for k in ("dense_loss", "dense_gain")))
    rng = np.random.Generator(np.random.PCG64(4218430))
    draws = rng.integers(23,size=(10000,23))
    delta = v-o
    t, = (r for r in read(d,"paired") if (r["panel"],r["table"],r["arm"],r["reference"],r["measure"])==
          (PANEL,"paid","V","O","single"))
    for title,est,boot,cols in [
        ("files",delta.sum()/size.sum(),delta[draws].sum(1)/size[draws].sum(1),("file_mean","lo","hi")),
        ("sources",(delta/size).mean(),(delta/size)[draws].mean(1),("source_mean","source_lo","source_hi"))]:
        vals = [est,*np.quantile(boot,[.025,.975])]
        require(np.allclose(vals,[float(t[k]) for k in cols],atol=1e-10,rtol=0),"bootstrap")
        print("V-O",title,*(f"{x:.9f}" for x in vals))
    print("O V O&V O|V",o.sum(),v.sum(),(o-loss).sum(),(o+gain).sum())

    vis,rep,re = [vector("sites","post",key) for key in ("visible","represented","regroup")]
    p3,p4 = cap("P3"),cap("P4_O")
    levels = [cap(k) for k in ("P0","P1","P2","P3")]+[re,p4,cap("P5_O")]
    require(all((a>=b).all() for a,b in zip(levels,levels[1:])) and np.array_equal(o,levels[-1]),"bounds")
    require(np.array_equal(p3-re,vector("sites","post","no_site")) and
            np.array_equal(re-p4,vector("sites","post","group_loss")),"decomposition")
    print("P0 P1 P2 P3 regroup P4 P5",*(a.sum() for a in levels))
    print("visible OVL OVL_only_beyond_OV outside_OVL",vis.sum(),rep.sum(),(rep-o-gain).sum(),(vis-rep).sum())
    print("P3 new singles outside OVL in any optimum: bounds",
          np.maximum(0,p3-rep).sum(),np.minimum(vis-rep,p3-o).sum())

    for arm in ("O","V","L"):
        require(not vector("supply","slate",arm+"_fallback").any(),"projection changed groups")
    require((vis>=rep).all() and (rep>=o+gain).all(),"union of sites")
    # For each source, the near misses are a subset of visible minus O.
    # At most (represented - O) of these can already have an exact V or L mark.
    d1 = paid("O","miss1")
    d2 = d1+paid("O","miss2")
    for radius,count in ((1,d1),(2,d2)):
        require((count<=vis-o).all(),"O near misses")
        lo = np.maximum(0,count-(rep-o))
        hi = np.minimum(count,vis-rep)
        print("O radius",radius,"all misses within",count.sum(),"outside OVL within: bounds",
              lo.sum(),hi.sum(),"outside OVL beyond: at least",(vis-rep-hi).sum())
    print("Exact + nearest distance one (descriptive only):",
          *(int((paid(a,"single")+paid(a,"miss1")).sum()) for a in ("O","V","L")))
    print("L gains over O also hit by V",int((o+gain+paid("L","gain_single")-rep).sum()))
    near = paid("V","miss1")
    miss = vis-v
    require(((near<=miss)&(loss<=miss)).all(),"miss universe")
    low,high = np.maximum(0,loss+near-miss),np.minimum(loss,near)
    print("lost O singles also within one of a V mark: bounds",low.sum(),high.sum())
    print("source n visible O V loss gain miss1 lower upper P3 regroup P4 noSite indivisible infeasible")
    conflicts = cap("P4_OV","infeasible")
    for i,s in enumerate(ids):
        if vis[i] or conflicts[i]:
            print(s,*(x[i] for x in (size,vis,o,v,loss,gain,near,low,high,p3,re,p4,p3-re,re-p4,conflicts)))
    print("sites loss, group loss, conflicts outside S17-S19",
          *(sum(x[i] for i,s in enumerate(ids) if s not in {"S17","S18","S19"})
            for x in (p3-re,re-p4,conflicts)))
    for stage in ("P4_OV","P5_OV"):
        fields = ("feasible","infeasible","base_O","base_V","single","restore_O","extra_union")
        a,b,c,e,f,g,h = [cap(stage,k).sum() for k in fields]
        require(a+b==822 and e+g+h==f,"joint support")
        print(stage,"feasible conflicts O V union upper beyond",a,b,c,e,e+g,f,h)
    empty = vector("cost_floor","windows","empty_marks")
    require((paid("O","normal")>=empty).all(),"empty")
    print("normal in empty windows",empty.sum(),"/",paid("O","normal").sum())
    print("P4 O min normal solution: normal / repeat / new",
          cap("P4_O","normal").sum(),cap("P4_O","normal_solution_repeat").sum(),
          25*size.sum()-cap("P4_O","normal").sum()-cap("P4_O","normal_solution_repeat").sum())


if __name__=="__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python3 -IB audit.py /path/to/vlm_rel4_results_v1.zip")
    audit(load(Path(sys.argv[1])))
