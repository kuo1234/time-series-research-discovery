"""Recompute counts, weighted panel identities, source F1 and paired totals."""
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

ARMS = "M2 J14 R_FLOOR R15 R_IN R_OUT R_TAPER R_ALL L8 L30 L60 R16 R_NOF R_SHIFT R_PICK R_PICK16 R_SAFE16".split()
N = dict(U350=350, New472=472, Full822=822, Tuning48=48, All870=870, New248=248,
         New472_Stock=10, New472_UCR=152, New472_WSD=86, New472_YAHOO=224)
PARTS = dict(Full822=("U350","New472"), All870=("Full822","Tuning48"),
             New472=("New248","New472_YAHOO"), New248=("New472_Stock","New472_UCR","New472_WSD"))
METRICS = ("VUS-PR","AP","Standard-F1")
F1 = dict(author=("edges","empty","missed"),one=("tp11","fp11","fn11"),point=("tp_points","normal","fn_points"))


def check(ok,why):
    if not ok:
        raise ValueError(why)


def near(x,y):
    check(math.isclose(float(x),float(y),rel_tol=1e-12,abs_tol=1e-11),"numeric mismatch")


def read(root,name):
    with (root/(name+".csv")).open(encoding="utf8",newline="") as f:
        reader = csv.DictReader(f)
        check(len(reader.fieldnames)==len(set(reader.fieldnames)),name)
        for r in reader:
            check(None not in r and all(r.values()) and r["missing"]=="0" and
                  r["version"]=="16.1-870" and r["panel"] in N,name)
            check(r["status"]=="OK" or name=="paired" and r["status"]=="INSUFFICIENT",name)
            yield r


def keyed(root,name,fields):
    out = {}
    for r in read(root,name):
        k = tuple(r[f] for f in fields.split())
        check(k not in out and int(r["n"])==N[r["panel"]],name)
        out[k] = r
    return out


def additive(rows,fields,weighted=False):
    for (panel,*tail),r in rows.items():
        if panel not in PARTS:
            continue
        for f in fields:
            def value(p):
                return float(rows[p,*tail][f])*(N[p] if weighted else 1)
            near(value(panel),math.fsum(value(p) for p in PARTS[panel]))


def ranking(root):
    scores = keyed(root,"ranking","panel arm")
    costs = keyed(root,"preflight","panel arm")
    check(set(scores)==set(costs)=={(p,a) for p in N for a in ARMS},"roster")
    for (p,a),r in scores.items():
        check(r["mode"]=="NONE" and r["reach70"]==str(int(float(r["VUS-PR"])>=.7)),"threshold")
        near(r["AP"],r["AUC-PR"])
        c = costs[p,a]
        for kind in ("prediction","native","opt"):
            check(int(c[kind+"_reuse"])+int(c[kind+"_new"])==N[p],"coverage")
        check(c["native_missing"]==c["opt_missing"]=="0" and 0<=float(c["max_error"])<=1e-9,"native")
    additive(scores,METRICS,True)
    additive(costs,["prediction_reuse","native_new","opt_new","opt_shared"])
    for p,v in zip(("U350","Full822","All870"),(.677520,.639282,.640511)):
        check(abs(float(scores[p,"M2"]["VUS-PR"])-v)<.00000051,"historical M2")
    values = {}
    for r in read(root,"rank_values"):
        x = float(r["value"])
        check(0<=x<=1 and r["n"]=="1","scalar")
        values.setdefault((r["panel"],r["arm"],r["metric"]),[]).append(x)
    for p in ("U350","New472","Tuning48"):
        for a in ARMS:
            for f in METRICS:
                v = values.pop((p,a,f))
                check(len(v)==N[p],"scalar count")
                near(math.fsum(v)/len(v),scores[p,a][f])
    check(not values,"extra scalars")
    return scores


def f1(r,fields):
    t,b,c = (int(r[k]) for k in fields)
    check(min(t,b,c)>=0,"negative counts")
    return 2*t/(2*t+b+c) if t else 0.


def alarms(root):
    key = "panel mode policy arm reference"
    rows = keyed(root,"alarm",key)
    groups = {}
    for r in read(root,"f1_source"):
        k = tuple(r[f] for f in key.split())
        g = groups.setdefault(k,{})
        check(k in rows and r["group"] not in g and int(r["n"])>0,"source")
        g[r["group"]] = r
    check(len(rows)==len(groups)==len(N)*190,"alarm rows")
    for k,r in rows.items():
        p,m,b,a,ref = k
        g = groups[k].values()
        check(len(g)==int(r["sources"]) and sum(int(i["n"]) for i in g)==N[p],"sources")
        for kind,fields in F1.items():
            for f in fields:
                near(sum(int(i[f]) for i in g),r[f])
            for i in g:
                near(i[kind],f1(i,fields))
            near(r[kind+"_macro"],math.fsum(float(i[kind]) for i in g)/len(g))
            near(r[kind+"_micro"],f1(r,fields))
        base = rows[p,m,b,ref,"M2"]
        for t in ("short","long","single","peak_long","peak_single","peak_short"):
            near(int(r[t])-int(base[t]),int(r["gain_"+t])-int(r["lost_"+t]))
        if b in ("points","boxes_points"):
            for f in (("points","boxes") if b=="boxes_points" else ("points",)):
                near(r[f],rows[p,m,"0.1","M2","M2"][f])
    additive(rows,"points normal boxes empty events single short long peak_single peak_long d0_centers".split())
    base = rows["U350","Bi","0.1","M2","M2"]
    check([int(base[f]) for f in "points normal boxes empty events single short long d0_centers".split()]
          ==[1908840,1488905,1902,960,16308,1312,1907,1101,5551],"U350 regression")
    near(rows["All870","Bi","0.1","M2","M2"]["d0_centers"],12367)
    return rows


def outside(root):
    rows = keyed(root,"outside","panel policy arm")
    check(len(rows)==len(N)*12,"review rows")
    for (p,k,a),r in rows.items():
        ref = rows[p,k,"CTX"]
        near(r["paid"],ref["paid"])
        near(r["paid"],5*int(r["windows"]))
        near(r["paid"],sum(int(r[f]) for f in ("normal","new","repeat_global")))
        check(0<=int(r["unserved"])<=int(r["partial"])<=N[p] and
              0<=int(r["shared_exact"])<=int(r["shared_windows"])<=int(r["windows"]),"window counts")
        for label in ("","visible_"):
            for t in ("short","single","long"):
                near(int(r[label+t])-int(ref[label+t]),int(r[label+"gain_"+t])-int(r[label+"lost_"+t]))
        check(int(r["single"])<=int(r["visible_single"]),"visibility")
    additive(rows,"paid normal new repeat_global windows visible_single single shared_exact shared_windows".split())
    for k,v in zip(("K1","K3","K5"),(52,168,268)):
        near(rows["U350",k,"CTX"]["single"],v)
    return rows


def verify(root):
    scores,alert,review = ranking(root),alarms(root),outside(root)
    seen = set()
    for r in read(root,"paired"):
        p,m,b,a,ref,f = (r[k] for k in "panel mode policy arm reference metric".split())
        key = p,m,b,a,ref,f
        check(key not in seen,"duplicate contrast")
        seen.add(key)
        n = N[p]
        if b=="native":
            delta = float(scores[p,a][f])-(0 if ref=="absolute" else float(scores[p,ref][f]))
        elif b.startswith("K"):
            delta = (int(review[p,b,a][f])-int(review[p,b,ref][f]))/n
        else:
            n = int(alert[p,m,b,a,"M2"]["sources"])
            delta = float(alert[p,m,b,a,"M2"][f])-float(alert[p,m,b,ref,"M2"][f])
        near(n,r["n"])
        near(delta,r["delta"])
        check((int(r["sources"])<2)==(r["status"]=="INSUFFICIENT"),"cluster count")
        if r["status"]=="OK":
            check(float(r["lo"])<=float(r["hi"]) and 0<float(r["p"])<=1,"interval")
    check(len(seen)==len(N)*(65*3+320+45),"paired coverage")


def decisions(root):
    with (root/"status.csv").open(encoding="utf8",newline="") as stream:
        status = {}
        for r in csv.DictReader(stream):
            check(r["test"] not in status,"duplicate decision")
            status[r["test"]] = r["status"]
    check(status==dict(coverage="PASS",U350_70="FAIL",Full822_70="FAIL",All870_70="FAIL",
                       R16="FAIL",protection="FAIL",B16="FAIL",C16="FAIL",sensitivity="EXPLORE",
                       tuning="EXPLORE",CONF="NOT_RUN"),"decision roster")
    scores = keyed(root,"ranking","panel arm")
    for p in ("U350","Full822","All870"):
        check(all(float(scores[p,a]["VUS-PR"])<.70 for a in ARMS),"threshold decision")
    check(all(float(scores["Full822","R16"][f])<float(scores["Full822","J14"][f])
              for f in METRICS),"R16 decision")
    review = keyed(root,"outside","panel policy arm")
    base = review["Full822","K5","CTX"]
    for a in ("B16","CTX_C16"):
        r = review["Full822","K5",a]
        check(int(r["single"])<int(base["single"]) and int(r["normal"])>int(base["normal"]),"review decision")
    alert = keyed(root,"alarm","panel mode policy arm reference")
    for m in ("Bi","CAP240"):
        check(int(alert["Full822",m,"points","R16","M2"]["lost_long"])>0,"protection decision")


if __name__=="__main__":
    root = Path(sys.argv[1]) if len(sys.argv)==2 else Path.cwd()
    if len(sys.argv)==1:
        manifest = json.loads((root/"manifest.json").read_bytes())
        check(manifest["exposed"] is True and manifest["native"]==14790,"manifest")
        freeze = (root/"freeze_public.json").read_bytes()
        check(hashlib.sha256(freeze).hexdigest()=="f2af3e293158459545a621fcc63b3bf7d523155568dd75fdcd5993136a99d716","freeze")
        for name,h in json.loads(freeze)["scorer"].items():
            matches = [p for p in (root/"code").rglob(name) if hashlib.sha256(p.read_bytes()).hexdigest()==h]
            check(len(matches)==1,name)
        files = {f.relative_to(root).as_posix() for f in root.rglob("*") if f.is_file()}
        check(files==set(manifest["public_files"])|{"SHA256SUMS","manifest.json"},"inventory")
        files.remove("SHA256SUMS")
        for line in (root/"SHA256SUMS").read_text().splitlines():
            h,name = line.split("  ",1)
            files.remove(name)
            check(hashlib.sha256((root/name).read_bytes()).hexdigest()==h,"checksum")
        check(not files,"missing checksums")
        decisions(root)
    verify(root)
    print("ALL870: 14,790 native rows; panel sums, source F1, matched costs and paired differences verified")
