"""Independent public ledger checks. Python 3.10+. No execution of archive code."""
from collections import defaultdict
import csv
import hashlib
import io
from math import fsum, isclose
import sys
from zipfile import ZipFile
from pathlib import Path

PINS = ("ddfac899d2d28edc72054636195ad498ad222c74efd0c549954893ade0f1bb46",
        "e9284ad5465b8da66cc107493559d7b5eed84bd57995b881cc4fa41b442a8b1c")
METRICS = ("VUS-PR","AP","Standard-F1")
N = dict(U350=350,New472=472,Full822=822,Tuning48=48,All870=870,New248=248,
         New472_Stock=10,New472_UCR=152,New472_WSD=86,New472_YAHOO=224)
PART = {"Full822":["U350","New472"],"All870":["Full822","Tuning48"],
        "New472":["New248","New472_YAHOO"],"New248":["New472_Stock","New472_UCR","New472_WSD"]}


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def same(a, b, key):
    check(isclose(float(a),float(b),rel_tol=0,abs_tol=2e-10),(key,a,b))


def sha(b):
    return hashlib.sha256(b).hexdigest()


class Public:
    def __init__(self,path,pin):
        blob = Path(path).read_bytes()
        check(sha(blob)==pin and Path(str(path)+".sha256").read_text().split()[0]==pin,"outer pin")
        with ZipFile(io.BytesIO(blob)) as z:
            names = z.namelist()
            check(len(names)==len(set(names)) and z.testzip() is None,"CRC")
            prefix, = {n.split("/",1)[0] for n in names}
            self.data = {n[len(prefix)+1:]:z.read(n) for n in names if not n.endswith("/")}
        sums = self.data.pop("SHA256SUMS").decode().splitlines()
        expected = {name.removeprefix("./"):h for h,name in (s.split(None,1) for s in sums)}
        check(len(sums)==len(expected) and expected=={n:sha(b) for n,b in self.data.items()},"manifest")
        print(prefix,"verified members",len(expected))

    def rows(self, name):
        return list(csv.DictReader(io.StringIO(self.data[name+".csv"].decode("utf-8-sig"))))


def idx(rows,fields):
    d = {tuple(t[f] for f in fields.split()):t for t in rows}
    check(len(d)==len(rows),"repeated keys "+fields)
    return d


def f1(r,fields):
    a,b,c = (int(r[k]) for k in fields)
    return 2*a/(2*a+b+c) if a else 0.


def audit(u,a):
    rank = idx(a.rows("ranking"),"panel arm")
    arms = {k for p,k in rank}
    check(len(arms)==17 and len(rank)==170,"ranking")
    old = idx(u.rows("ranking"),"arm")
    for (p,k),row in rank.items():
        check(int(row["n"])==N[p] and row["missing"]=="0","roster")
        for m in METRICS:
            if p in PART:
                same(row[m],fsum(N[q]*float(rank[q,k][m]) for q in PART[p])/N[p],(p,k,m))
            if p=="U350":
                same(row[m],old[k,][m],k)
    def distributions(z):
        d = defaultdict(list)
        for r in z.rows("rank_values"):
            d[r["panel"],r["arm"],r["metric"]].append(float(r["value"]))
        return d
    prev,values = distributions(u),distributions(a)
    for panel in ("U350","New472","Tuning48"):
        for arm in arms:
            for m in METRICS:
                v = values[panel,arm,m]
                check(len(v)==N[panel] and min(v)>=0 and max(v)<=1,"distribution")
                same(fsum(v)/len(v),rank[panel,arm][m],m)
                if panel=="U350":
                    check(sorted(v)==sorted(prev[panel,arm,m]),"U350 multiset")
    print("Method-file count implied by three separate marginals",sum(map(len,values.values()))//3,
          "U350 shared marginal values",sum(map(len,prev.values())))
    pre = idx(a.rows("preflight"),"panel arm")
    check(rank.keys()==pre.keys(),"preflight")
    for (p,k),r in pre.items():
        check(int(r["native_new"])+int(r["native_reuse"])==N[p]==int(r["opt_new"])+int(r["opt_reuse"])
              and float(r["max_error"])<=1e-9 and int(r["native_missing"])==int(r["opt_missing"])==0,"cache")
    print("All870 reuse/new/opt-new/opt-shared",*[sum(int(pre["All870",k][f]) for k in arms)
          for f in ("native_reuse","native_new","opt_new","opt_shared")])
    alarm = idx(a.rows("alarm"),"panel arm mode policy reference")
    outside = idx(a.rows("outside"),"panel arm policy")
    groups = defaultdict(list)
    formulas = dict(author=("edges","empty","missed"),one=("tp11","fp11","fn11"),
                    point=("tp_points","normal","fn_points"))
    for t in a.rows("f1_source"):
        groups[tuple(t[x] for x in "panel arm mode policy reference".split())].append(t)
        for kind,fields in formulas.items():
            same(t[kind],f1(t,fields),kind)
    check(groups.keys()==alarm.keys() and len(alarm)==1900,"alarm groups")
    for key,r in alarm.items():
        p,k,mode,policy,ref = key
        base = alarm[p,ref,mode,policy,"M2"]
        group = groups[key]
        check(len(group)==int(r["sources"])==len({g["group"] for g in group}) and
              sum(int(g["n"]) for g in group)==N[p],"sources")
        for kind,fields in formulas.items():
            same(fsum(float(g[kind]) for g in group)/len(group),r[kind+"_macro"],key)
            same(f1(r,fields),r[kind+"_micro"],key)
            for f in fields:
                same(sum(int(g[f]) for g in group),r[f],key)
        for pref in ("","peak_"):
            for band in ("single","short2","short","long"):
                col = pref+band
                same(int(r[col])-int(base[col]),int(r["gain_"+col])-int(r["lost_"+col]),key)
        if p in PART:
            for f in "points normal empty boxes truth_single truth_short2 truth_long lost_long lost_peak_long".split():
                same(r[f],sum(int(alarm[(q,)+key[1:]][f]) for q in PART[p]),key)
        if policy in ("points","boxes_points"):
            anchor = alarm[p,"M2",mode,"0.1","M2"]
            same(r["points"],anchor["points"],key)
            if policy=="boxes_points":
                same(r["boxes"],anchor["boxes"],key)
    for (p,k,b),r in outside.items():
        ref = outside[p,"CTX",b]
        same(r["paid"],5*int(r["windows"]),p)
        same(r["paid"],ref["paid"],p)
        same(r["paid"],sum(int(r[f]) for f in ("normal","new","repeat_global")),p)
        check(int(r["shared_exact"])<=int(r["shared_windows"])<=int(r["windows"]),"sharing")
        for pref in ("","visible_"):
            for band in ("single","short2","long"):
                same(int(r[pref+band])-int(ref[pref+band]),
                     int(r[pref+"gain_"+band])-int(r[pref+"lost_"+band]),k)
        if p in PART:
            for col in list(r)[9:]:
                same(r[col],sum(int(outside[q,k,b][col]) for q in PART[p]),col)
    pairs = idx(a.rows("paired"),"panel arm mode policy reference metric")
    check(len(pairs)==5600 and len(outside)==120,"rows")
    for (p,k,mode,b,ref,f),v in pairs.items():
        if mode=="NONE":
            x = float(rank[p,k][f])-(float(rank[p,ref][f]) if ref!="absolute" else 0.)
        elif b.startswith("K"):
            x = (int(outside[p,k,b][f])-int(outside[p,ref,b][f]))/N[p]
        else:
            x = float(alarm[p,k,mode,b,"M2"][f])-float(alarm[p,ref,mode,b,"M2"][f])
        same(v["delta"],x,(p,k,f))
    print("Source F1 components",sum(map(len,groups.values())),"alarms",len(alarm),
          "outside",len(outside),"paired point estimates",len(pairs))
    for p in N:
        best = max(arms,key=lambda k:float(rank[p,k]["VUS-PR"]))
        print(p,"best",best,rank[p,best]["VUS-PR"])
    def vs(p,k,ref):
        return N[p]*(float(rank[p,k]["VUS-PR"])-float(rank[p,ref]["VUS-PR"]))
    for k,ref in (("J14","M2"),("R16","J14"),("R_TAPER","J14")):
        print(k,"vs",ref,"New472 weighted delta sum",
              *[(p,round(vs("New472_"+p,k,ref),6)) for p in ("Stock","UCR","WSD","YAHOO")],
              "total",round(vs("New472",k,ref),6))
    for p in ("U350","New472","Full822"):
        print(p,"deficit to .70 from J14",.7*N[p]-N[p]*float(rank[p,"J14"]["VUS-PR"]))
    print("Full822 if U350=.70 and New472 stays J14",(.70*350+472*float(rank["New472","J14"]["VUS-PR"]))/822)
    print("New472 needed if U350 held at J14",(.70*822-350*float(rank["U350","J14"]["VUS-PR"]))/472)
    for p in ("Full822","New472","New472_Stock","New472_UCR","New472_WSD","New472_YAHOO"):
        r = alarm[p,"M2","Bi","0.1","M2"]
        print(p,"truth 1/2-60/long",r["truth_single"],r["truth_short2"],r["truth_long"],
              "K5 exact CTX/B16/CTX_C16",*[outside[p,k,"K5"]["single"] for k in ("CTX","B16","CTX_C16")])


if __name__=="__main__":
    if len(sys.argv)!=3:
        raise SystemExit("check16.py night16_results_v1.zip night16_all870_results_v1.zip")
    audit(*(Public(path,pin) for path,pin in zip(sys.argv[1:],PINS)))
