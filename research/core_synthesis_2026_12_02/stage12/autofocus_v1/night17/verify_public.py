"""Offline standard-library check. For bootstrap quantiles also rerun code/stats17.py."""
import csv,hashlib,json,math,sys
from collections import defaultdict
from pathlib import Path

N=dict(U350=350,New472=472,Full822=822,All870=870,Tuning48=48,New248=248,
       New472_Stock=10,New472_UCR=152,New472_WSD=86,New472_YAHOO=224)
PARTS=dict(Full822=("U350","New472"),All870=("Full822","Tuning48"),
           New472=("New248","New472_YAHOO"),New248=("New472_Stock","New472_UCR","New472_WSD"))
F1=dict(author=("edges","empty","missed"),one=("tp11","fp11","fn11"),point=("tp_points","normal","fn_points"))
ROOT=Path(__file__).resolve().parent


def check(ok,why):
    if not ok:
        raise ValueError(why)


def near(a,b):
    check(math.isfinite(float(a)) and abs(float(a)-float(b))<=1e-10,"numeric mismatch")


def rows(name):
    with (ROOT/(name+".csv")).open(encoding="utf8",newline="") as stream:
        reader=csv.DictReader(stream)
        check(len(set(reader.fieldnames))==len(reader.fieldnames),name)
        for r in reader:
            check(None not in r and None not in r.values(),name)
            yield r


def index(name,fields,count):
    out={}
    for r in rows(name):
        k=tuple(r[f] for f in fields.split())
        check(k not in out and int(r["n"])==N[k[0]],name)
        check(name=="capacity" or (r["status"]=="OK" and r["missing"]=="0"),name)
        out[k]=r
    check(len(out)==count,name)
    return out


def additive(table,fields,weighted=False):
    for (p,*k),r in table.items():
        if p not in PARTS:
            continue
        for f in fields.split():
            if weighted:
                near(r[f],math.fsum(float(table[q,*k][f])*N[q] for q in PARTS[p])/N[p])
            else:
                near(r[f],sum(int(table[q,*k][f]) for q in PARTS[p]))


def location():
    data=index("outside","panel arm policy",210)
    additive(data,"windows paid normal new repeat_global single short2 long visible_single shared_windows shared_exact")
    for (p,a,k),r in data.items():
        base=data[p,"CTX",k]
        check(int(r["paid"])==5*int(r["windows"])==int(base["paid"])==
              sum(int(r[f]) for f in ("normal","new","repeat_global")),"payment")
        for f in ("single","short2","long"):
            check(int(r[f])-int(base[f])==int(r["gain_"+f])-int(r["lost_"+f]),"turnover")
        if a.startswith("C17"):
            check(r["lost_long"]=="0" and r["visible_single"]==base["visible_single"],"C17")
    for k,r in index("swap","panel policy",30).items():
        prev=N[k[0]]
        for g in ("geometry","keep_long","keep_all","keep_all_from_normal"):
            v,b,c=[int(r[g+"_"+t]) for t in ("possible","visual","chosen")]
            check(prev>=v>=b>=c>=0,"swap")
            prev=v
    check(data["Full822","CTX","K5"]["single"]=="671","CTX regression")
    index("dense","panel arm policy definition",420)
    return data


def alarms():
    data=index("alarm","panel mode policy arm reference",3000)
    additive(data,"points boxes empty normal edges tp11")
    source=defaultdict(dict)
    for r in rows("f1_source"):
        k=tuple(r[f] for f in ("panel","mode","policy","arm","reference"))
        check(k in data and r["group"] not in source[k],"source")
        source[k][r["group"]]=r
        for t,fields in F1.items():
            a,b,c=[int(r[f]) for f in fields]
            near(r[t],2*a/(2*a+b+c) if a else 0.)
    for k,r in data.items():
        p,mode,b,a,ref=k
        group=list(source[k].values())
        check(len(group)==int(r["sources"]) and sum(int(g["n"]) for g in group)==N[p],"F1 coverage")
        for t,fields in F1.items():
            near(r[t+"_macro"],math.fsum(float(g[t]) for g in group)/len(group))
            for f in fields:
                check(sum(int(g[f]) for g in group)==int(r[f]),"source sums")
        if b in ("points","boxes_points"):
            base=data[p,mode,"0.1","M2","M2"]
            check(r["points"]==base["points"] and (b=="points" or r["boxes"]==base["boxes"]),"budget")
        check(sum(int(r["mix"+str(i)]) for i in range(6))==N[p],"mix weights")
    return data


def native():
    data=index("ranking","panel arm",240)
    additive(data,"VUS-PR AP Standard-F1",True)
    pre=index("preflight","panel arm",240)
    check(pre.keys()==data.keys(),"native roster")
    for (p,a),r in pre.items():
        check(sum(int(r[f]) for f in ("legacy","hits","native_new"))==N[p] and float(r["max_error"])<=1e-9,"native")
        check(int(data[p,a]["reach70"])==int(float(data[p,a]["VUS-PR"])>=.7),"threshold")
    near(data["Full822","J14"]["VUS-PR"],.6660054747101887+.0011278518363502027)
    seen=set()
    for r in rows("uncached"):
        k=r["arm"],r["metric"]
        check(k not in seen and r["n"]=="18" and r["failures"]=="0" and float(r["max_error"])<=1e-9,"repeat")
        seen.add(k)
    check(len(seen)==24*13,"repeat coverage")
    return data


def limits():
    cap=index("capacity","panel arm mode policy",180)
    for (p,*_),r in cap.items():
        check(sum(int(r[f]) for f in ("OPTIMAL","INFEASIBLE","TIME_LIMIT","UNRESOLVED","NO_SERVICE"))==N[p],"solver")
        if int(r["OPTIMAL"]):
            check(int(r["exact_optimal"])<=int(r["bound_optimal"])<=int(r["gap_max"])<=int(r["visible_max"]),"capacity")
    table=index("oracle","panel mode arm policy",400)
    index("oracle_check","panel mode arm policy",400)
    levels=["free","contact","smooth","raw","coverage"]
    for (p,b,a,l),r in table.items():
        check(sum(int(v) for f,v in r.items() if f.startswith("wins_"))==N[p],"oracle winners")
        for f in ("score","eligible"):
            val=float(r[f])
            check(float(table[p,"fixed",a,l][f])+1e-12>=val,"oracle budget")
            check(float(table[p,b,a,levels[max(0,levels.index(l)-1)]][f])+1e-12>=val,"oracle level")
            if a!="extended":
                check(float(table[p,b,"extended",l][f])+1e-12>=float(table[p,b,"union",l][f])>=val-1e-12,"pool")
    for (p,a,mode,b),r in index("turnover","panel arm mode policy",960).items():
        if a=="A17":
            for t in ("raw","smooth","contact"):
                check(int(r[t+"_guard"])==N[p] and int(r[t+"_lost_long"])==0,"guard")


def clusters(rank,alarm,loc):
    results=json.loads((ROOT/"cluster_check.json").read_bytes())
    groups=defaultdict(dict)
    for r in rows("cluster"):
        d=groups[r["comparison"]]
        i=int(r["group"])
        check(i not in d and int(r["n"])>0,"cluster")
        d[i]=int(r["n"]),float(r["total"])
    check(groups.keys()==results.keys(),"cluster inventory")
    seen=set()
    for r in rows("paired"):
        key=r["comparison"]
        check(key not in seen,"duplicate comparison")
        seen.add(key)
        d=groups[key]
        record=results[key]
        check(set(d)==set(range(record["sources"])),"source order")
        n=sum(v[0] for v in d.values())
        check(n==record["units"]==int(r["n"]),"paired units")
        near(math.fsum(v[1] for v in d.values())/n,record["estimate"])
        for f in ("estimate","equal","lo","hi","p","holm3"):
            if f in record:
                near(r[f],record[f])
    check(seen==groups.keys(),"paired coverage")
    prev=0
    for i,k in enumerate(sorted(("R17","A17","C17"),key=lambda a:results[a]["p"])):
        r=results[k]
        check(r["sources"]==23 and r["units"]==(23 if k=="A17" else 822),"primary")
        prev=max(prev,min(1,(3-i)*r["p"]))
        near(prev,r["holm3"])
    p="Full822"
    near(results["R17"]["estimate"],float(rank[p,"R17"]["VUS-PR"])-float(rank[p,"J14"]["VUS-PR"]))
    near(results["A17"]["estimate"],float(alarm[p,"Bi","points","A17","M2"]["author_macro"])-
         float(alarm[p,"Bi","points","M2","M2"]["author_macro"]))
    near(results["C17"]["estimate"],(int(loc[p,"C17","K5"]["single"])-int(loc[p,"CTX","K5"]["single"]))/822)


def inventory():
    files=set()
    for p in ROOT.rglob("*"):
        check(not p.is_symlink(),"symlink")
        if p.is_file():
            files.add(p.relative_to(ROOT).as_posix())
    files.remove("SHA256SUMS")
    for line in (ROOT/"SHA256SUMS").read_text().splitlines():
        h,n=line.split("  ",1)
        n=n.removeprefix("./")
        check(n in files and hashlib.sha256((ROOT/n).read_bytes()).hexdigest()==h,"inventory")
        files.remove(n)
    check(not files,"missing checksum")


if __name__=="__main__":
    inventory()
    clusters(native(),alarms(),location())
    limits()
    print("NIGHT17: 20880 method-files; source F1, payments, cluster estimates, Holm, guards and ceilings verified")
