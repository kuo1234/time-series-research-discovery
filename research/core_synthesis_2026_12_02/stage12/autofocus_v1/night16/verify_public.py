"""NIGHT16.1 offline audit. Python standard library only."""
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
from collections import defaultdict

ARMS = "M2 J14 R_FLOOR R15 R_IN R_OUT R_TAPER R_ALL L8 L30 L60 R16 R_NOF R_SHIFT R_PICK R_PICK16 R_SAFE16".split()
V = "VUS-PR"
FIELDS = (V,"AP","Standard-F1")


def check(ok,message):
    if not ok:
        raise ValueError(message)


def close(x,y):
    check(abs(float(x)-float(y))<1e-10,"numeric disagreement")


def read(root,name):
    with (root/(name+".csv")).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def index(rows,*fields):
    out = {}
    for r in rows:
        key = tuple(r[f] for f in fields)
        check(key not in out,"duplicate "+str(key))
        out[key] = r
    return out


def inventory(root):
    files = {}
    for line in (root/"SHA256SUMS").read_text(encoding="utf8").splitlines():
        h,name = line.split("  ",1)
        path = root/name
        check(name not in files and path.resolve().is_relative_to(root.resolve()) and
              not path.is_symlink() and hashlib.sha256(path.read_bytes()).hexdigest()==h,name)
        files[name] = h
    meta = json.loads((root/"manifest.json").read_bytes())
    check(meta["exposed"] is True and meta["public_files"]==sorted(set(files)-{"manifest.json"}),"manifest")
    check({p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}==
          set(files)|{"SHA256SUMS"},"inventory")
    check(files["freeze_public.json"]=="0b47e72a353970a33786b89207a51b5fb1613dafc584cb8d8e793415fb554d3d"
          and files["precommit.json"]=="83f3e73c446a4087e430bfd47096328a5e6be28c70d5f37809cf5c2c3f9ee2df","S0")
    for p in root.glob("*.csv"):
        with p.open(encoding="utf-8-sig",newline="") as f:
            c = csv.DictReader(f)
            check(set("version panel arm reference policy mode n missing status".split())<=set(c.fieldnames),p.name)
            check(all(None not in r and None not in r.values() for r in c),p.name)


def rank(root):
    tables = {}
    for name in ("ranking","official_metrics","preflight"):
        rows = index(read(root,name),"arm")
        check(set(rows)=={(a,) for a in ARMS} and all(int(r["n"])==350 and int(r["missing"])==0
              for r in rows.values()),name)
        tables[name] = {a:r for (a,),r in rows.items()}
    values = defaultdict(list)
    for r in read(root,"rank_values"):
        check(int(r["n"])==1 and 0<=float(r["value"])<=1,"scalar")
        values[r["arm"],r["metric"]].append(float(r["value"]))
    check(len(values)==51,"metric roster")
    means = tables["ranking"]
    for a in ARMS:
        p = tables["preflight"][a]
        check(int(p["reuse"])+int(p["fresh"])==350==int(p["opt_reuse"])+int(p["opt_new"])
              and int(p["opt_missing"])==0 and 0<=int(p["opt_shared"])<=int(p["opt_reuse"])
              and all(0<=float(p[k])<=1e-9 for k in ("opt_error","ap_error","f1_error","check")),a)
        for f in FIELDS:
            v = values[a,f]
            check(len(v)==350,a)
            close(math.fsum(v)/350,means[a][f])
            close(means[a][f],tables["official_metrics"][a][f])
        close(means[a]["AP"],tables["official_metrics"][a]["AUC-PR"])
    close(means["J14"][V],.6948496263364365)
    close(means["M2"][V],.6775200208320329)
    check(abs(float(means["R_FLOOR"][V])-.695833364)<1e-9,"floor")
    fields = ("arm","reference","metric")
    ci = index(read(root,"source_ci"),*fields)
    grouped = defaultdict(dict)
    for key,r in index(read(root,"rank_sources"),*fields,"group").items():
        grouped[key[:-1]][key[-1]] = r
    check(ci.keys()==grouped.keys(),"source tests")
    omissions = index(read(root,"leave_out"),*fields)
    tails = index(read(root,"tail"),*fields)
    for key,r in ci.items():
        a,b,f = key
        g = grouped[key]
        check(set(g)=={f"S{i:02}" for i in range(1,24)} and sum(int(t["n"]) for t in g.values())==350,"23 sources")
        total = math.fsum(float(t["sum"]) for t in g.values())
        close(total/350,r["delta"])
        close(math.fsum(float(t["mean"]) for t in g.values())/23,r["equal"])
        if a in means and (b=="absolute" or b in means):
            close(float(means[a][f])-(0 if b=="absolute" else float(means[b][f])),r["delta"])
        for t in g.values():
            close(float(t["sum"])/int(t["n"]),t["mean"])
            close((total-float(t["sum"]))/(350-int(t["n"])),t["omit"])
        for i,v in enumerate(sorted(float(t["omit"]) for t in g.values()),1):
            close(v,omissions[key]["omit_"+str(i)])
        close(math.fsum(float(tails[key]["worst_"+str(i)]) for i in range(1,11))/10,r["worst10"])
        check(sum(int(r[k]) for k in ("wins","ties","losses"))==350 and float(r["lo"])<=float(r["hi"]),"pair")
    pairs = index(read(root,"paired"),*fields)
    check(set(pairs)=={k for k,r in ci.items() if r["family"]!="explore"},"families")
    for family,n in (("primary",3),("rank7",7),("route13",13)):
        tests = sorted([k for k in pairs if ci[k]["family"]==family],key=lambda k:float(ci[k]["p"]))
        check(len(tests)==n,family)
        p = 0.
        for i,k in enumerate(tests):
            p = min(1,max(p,(n-i)*float(ci[k]["p"])))
            close(p,ci[k]["holm"])
            for f in ("p","holm","delta","lo","hi"):
                close(pairs[k][f],ci[k][f])
    for row in read(root,"turnover"):
        for tag in ("in","out"):
            check(int(row["enter"])==int(row["leave"])==sum(int(row[tag+"_zone"+str(i)]) for i in range(6))
                  ==sum(int(row[tag+"_"+t]) for t in ("background","gap","edge","core","short")),"turnover")
    ceilings = index(read(root,"oracle"),"arm","policy")
    check(len(ceilings)==9 and int(ceilings["old","cover_peak"]["fallback"])==14,"oracle")
    for lib in ("old","new","union"):
        for policy in ("free","cover","cover_peak"):
            row = ceilings[lib,policy]
            check(sum(int(row[a]) for a in ARMS if row.get(a,"NA")!="NA")==350,"choices")
    target = means["R16"]
    return float(target[V])>=.7 and all(float(target[V])>float(means[a][V]) and
        all(float(target[f])>=float(means[a][f]) for f in FIELDS[1:]) for a in ("J14","R_FLOOR"))


def science(root):
    passed = rank(root)
    status = {k:r["status"] for (k,),r in index(read(root,"status"),"test").items()}
    check(status["R16"]==("PASS" if passed else "FAIL"),"R16 decision")
    check(status["CONF"]==status["REL1"]=="NOT_RUN","unseen evidence")
    for r in read(root,"bc_gate"):
        if r["test"] in ("B16","C16"):
            check(status[r["test"]]==r["status"],"B/C decision")
    gates = [r for r in read(root,"alarm_gate") if r["arm"]=="R16" and r["policy"] in ("0.1","points")]
    check(len(gates)==4 and status["R16_alarm"]==("PASS" if all(int(r["alarm_pass"]) for r in gates)
          else "FAIL"),"alarm decision")
    main = {(r["arm"],r["metric"]):r for r in read(root,"paired") if r["family"]=="primary"}
    check(set(main)=={("R16",V),("B16","single"),("CTX_C16","repeat_global")},"primary roster")
    bc = [r for r in read(root,"bc_paired") if r["primary"]=="1"]
    check(len(bc)==2,"B/C primary")
    for r in bc:
        for field in ("total","delta","lo","hi","equal","wins","losses","p","trim"):
            close(r[field],main[r["arm"],r["metric"]][field])
    for name in ("outside","marks"):
        by_arm = {r["arm"]:r for r in read(root,name) if r["panel"]=="U350" and r["policy"]=="K5"}
        for (a,f),r in main.items():
            if f in by_arm["CTX"]:
                close(int(by_arm[a][f])-int(by_arm["CTX"][f]),r["total"])
    for lane in ("alarm","review","gpu"):
        sys.path.insert(0,str(root/"code"/"night16"/lane))
        module = __import__("verify_"+lane)
        result = module.verify(root)
        check(result is not False,lane)
        if lane=="gpu":
            check(status["G16"]==result,"G16 decision")
    group = {(r["panel"],r["arm"]):r for r in read(root,"gpu_controls")
             if r["kind"]=="single" and r["policy"]=="fixed" and r["group"]=="all"}
    plateaus = index(read(root,"gpu_plateau"),"panel","arm")
    check(len(plateaus)==12,"plateau roster")
    for key,r in plateaus.items():
        check(sum(int(r[f]) for f in ("exact","tie_lost","lower","outside"))==int(r["n"])
              and r["exact"]==group[key]["exact"] and r["n"]==group[key]["n"],"plateau accounting")


if __name__=="__main__":
    root = Path(__file__).resolve().parent
    inventory(root)
    science(root)
    print("PASS NIGHT16.1 | 17 x 350 | 23 sources | Holm 3/7/13")
