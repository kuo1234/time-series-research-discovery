"""Independent public checks. Standard library only; no access to private cases."""
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

PANELS = {"smoke":1,"dev":8,"holdout":20}
REFS = ("zero","wrong_offset","redraw")
ARMS = ("G16",*REFS,"phase_mean","L8","L12")
KINDS = ("single","pair","mixed","clean","drift","repeat")
POLICIES = ("fixed","trim","two1","two3","refuse","prefix")
CELLS = ("cell60_-1","cell60_1","cell83_-1","cell83_1")
FIELDS = ("n sent marks visible exact within1 within2 both long_visible coverage long_peak "
          "width flat saturated move window_move gain loss lost_visible lost_peak lost_coverage").split()
PINS = {}

def check(ok,msg):
    if not ok:
        raise ValueError(msg)

def rows(root,name,keys):
    result = {}
    with (root/f"gpu_{name}.csv").open(encoding="ascii",newline="") as stream:
        for r in csv.DictReader(stream):
            key = tuple(r[k] for k in keys.split())
            check(key not in result and None not in r and None not in r.values(),"duplicate or malformed row")
            check(r["version"]=="16.1" and r["mode"]=="synthetic" and r["missing"]=="0"
                  and r["panel"] in PANELS and int(r["n"])>0,"metadata")
            check(r["status"] in (("PASS","FAIL") if name=="paired" and key[0]=="holdout"
                                  else ("EXPLORE",)),"status")
            result[key] = r
    return result

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def costs(root,lock,done):
    c = rows(root,"cost","panel policy")
    check(len(c)==8,"cost count")
    last = ""
    for panel,n in PANELS.items():
        data = done if panel=="holdout" else lock
        if panel!="dev":
            startup = data["startup"]
            s = c[panel,"startup"]
            check(s["arm"]=="geometry" and int(s["n"])==120 and startup["renders"]==int(s["renders"])==244
                  and startup["cross"]==64 and startup["max_columns"]==2 and s["images"]==s["calls"]=="0","geometry")
            check(last<startup["start"]<startup["end"],"startup order")
            for k in ("start","end","cpu","wall","peak"):
                check(str(startup[k])==s[k],"startup receipt")
            last = startup["end"]
        pins = set()
        for direction,x in zip(("forward","reverse"),data[panel]["costs"],strict=True):
            r = c[panel,direction]
            check(r["arm"]=="G16+redraw" and int(r["n"])==24*n and int(r["calls"])==1152*n
                  and int(r["images"])==int(r["renders"])==9216*n and int(r["reused_images"])==0
                  and int(r["views_per_case"])==int(r["redraw_per_case"])==192,"image ledger")
            check(last<=r["start"]<r["end"] and x["direction"]==direction,"sequence")
            for k in ("start","end","pin","cpu","wall","peak","calls"):
                check(str(x[k])==r[k],"cost receipt")
            pins.add(x["pin"])
            last = r["end"]
        check(len(pins)==1,"reverse")
        if panel=="dev":
            check(last<=lock["utc"]<lock["locked"],"premature lock")
            last = lock["locked"]
    check(last<=done["utc"],"completion")

def controls(root,lock,done):
    c = rows(root,"controls","panel policy kind group arm")
    for (panel,policy,kind,group,arm),v in c.items():
        check(arm in ARMS and kind in KINDS and policy in POLICIES and v["reference"]=="G16","roster")
        for f in FIELDS:
            v[f] = int(v[f])
            check(0<=v[f]<=v["n"]*{"width":2877,"coverage":61,"marks":2}.get(f,1),"bound "+f)
        n = v["n"]
        check(float(v["threshold"])==lock["dev"]["thresholds"][arm] and 0<=float(v["strength"])<=n,"strength")
        check(float(v["rate"])==v["sent"]/n and float(v["move_rate"])==v["move"]/n,"rates")
        check(v["marks"]==v["sent"]*(2 if policy.startswith("two") else 1),"payment")
        check(v["both"]<=v["exact"]<=v["visible"]<=v["sent"] and
              v["exact"]<=v["within1"]<=v["within2"]<=v["sent"] and
              v["long_peak"]<=v["long_visible"]<=v["sent"] and
              v["long_visible"]<=v["coverage"]<=61*v["long_visible"],"events")
        check(kind=="mixed" or not v["coverage"],"long assignment")
        check(kind in ("single","mixed","pair") or not (v["within2"]+v["visible"]),"negative")
        check((kind=="pair" and policy.startswith("two")) or not v["both"],"pair assignment")
        if policy=="two3" and group=="gap2":
            check(v["both"]==0,"spacing")
        if policy not in ("refuse","prefix"):
            check(v["sent"]==n,"fixed quota")
        elif policy=="prefix":
            check(int(c[panel,"refuse",kind,group,"G16"]["sent"])==v["sent"],"prefix")
    for (panel,policy,kind,group,arm),v in c.items():
        base = c[panel,policy,kind,group,"G16"]
        check(v["n"]==base["n"] and base["exact"]-v["exact"]==v["gain"]-v["loss"]
              and v["loss"]<=v["exact"] and v["gain"]<=base["exact"]
              and v["lost_peak"]<=v["long_peak"] and v["lost_visible"]<=v["long_visible"]
              and v["lost_coverage"]<=v["long_visible"],"paired counts")
        if arm=="redraw":
            check(all(v[k]==x for k,x in c[panel,policy,kind,group,"zero"].items() if k!="arm"),"redraw")
        if policy in ("two1","two3"):
            old = c[panel,"fixed",kind,group,arm]
            check(all(v[k]==old[k] for k in ("visible","coverage","width","move","window_move"))
                  and v["exact"]>=old["exact"] and v["long_peak"]>=old["long_peak"],"first window")
    for panel,n in PANELS.items():
        for kind in KINDS:
            groups = {k[3] for k in c if k[:3]==(panel,"fixed",kind) and k[-1]=="G16"}
            parts = [CELLS,("period60","period83"),("sign-1","sign1")]
            if kind in ("pair","single"):
                parts.append(groups & {"offset"+str(i) for i in (0,1,3,4,17,30,58,59)})
            if kind=="pair":
                parts.extend([groups & {"gap"+str(i) for i in (2,3,6,16,59)},
                              groups & {"same","adjacent","far","boundary"}])
            check(groups=={"all"}.union(*parts),"strata")
            for policy in POLICIES:
                for arm in ARMS:
                    block = {group:c[panel,policy,kind,group,arm] for group in groups}
                    check(block["all"]["n"]==4*n and all(block[k]["n"]==n for k in CELLS),"denominator")
                    for part in parts:
                        for f in FIELDS:
                            check(sum(block[k][f] for k in part)==block["all"][f],"stratum sum "+f)
                    if kind=="single" and policy=="fixed":
                        check(block["all"]["exact"]==(done if panel=="holdout" else lock)[panel]["hits"][arm],"sealed hits")
    return c

def decision(c,pairs):
    passed = True
    for panel,n in PANELS.items():
        def metric(a,kind="single",policy="fixed",group="all"):
            return c[panel,policy,kind,group,a]
        prev = 0
        for i,a in enumerate(sorted(REFS,key=lambda a:float(pairs[panel,a]["p"]))):
            v = pairs[panel,a]
            hist = list(map(int,v["histogram"].split(":")))
            check(len(hist)==9 and min(hist)>=0 and sum(hist)==n,"seed count")
            d = [i-4 for i,x in enumerate(hist) for _ in range(x)]
            check(v["arm"]=="G16" and v["policy"]=="fixed" and int(v["n"])==n and
                  sum(d)==metric("G16")["exact"]-metric(a)["exact"] and
                  float(v["delta"])==sum(d)/(4*n) and int(v["wins"])==sum(hist[5:]) and
                  int(v["losses"])==sum(hist[:4]) and int(v["ties"])==hist[4],"seed delta")
            p = float(v["p"])
            prev = max(prev,min(1,(3-i)*p))
            check(1/10001<=p<=1 and math.isclose(prev,float(v["holm"])) and
                  min(d)/4<=float(v["lo"])<=float(v["hi"])<=max(d)/4,"interval or Holm")
            if n>2:
                for k in (1,2):
                    check(float(v["drop"+str(k)])==sum(d[:-k])/(4*(n-k)),"leave-out")
            if panel=="holdout":
                stable = float(v["lo"])>0 and prev<.05 and sum(d[:-1])>0 and sum(d[:-2])>0
                check(v["status"]==("PASS" if stable else "FAIL"),"false inference")
                passed &= stable and all(metric("G16",group=k)["exact"]>=metric(a,group=k)["exact"] for k in CELLS)
                passed &= not any(metric(a,"mixed")[k] for k in ("lost_peak","lost_coverage"))
                passed &= all(metric("G16",k,"refuse")["sent"]<=metric(a,k,"refuse")["sent"]
                              for k in ("clean","repeat","drift"))
                passed &= metric("G16","single","refuse")["exact"]>0
    return "PASS" if passed else "FAIL"

def verify(root):
    root = Path(root)
    lock,done = [json.loads((root/f"gpu_{k}.json").read_text()) for k in ("lock","done")]
    check(done["state"]==lock["state"] and done["lock"]==digest(root/"gpu_lock.json"),"lock")
    check(lock["history"]["overlap"]==0 and lock["history"]["parents"]==58,"history")
    costs(root,lock,done)
    c = controls(root,lock,done)
    p = rows(root,"paired","panel reference")
    check(len(p)==9,"family")
    result = decision(c,p)
    check(f"G16={result}" in (root/"gpu_decision.md").read_text(encoding="utf8").splitlines()[0],"decision")
    for name,h in PINS.items():
        check(digest(root/name)==h,"changed "+name)
    return result

if __name__=="__main__":
    print("verified G16="+verify(sys.argv[1] if len(sys.argv)>1 else Path(__file__).parent))
