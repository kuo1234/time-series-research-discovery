"""NIGHT16.1 B/C public audit; Python standard library only."""
import csv
from collections import Counter, defaultdict
import math
from pathlib import Path

VERSION = "NIGHT16.1"
K = (1,3,5)
BASE = ("CTX","B16")
LOCAL = ("blend","distance","ridge","blend_safe","distance_safe","C16")
SUPPLY = ("B_CLUSTER","B_SOLO","B_TOKEN","B_CONTEXT","B_FIFTH","B_NOINK")
CONTROLS = ("RANDOM","SHIFT")
ARMS = (*BASE,*SUPPLY,"B_RANDOM","B_SHIFT","MATCH_RANDOM","MATCH_SHIFT","CTRL_RANDOM","CTRL_SHIFT",
        *(a+"_"+b for a in BASE for b in LOCAL))
CELLS = ("CTX","B16","CTX_C16","B16_C16")
METRICS = ("single","short","long","visible_single","normal","new","repeat_global","empty","escape_exact")
INTERACTION = ("single","short","repeat_global","normal")
FAMILIES = {
    "primary": [("B16","CTX","single"),("CTX_C16","CTX","repeat_global")],
    "B": [("B16",a,"single") for a in SUPPLY]+[("MATCH_"+a,"CTRL_"+a,"single") for a in CONTROLS],
    "C": [(a+"_C16",a+b,"repeat_global") for a in BASE for b in ("","_ridge","_blend_safe","_distance_safe")]}
PANELS = dict(U350=350,U279=279,OTHER71=71,NO_PILOT320=320,CLEAN16=16)
PAIRS = ({(a,"CTX") for a in ARMS if a!="CTX"} |
         {(a,b) for keys in FAMILIES.values() for a,b,_ in keys} |
         {("B16","B_RANDOM"),("B16","B_SHIFT"),("B16_C16","B16")})
TABLES = ("outside marks dense interaction capacity funnel bc_compare bc_ridge bc_cost bc_paired "
          "bc_source_ci bc_leave_out bc_tail bc_subgroups bc_gate bc_audit").split()


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def holm(rows):
    result = {}
    last = 0
    for i,(key,p) in enumerate(sorted(rows.items(),key=lambda x:x[1])):
        last = max(last,min(1.,(len(rows)-i)*p))
        result[key] = last
    return result


def gates(data,loss,dense):
    a,b,c,d = (data[t] for t in CELLS)
    matched = all(data["MATCH_"+x]["single"]>data["CTRL_"+x]["single"] for x in CONTROLS)
    result = {"B16":dict(paid=b["paid"]==a["paid"],escape=b["escape_exact"]>0 and b["escape_visible"]>0,
                         visible=b["visible_single"]>a["visible_single"],exact=b["single"]>a["single"],
                         distinct=b["new"]>=a["new"],controls=matched,
                         noise=b["normal"]<=a["normal"] and b["empty"]<=a["empty"] and
                         (b["normal"]<a["normal"] or b["empty"]<a["empty"]))}
    for base,x,y in (("CTX",a,c),("B16",b,d)):
        arm = base+"_C16"
        result["C16" if base=="CTX" else "C16_B16"] = dict(
            paid=y["paid"]==x["paid"],normal=y["normal"]<x["normal"],repeat=y["repeat_global"]<x["repeat_global"],
            exact=y["single"]>x["single"],distinct=y["new"]>x["new"],changed=y["swaps"]>0,
            dense=y["dense_full"]>=x["dense_full"] and all(dense[arm,g]>=dense[base,g] for g in ("alarm13","connected")))
    for arm,ref in (("B16","CTX"),("CTX_C16","CTX"),("B16_C16","CTX"),("B16_C16","B16")):
        result[arm+"_keep_"+ref] = {k:loss[arm,ref][k]==0 for k in
                                   ("lost_short","lost_long","visible_lost_short","visible_lost_long")}
    for name,needs in (("B_upgrade",("B16","B16_keep_CTX")),("C_upgrade",("C16","CTX_C16_keep_CTX")),
                       ("joint_upgrade",("B16","C16","C16_B16","B16_C16_keep_CTX","B16_C16_keep_B16"))):
        result[name] = {t:all(result[t].values()) for t in needs}
    return {k:("PASS" if all(v.values()) else "FAIL",",".join(t for t,x in v.items() if not x) or "all")
            for k,v in result.items()}


def index(rows,*fields):
    out = {tuple(r[f] for f in fields):r for r in rows}
    check(len(out)==len(rows),"duplicate rows")
    return out


def verify(root):
    tables = {}
    for name in TABLES:
        with (Path(root)/(name+".csv")).open(encoding="utf-8",newline="") as f:
            rows = list(csv.DictReader(f))
        check(rows and all(r["version"]==VERSION and r["mode"]=="Bi" and r["panel"] in PANELS
              and r["arm"] and r["reference"] and r["policy"] and int(r["n"])>=0 and int(r["missing"])>=0
              and r["status"] in ("PASS","FAIL","EXPLORE","INSUFFICIENT","NOT_RUN") for r in rows),name)
        tables[name] = rows
    def numbers(r):
        return {k:int(v) for k,v in r.items() if v and v.isdigit()}
    D = {}
    for name in ("outside","marks","bc_cost"):
        subset = index(tables[name],"panel","arm","policy")
        check(set(subset)=={(p,a,"K"+str(k)) for p in PANELS for a in ARMS for k in K},name+" coverage")
        for key,r in subset.items():
            check(int(r["n"])==PANELS[key[0]] and int(r["missing"])==0,"panel")
            D.setdefault(key,{}).update(numbers(r))
    for (p,a,k),z in D.items():
        check(z["paid"]==5*z["windows"]==D[p,"CTX",k]["paid"] and
              z["paid"]==z["normal"]+z["repeat_global"]+z["new"] and
              z["repeat_global"]==z["repeated"]+z["seen_ids"]==z["seen_marks"]+z["new_repeats"] and
              z["new"]==z["short"]+z["long"] and z["short"]==z["single"]+z["short2"] and
              z["escape_exact"]<=z["single"]<=z["visible_single"]<=z["pool_single"]<=z["targets"] and
              z["escape_exact"]<=z["escape_visible"]<=z["pool_escape"]<=z["outside_ten"] and
              z["window_points"]==61*z["windows"] and z["new_forwards"]==0,"accounting")
        if p=="U350":
            check(z["paid"]==1750*int(k[1]) and z["outside_ten"]==9448 and
                  (a!="CTX" or z["single"]=={"K1":52,"K3":168,"K5":268}[k]),"baseline")
            check(all(z[f]==D["U279",a,k][f]+D["OTHER71",a,k][f] for f in METRICS),"partition")
        elif p=="CLEAN16":
            check(z["paid"]==z["normal"] and not z["new"],"clean")
    audit = tables["bc_audit"]
    check(len(audit)==1 and all(int(audit[0][f])==v for f,v in dict(points=18160361,total=16308,boxes=1902,
          alarms=1908840,normal=1488905,empty=960,centers=5551,covered_single=1312,covered_short=1907,
          covered_long=1101,d0_single=72,d0_short=449,d0_long=619,peak_hit=296,windows_checked=350).items()),"audit")
    loss = {}
    compares = index(tables["bc_compare"],"panel","arm","policy","reference")
    check(len(compares)==len(PANELS)*len(K)*(len(ARMS)+len(LOCAL)),"comparison coverage")
    for (p,a,k,b),r in compares.items():
        z = numbers(r)
        for prefix in ("","visible_"):
            for t in ("single","short2","short","long"):
                check(D[p,a,k][prefix+t]-D[p,b,k][prefix+t]==z[prefix+"gain_"+t]-z[prefix+"lost_"+t],"gross IDs")
        if a==b+"_C16":
            check(z["lost_long"]==z["visible_lost_long"]==z["visible_lost_short"]==0,"long guard")
        if p=="U350" and k=="K5":
            loss[a,b] = z
    dense = index(tables["dense"],"panel","arm","policy","group")
    check(len(dense)==2*len(D),"dense")
    data = {a:D["U350",a,"K5"] for a in ARMS}
    state = gates(data,loss,{(a,g):int(r["full"]) for (p,a,k,g),r in dense.items() if p=="U350" and k=="K5"})
    check(len(tables["bc_gate"])==len(state) and
          {r["test"]:(r["status"],r["reason"]) for r in tables["bc_gate"]}==state,"illegal gate")
    inter = index(tables["interaction"],"panel","policy","metric")
    check(len(inter)==len(PANELS)*len(K)*len(INTERACTION),"interaction coverage")
    for (p,k,m),r in inter.items():
        a,b,c,d = (D[p,t,k][m] for t in CELLS)
        check([int(r[t]) for t in (*CELLS,"supply","local","joint","interaction")]==
              [a,b,c,d,b-a,c-a,d-a,d-b-c+a],"interaction")
    caps = index(tables["capacity"],"panel","arm","policy","keep")
    check(len(caps)==18,"capacity")
    for (_,a,k,t),r in caps.items():
        z = numbers(r)
        check(z["optimal"]+z["infeasible"]+z["time_limit"]+z["unresolved"]+z["no_service"]==350 and
              z["optimal"]==z["n"]==350-z["missing"] and (bool(r["exact"])==bool(z["n"])) and
              D["U350",a,k]["single"]<=z["ink_max"]<=z["gap_max"]<=z["visible_max"] and
              (not z["n"] or z["exact"]<=z["optimal_gap"]) and
              (a!="CTX" or not z["infeasible"]),"capacity ledger")
    f = index(tables["funnel"],"side","group")
    for r in f.values():
        check(sum(int(r[t]) for t in ("unreachable","no_vote","not_pooled","not_front","gap","budget","exact"))
              ==int(r["targets"]),"first loss")
    for side in ("inside","outside"):
        q = numbers(f[side,"all"])
        check(q["targets"]==(9448 if side=="outside" else data["CTX"]["targets"]-9448),"target count")
        for prefix in ("near:","window:","source:"):
            check(sum(int(r["targets"]) for (s,g),r in f.items() if s==side and g.startswith(prefix))
                  ==q["targets"],"stratification")
    check(int(f["outside","all"]["exact"])==data["B16"]["escape_exact"] and
          sum(int(f[s,"all"]["exact"]) for s in ("inside","outside"))==data["B16"]["single"],"funnel")
    verify_pairs(tables,D)
    return True


def verify_pairs(tables,D):
    paired = index(tables["bc_paired"],"arm","reference","metric","policy")
    check(set(paired)=={(a,b,m,f"K{k}") for a,b in PAIRS for m in METRICS for k in K},"paired roster")
    ci = index(tables["bc_source_ci"],"arm","reference","metric","policy","unit")
    tail = index(tables["bc_tail"],"arm","reference","metric","policy","rank")
    check(len(tail)==10*len(paired),"tail roster")
    strata = index(tables["bc_subgroups"],"arm","group")
    for a in ARMS:
        groups = [strata[a,f"source:{j:02}"] for j in range(1,24)]
        check(all(sum(int(r[t]) for r in groups)==D["U350",a,"K5"][t] for t in
                  ("n","targets","outside_ten","paid",*METRICS)),"source totals")
    leave = defaultdict(list)
    for r in tables["bc_leave_out"]:
        leave[r["arm"],r["reference"],r["metric"],r["policy"]].append(r)
    check(set(leave)==set(paired),"paired coverage")
    for key,r in paired.items():
        a,b,m,k = key
        rows = leave[key]
        check(len(rows)==len({s["source"] for s in rows})==23 and sum(int(s["source_n"]) for s in rows)==350,
              "missing source")
        delta = D["U350",a,k][m]-D["U350",b,k][m]
        for unit,value in (("absolute",D["U350",a,k][m]/350),("equal",float(r["equal"])),("total",delta)):
            c = ci[(*key,unit)]
            check(math.isclose(float(c["delta"]),value,abs_tol=1e-12) and
                  float(c["lo"])<=float(c["hi"]),"interval")
        worst = [tail[(*key,str(j))] for j in range(1,11)]
        values = [int(t["delta"])*int(r["direction"]) for t in worst]
        check(values==sorted(values) and all(int(t["value"])-int(t["baseline"])==int(t["delta"]) for t in worst),
              "tail order")
        check(int(r["n"])==350 and int(r["total"])==sum(int(s["total"]) for s in rows)==delta and
              math.isclose(float(r["delta"]),delta/350,abs_tol=1e-12) and
              math.isclose(float(r["equal"]),sum(int(s["total"])/int(s["source_n"]) for s in rows)/23,abs_tol=1e-12)
              and sum(int(r[t]) for t in ("wins","losses","ties"))==350 and
              0<float(r["p"])<=1 and float(r["lo"])<=float(r["hi"]),"paired")
        for s in rows:
            if k=="K5":
                group = "source:"+s["source"][1:]
                check(int(s["total"])==int(strata[a,group][m])-int(strata[b,group][m]),"source alignment")
            check(math.isclose(float(s["delta"]),(delta-int(s["total"]))/(350-int(s["source_n"])),
                               abs_tol=1e-12),"deletion")
    for family,keys in FAMILIES.items():
        part = {k:r for k,r in paired.items() if (r["primary"]=="1" if family=="primary" else r["family"]==family)}
        check(set(part)=={(*k,"K5") for k in keys},"family")
        if family!="primary":
            for key,v in holm({k:float(r["p"]) for k,r in part.items()}).items():
                check(math.isclose(float(part[key]["holm"]),v),"adjustment")


if __name__=="__main__":
    import sys
    verify(sys.argv[1])
