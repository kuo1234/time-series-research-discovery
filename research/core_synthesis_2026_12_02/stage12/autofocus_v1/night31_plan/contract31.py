"""Check declared width parity, a single output per arm and terminal decision.
Standard library. Does not predict labels, recalculate metrics or approve deployment.
"""
import csv
import itertools
import math
import sys
from pathlib import Path

WIDTHS = (60,90,120)
ARMS = ("PATH","NO_S","NO_U","NO_LONG","NO_Q","SHIFT","STAY","P_ONLY",
        "DROP_POINT","U_DIRECT","WIDE_PARENT","TOP_RELAX","PERM","FIXED_LIST",
        "MEAN","SPLIT","VETO","POST","WIDE_LAST","VETO_LAST","D_NATIVE",
        "L_SUPPORT","L_LIVE","L_FREEZE","L_SHIFT","L_ISOLATE",
        "BRIDGE_LIVE","BRIDGE_FREEZE","BRIDGE_SHIFT","BRIDGE_ISOLATE",
        "Z_PAIR","Z_LITERAL","Z_EVEN","Z_FOUR","Z_REPEAT","Z_FULL","Z_FULL_REPEAT",
        "TRIM","RECUT","STACK","COLD","STACK_Z")
CORE = ARMS[:ARMS.index("L_SUPPORT")] + ("TRIM","RECUT","STACK","COLD")
STATES = {"OK","STOP","INCOMPLETE","INVALID","NOT_RUN"}
FIELDS = ("arm","width","scope","expected","finished","missing","state","reason","bundle")
SUMMARY = ("width","bundle","files","native","family_ok","quality_ok","events_ok",
           "alarms_ok","markers_ok","parity_ok","standalone","cold_gpu_ms","cold_images",
           "warm_gpu_ms","cold_wall_ms","reviewable")
HEX = set("0123456789abcdef")


def need(flag, msg):
    if not flag:
        raise ValueError(msg)


def digest(x):
    return len(x)==64 and set(x)<=HEX


def read(base, filename, fields):
    with (base / filename).open(encoding="utf-8",newline="") as fp:
        d=csv.DictReader(fp)
        h=d.fieldnames or []
        need(set(fields)<=set(h) and len(h)==len(set(h)), filename)
        rows=list(d)
        need(rows and all(None not in r and None not in r.values() for r in rows), "CSV")
        return rows


def decide(matrix, results, decision):
    records={}
    for r in matrix:
        w=int(r["width"])
        key=(r["arm"],r["scope"],w)
        need(key not in records and w in WIDTHS and r["scope"].strip() and r["arm"].strip(), str(key))
        records[key]=r
        n,m,b=(int(r[k]) for k in ("expected","finished","missing"))
        state=r["state"]
        need(n==m+b and min(m,b)>=0 and n>0 and state in STATES, str(key))
        if state=="OK":
            need(m>0 and b==0 and digest(r["bundle"]), "missing receipt")
        else:
            need(r["reason"].strip(), "reason")
    families=set((a,t) for a,t,w in records)
    need(set(ARMS)<={a for a,t in families}, "incomplete method set")
    for a,t in families:
        need(len({int(r["expected"]) for (arm,scope,w),r in records.items()
                  if (arm,scope)==(a,t)})==1, "unequal denominators "+a)
        need(all((a,t,w) in records for w in WIDTHS), "unpaired strategy "+a)
    for a in ARMS:
        need(all((a,"All870",w) in records for w in WIDTHS),"missing full-width row "+a)
    for w in WIDTHS:
        if records["COLD","All870",w]["state"]=="OK":
            need(records["STACK","All870",w]["state"]=="OK","missing stack")
            need(records["COLD","All870",w]["bundle"]==records["STACK","All870",w]["bundle"],"cold mismatch")
    complete=all(records[x,"All870",v]["state"]=="OK" and
                 int(records[x,"All870",v]["finished"])==870
                 for x in CORE for v in WIDTHS)
    costs={}
    reported=set()
    for r in results:
        w=int(r["width"])
        need(w in WIDTHS and w not in reported,"duplicate summary")
        reported.add(w)
        s=records["STACK","All870",w]
        need(all(int(records[a,"All870",w]["expected"])==870 for a in ARMS) and r["bundle"]==s["bundle"],"mixed stack")
        need(int(r["files"])==int(s["finished"]), "denominator")
        flags=("native","family_ok","quality_ok","events_ok","alarms_ok","markers_ok",
               "parity_ok","standalone","reviewable")
        need(all(r[k] in ("0","1") for k in flags),"binary flags")
        # Three complete width arms are required for tri-width certification.
        need(complete or r["parity_ok"]=="0", "missing mandatory control")
        need((r["reviewable"]=="1")== (complete and all(r[k]=="1" for k in flags[:-1])), "gate")
        if r["reviewable"]=="1":
            vals=[float(r[k]) for k in ("cold_gpu_ms","cold_wall_ms","warm_gpu_ms")]
            need(all(math.isfinite(v) and v>=0 for v in vals) and min(vals[:2])>0,"cost")
            images=int(r["cold_images"])
            need(images>0,"images")
            costs[w]=(vals[0],vals[1],images,-w)
    need(reported==set(WIDTHS) and len(decision)==1,"one decision")
    row=decision[0]
    want="W"+str(min(costs,key=costs.get)) if costs else "KEEP"
    need(row["selected"]==want and row["deployed"]=="0" and row["reason"].strip(), "decision")
    if costs:
        need(row["bundle"]==records["STACK","All870",int(want[1:])]["bundle"],"selected hash")
    else:
        need(row["bundle"]=="BASELINE","fallback")
    return want


def verify(base):
    return decide(read(base,"matrix.csv",FIELDS),read(base,"summary.csv",SUMMARY),
                  read(base,"decision.csv",("selected","bundle","deployed","reason")))


if __name__=="__main__":
    if len(sys.argv)==2 and sys.argv[1]=="--template":
        wr=csv.writer(sys.stdout,lineterminator="\n")
        wr.writerow(FIELDS)
        for a,w in itertools.product(ARMS,WIDTHS):
            wr.writerow([a,w,"All870",870,0,870,"NOT_RUN","awaiting host",""])
    else:
        need(len(sys.argv)==2, "python contract31.py STAGING or --template")
        print("contract only",verify(Path(sys.argv[1])))
