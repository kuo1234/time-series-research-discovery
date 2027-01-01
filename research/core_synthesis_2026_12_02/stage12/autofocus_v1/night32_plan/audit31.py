"""Read the two official NIGHT31 assets without running bundled code."""
import csv
import hashlib
import io
import math
from pathlib import Path
import sys
import zipfile

SHA = "56b13dda18c6303e2000843b980066d30d4356fda5e1ea28b30701d29b2c4d15"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def audit(path):
    path = Path(path)
    check(hashlib.sha256(path.read_bytes()).hexdigest()==SHA, "N31 release hash")
    with zipfile.ZipFile(path) as archive:
        check(len(archive.namelist())==len(set(archive.namelist())), "duplicate")
        tables = {n[:-4]: list(csv.DictReader(io.StringIO(archive.read(n).decode("utf-8-sig"))))
                  for n in archive.namelist() if n.endswith(".csv")}

    def row(table,**keys):
        hits=[r for r in tables[table] if all(r[k]==str(v) for k,v in keys.items())]
        check(len(hits)==1,(table,keys))
        return hits[0]

    def eq(r,**expect):
        for key,val in expect.items():
            check(math.isclose(float(r[key]), val, abs_tol=6e-10,rel_tol=0), (key,r[key],val))
    check(len(tables["decision"])==1 and row("decision",selected="KEEP",bundle="BASELINE",deployed=0), "decision")
    eq(row("ranking",scope="All870",arm="RES_RX"),vus=.708451872)
    for w,v,s,t,g in [(60,.708528702,3394,107,5),(90,.708584570,3326,100,2),(120,.708547881,3333,107,3)]:
        eq(row("ranking",scope="All870",arm="PATH",width=w),vus=v)
        eq(row("summary",width=w),files=870,family_ok=0,events_ok=0,standalone=0)
        eq(row("trade",width=w,cell="pipeline"),seats=s,taken=t,admission=g)
        eq(row("route",width=w,cell="request2",arm="PATH"),crossed=0,floor_changed=0)
        for kind in ("COL","REAL","SEAM"):
            r=row("bridge",width=w,arm="L_MECHANISM",cell=kind)
            eq(r,movable_head=0,ideal_core_in_head=float(r["prior_core"]))
        for kind in ("one","dense","core"):
            r=row("trade",width=w,cell=kind)
            eq(r,opportunities=sum(int(r["first"+str(j)]) for j in range(7)))
    for a,k,d in [("quota_all",36,903),("quota_hits",0,0),("quota_all_RES_RX",4,10)]:
        eq(row("oracle",arm=a,cell="any"),blocked=k,shortfall=d)
    eq(row("events",arm="PATH",width=90,base="RES_RX",cell="floor"),k=337340,
       normal_delta=17,runs_delta=744,decline=225,core_old=67649,core=67550)
    eq(row("markers",width=90,base="M2_MEAN",cell="both/common"),gain_1=235,lost_1=35,
       **{"gain_2-60":90,"lost_2-60":141,"gain_61+":64,"lost_61+":93})
    def alert(arm,cell):
        return row("alarm",width=90,arm=arm,cell=cell)
    r=alert("STACK","CAP240/fixed")
    eq(r,out_true=3008,out_normal=64403,in_normal=112,in_true=0,author=.544668857,empty=6407)
    for what,old,remove,add in [('normal','normal_baseline','out_normal','in_normal')]:
        eq(r,**{what:int(r[old])-int(r[remove])+int(r[add])})
    eq(alert("RECUT","CAP240/fixed"),author_delta=.009046703,empty=6340,normal=2805946)
    eq(alert("RECUT","CAP240/points"),author_delta=.000462222,files=870,empty=6419)
    eq(alert("RECUT","Bi/points"),author_delta=-.000460769,files=870,empty=2265)
    eq(alert("STACK","CAP240/points"),files=279)
    print("PASS NIGHT31 public aggregate checks only")


if __name__ == "__main__":
    audit(sys.argv[1])
