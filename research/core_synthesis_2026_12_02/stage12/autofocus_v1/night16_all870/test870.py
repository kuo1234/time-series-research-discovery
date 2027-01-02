"""Aggregate-only fixtures, no data files. Run in the scoring environment."""
from collections import defaultdict
from pathlib import Path
import sys
import tempfile
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import verify_public as verify
import report870 as report


def sample():
    names = ["s"+str(i%23) for i in range(350)]
    for name,n in zip(("Stock","UCR","WSD","YAHOO"),(10,152,86,224)):
        names.extend([name]*n)
    names.extend(["t0","t1"]*24)
    reg = {i:dict(source=s,scope="old" if i<350 else "extra" if i<822 else "tune")
           for i,s in enumerate(names)}
    panels,src = report.panels(reg,sorted(reg))
    tables = defaultdict(list)
    data = []
    for i in reg:
        v = (.677520 if i<350 else (.639282*822-.677520*350)/472 if i<822
             else (.640511*870-.639282*822)/48)
        data.append({a:dict(metrics={"VUS-PR":v,"Standard-F1":.4,"AP":.5,"AUC-PR":.5},
                  state="HIT",independent="shared",errors=[0],seconds=0,check_s=0) for a in report.ARMS})
    report.rank_tables(tables,data,panels,src)
    def alarm(i):
        rec = dict.fromkeys(report.BASE,0)
        if i==0:
            rec.update(points=1908840,normal=1488905,boxes=1902,empty=960,events=16308,
                       single=1312,short=1907,long=1101,d0_centers=5551)
        elif i==350:
            rec["d0_centers"] = 12367-5551
        rec["normal_total"] = 2000000
        return {f"{m}/{b}/{a}/{ref}":rec for m in ("Bi","CAP240")
                for b in (0.1,0.01,0.001,"points","boxes_points") for a in report.ARMS
                for ref in ("M2","J14","R_FLOOR")}
    report.summarize_alarm(tables,[alarm(i) for i in reg],src,panels)
    def review(i):
        rows = {}
        for k,h in ((1,52),(3,168),(5,268)):
            for arm in ("CTX","B16","CTX_C16","B16_C16"):
                r = dict(windows=k,paid=5*k,normal=5*k-(i<h),new=int(i<h),repeat_global=0,
                         unserved=0,partial=0,shared_exact=0,shared_windows=0)
                for label in ("","visible_"):
                    for field in ("short","single","long"):
                        r[label+field] = int(i<h and field!="long")
                        r[label+"gain_"+field] = r[label+"lost_"+field] = 0
                rows[f"{arm}/{k}"] = r
        return rows
    report.summarize_review(tables,[review(i) for i in reg],src,panels)
    return tables


if __name__=="__main__":
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)/"test"
        report.save(root,sample())
        verify.verify(root)
        for name,fn in (("ranking",verify.ranking),("outside",verify.outside),("f1_source",verify.alarms)):
            path = root/(name+".csv")
            data = path.read_bytes()
            lines = data.splitlines(keepends=True)
            for damaged in (lines[:-1],lines+[lines[1]]):
                path.write_bytes(b"".join(damaged))
                try:
                    fn(root)
                except (ValueError,KeyError):
                    pass
                else:
                    raise AssertionError("corruption missed")
            path.write_bytes(data)
    print("Synthetic five panels, four sources, omission and duplication checks passed")
