"""Open all second-stage decisions and report the predesignated pairs."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import reserve as r
import score as sc
from vision import np,prev,OUT
from events import read,open_panel,save,compare


def main(work):
    records,check,interval,flow,gaps,failures=[],[],[],[],[],[]
    for p in list(r.ad.PANELS)[1:]:
        h,z,batch,actions=r.secure(work,p)
        old,stats,info=open_panel(p,h,z)
        b=actions["BANK"]
        base=read(stats,b)
        for key,a in actions.items():
            t=read(stats,a)
            record=compare(t,base)
            records.append(dict(panel=p,method=key,**record))
            if key not in ("save."+r.WATCH,"paid."+r.WATCH,"primary"):
                continue
            for row in sc.inventory(p,h,z,a,b,stats,base):
                flow.append(dict(method=key,**row))
            for row in sc.intervals(p,h,old,t,base,batch):
                interval.append(dict(method=key,**row))
            if p.startswith("twins"):
                for row in sc.segment(p,h,info,t,base):
                    if row["axis"]=="gap":
                        gaps.append(dict(method=key,**row))
            for row in sc.cases(p,h,z,a,b,t,base):
                failures.append(dict(method=key,**row))
        retention=sc.verify_retention(h,z,actions["save."+r.WATCH],info)
        for k in ("old_l","old_s","old_i"):
            assert old[k]==retention[k]
        check.append(dict(panel=p)|old|retention)
        print("opened",p,len(actions),flush=True)
    for key,v in (("reserve",records),("reserve_locks",check),("reserve_intervals",interval),
                  ("reserve_flow",flow),("reserve_gap",gaps),("reserve_cases",failures)):
        save(key,v)


if __name__=="__main__":
    main(Path(sys.argv[1]))
