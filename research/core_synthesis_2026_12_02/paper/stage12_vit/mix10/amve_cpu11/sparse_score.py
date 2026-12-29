"""Open fixed low-prevalence schedules without recalibration."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import sparse as sp
import events as ev
import score as sc
from vision import np


def run(work):
    results=[]
    for p in sp.CASES:
        panels=sp.compose(work,p)
        for n,(h,z,actions,cap) in panels.items():
            old,stats,info=ev.open_panel(p,h,z)
            assert old["clean"]==4096-32*n
            kept=sc.verify_retention(h,z,actions["area5"],info)
            for method,a in actions.items():
                assert np.all((a>=0).reshape(-1,128).sum(1)<=cap)
                t=ev.read(stats,a)
                data=ev.counts(t)
                if method.endswith("paid"):
                    assert data["sent"]==int(cap.sum())
                results.append(dict(panel=p,per128=n,method=method,K=int(cap.sum()),**old,**data,
                                    zero_batches=int(((a>=0).reshape(-1,128).sum(1)==0).sum()),
                                    false_batches=int((t["normal"].reshape(-1,128).sum(1)>0).sum()),
                                    old_hash=kept["before"],kept_hash=kept["after"]))
        print("sparse",p,len(results),flush=True)
    ev.save("sparse",results)


if __name__=="__main__":
    run(Path(sys.argv[1]))
