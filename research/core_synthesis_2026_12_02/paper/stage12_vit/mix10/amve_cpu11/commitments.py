"""Seal the fixed-seat challenge before scoring."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import decide as dc
import exchange as ex
from vision import np,prev,OUT,digest,pack,atomic,ROOT


def load(work,panel,create=False):
    h,z,batch,cap,actions=dc.decision(work,panel,not create)
    tag=prev.load((OUT/"choice.json").read_bytes())["chosen"]
    cuts=dc.cuts(work)
    extra=ex.experiments(h,z,batch,cuts,tag)
    for pct,paid,total,a,b in ex.budget(h,z,batch,cuts,tag):
        for name,ix in (("BANK",b),("chosen",a)):
            extra[f"budget.{pct}.{paid}.{name}"]=ix
    inputs={k:digest((ROOT/k).read_bytes()) for k in ("exchange.py","EXCHANGE.md","commitments.py")}
    record=dict(code=inputs,main=digest((OUT/(panel+"_blind.json")).read_bytes()),
                actions=dc.digest_actions(extra,z))
    f=OUT/(panel+"_challenge.json")
    if create:
        atomic(f,pack(record)+b"\n")
    assert f.read_bytes()==pack(record)+b"\n"
    return h,z,batch,cap,actions,extra


if __name__=="__main__":
    for key in sys.argv[2:]:
        h,z,batch,cap,actions,extra=load(Path(sys.argv[1]),key,True)
        print("committed",key,len(h),len(actions),len(extra),flush=True)
