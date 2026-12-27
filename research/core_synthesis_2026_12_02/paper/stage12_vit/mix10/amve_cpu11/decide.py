"""Blind workload decision commits. Labels are used only by select() on development."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import policy as pol
import generate as gen
from vision import (np,prev,OUT,ROOT,POS,digest,pack,atomic)

DEV=("dev","devgain")
TEST=("prior","fresh","gain","wide","echo","reverse","twins","twinsgain")


def signature():
    return digest(pack([gen.lock(),*[digest((ROOT/k).read_bytes()) for k in
                                     ("policy.py","events.py","decide.py","CHOICE.md")]]))


def digest_actions(actions,z):
    idx=np.arange(len(z))
    return {k:digest(np.column_stack([a,np.where(a>=0,z[idx,a,POS],-1)]).astype("<i4").tobytes())
            for k,a in actions.items()}


def cuts(work,write=False):
    _,z=gen.panel_data(work,"cal")
    out=pol.calibrate(z)
    blob=pack(out)+b"\n"
    if write:
        atomic(OUT/"cuts.json",blob)
    assert (OUT/"cuts.json").read_bytes()==blob
    return out


def decision(work,panel,opening=False):
    cut=cuts(work)
    h,z=gen.panel_data(work,panel)
    noise=h[:,3]
    schedule=pol.batches(len(z))
    admitted,_=pol.probe(noise,z)
    cap=pol.quota(admitted,schedule)
    record=dict(code=signature(),input=digest((OUT/(panel+".json")).read_bytes()),
                cut=digest(pack(cut)),schedule=digest(schedule.astype("<i4").tobytes()))
    if panel in DEV:
        actions={"BANK":np.where(admitted,0,-1).astype(np.int8)}
    else:
        frozen=(OUT/"choice.json").read_bytes()
        record["choice"]=digest(frozen)
        tag=prev.load(frozen)["chosen"]
        actions=pol.ablate(z,noise,tag,cut,schedule)
    for key in pol.grid():
        actions[key]=pol.allocate(pol.table(z,key,cut),schedule,cap)
    for key,a in actions.items():
        if key!="standalone":
            assert np.all(pol.quota(a>=0,schedule)<=cap)
        assert np.all(z[np.arange(len(a)),a,POS][a>=0]>=0)
    record["actions"]=digest_actions(actions,z)
    out=OUT/(panel+"_blind.json")
    if not opening:
        atomic(out,pack(record)+b"\n")
    assert out.read_bytes()==pack(record)+b"\n"
    return h,z,schedule,cap,actions


def criterion(name,stats):
    def gap(panel,k):
        return stats[panel][name][k]-stats[panel]["BANK"][k]
    def reduced(panel):
        return gap(panel,"repeat")<0 and gap(panel,"normal")<0
    miss=sum(max(0,gap("dev",k)) for k in ("normal","silent"))+max(0,gap("dev","normal5"))/5
    losses=sum(max(0,-gap("dev",k)) for k in ("short","single"))
    penalty=miss+losses+max(0,-gap("dev","long"))+max(0,-gap("devgain","long"))
    utility=sum(2*gap(p,"long")+gap(p,"short")-2*gap(p,"normal")-.25*gap(p,"repeat")
                -stats[p][name]["loss_long"]-stats[p][name]["loss_short"] for p in DEV)
    return (not (reduced("devgain") and gap("dev","repeat")<0),penalty,-utility,name)


def select(work):
    import events as ev
    stats={}
    for panel in DEV:
        h,z,_,_,actions=decision(work,panel,True)
        old,truth,_=ev.open_panel(panel,h,z)
        base=ev.read(truth,actions["BANK"])
        stats[panel]={k:ev.compare(ev.read(truth,a),base) for k,a in actions.items()}
        ev.save(panel+"_grid",[dict(method=k,**v) for k,v in stats[panel].items()])
    tag=min(pol.grid(),key=lambda k:criterion(k,stats))
    result=dict(chosen=tag,criterion=criterion(tag,stats),code=signature(),
                seals={p:digest((OUT/(p+"_blind.json")).read_bytes()) for p in DEV},
                dev={p:{k:stats[p][k] for k in ("BANK",tag)} for p in DEV})
    atomic(OUT/"choice.json",pack(result)+b"\n")
    print(result)


if __name__=="__main__":
    work=Path(sys.argv[1])
    if sys.argv[2]=="select":
        select(work)
    else:
        cuts(work,True)
        for panel in sys.argv[2:]:
            h,_,_,_,a=decision(work,panel)
            print("sealed",panel,len(h),len(a))
