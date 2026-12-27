"""Independent locked trial of donor confidence and out-of-distribution fallback."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import additional as ad
import policy as pol
from vision import np,OUT,ROOT,pack,digest,prev,atomic,POS,B,VALLEY,NEAR,REGION
from decide import digest_actions

# Observations are fixed before scoring. Archive all settings.
WATCH="fine.area5"
OBS=("BANK","primary","save."+WATCH,"paid."+WATCH,"save.fine.both5",
     "screen.area20","screen.both20","save.high.area5","save.fine.oldarea5",
     "save.fine.area20","paid.fine.area20","save.fine.union5")


def normal(work):
    _,z=ad.load(work,"null")
    return pol.calibrate(z)


def strategies(noise,z,batch,cuts):
    ref,margin=pol.probe(noise,z)
    cap=pol.quota(ref,batch)
    old=prev.load((OUT/"cuts.json").read_bytes())
    tag=prev.load((OUT/"choice.json").read_bytes())["chosen"]
    out={"BANK":np.where(ref,0,-1).astype(np.int8),
         "primary":pol.allocate(pol.table(z,tag,old),batch,cap)}
    f=z[:,0,:]
    strength=np.minimum(f[:,VALLEY],f[:,NEAR])
    gates={"region":f[:,REGION]>0,"high":strength>=.90,
           "fine":(strength>=.50)&(f[:,11]>=.24)&(f[:,12]>=.37),
           "strong":(strength>=.70)&(f[:,11]>=.35)&(f[:,12]>=.46),
           "brief":(f[:,11]>=.24)&(f[:,12]>=.37)}
    receivers={}
    for q in (5,20):
        area=pol.table(z,f"region.area.0.{q}",cuts)
        both=pol.table(z,f"region.both.0.{q}",cuts)
        for mode,values in (("area",area),("both",both),("union",np.maximum(area,both)),
                            ("joint",np.minimum(area,both)),
                            ("oldarea",pol.table(z,f"region.area.0.{q}",old))):
            name=mode+str(q)
            receivers[name]=values
            out["screen."+name]=pol.allocate(values,batch,cap)
    for kind,gate in gates.items():
        donor=ref & (f[:,REGION]>0) & gate
        out["refuse."+kind]=np.where(ref&~donor,0,-1).astype(np.int8)
        for name,values in receivers.items():
            merit=values.max(1)
            pick=values.argmax(1)
            local=donor&(merit>0)&(pick>0)
            silent=(~ref)&(merit>0)
            free=donor&~local
            n=np.minimum(pol.quota(free,batch),pol.quota(silent,batch))
            # Rank the safer donors first. Only transfer if a receiver meets the threshold.
            take=pol.top(np.where(silent,merit,pol.NEG),batch,n)
            give=pol.top(np.where(free,f[:,11]+strength,pol.NEG),batch,n)
            assert (give<=free).all() and (take<=silent).all()
            paid=np.where(take|local,pick,np.where(give,-1,out["BANK"])).astype(np.int8)
            assert (pol.quota(paid>=0,batch)==cap).all()
            out["paid."+kind+"."+name]=paid
            out["save."+kind+"."+name]=np.where(free,-1,paid).astype(np.int8)
    return out


def secure(work,name,write=False):
    h,z=ad.load(work,name)
    cuts=normal(work)
    batch=pol.batches(len(h),110022)
    actions=strategies(h[:,3],z,batch,cuts)
    pin=digest(pack([digest((ROOT/"reserve.py").read_bytes()),digest((ROOT/"RESERVE.md").read_bytes()),
                     digest((ROOT/"policy.py").read_bytes()),digest((OUT/"choice.json").read_bytes()),
                     digest((OUT/"cuts.json").read_bytes()),digest((OUT/(name+".json")).read_bytes())]))
    path=OUT/(name+"_locked.json")
    blob=pack(dict(pin=pin,actions=digest_actions(actions,z),normal=digest(pack(cuts))))+b"\n"
    if write:
        atomic(path,blob)
    assert blob==path.read_bytes()
    return h,z,batch,actions


if __name__=="__main__":
    work=Path(sys.argv[1])
    atomic(OUT/"extra_cuts.json",pack(normal(work))+b"\n")
    for name in list(ad.PANELS)[1:]:
        h,z,batch,actions=secure(work,name,True)
        print(name,len(actions),len(h),flush=True)
