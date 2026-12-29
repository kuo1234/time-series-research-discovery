"""Evaluate protected and background-dependent proposals against each locked prefix."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from reserve12 import (readback, TESTS, calibrations, code, replay, RATES, np, prev, OUT,
                       PICK,AUX)
from evaluate import ev, save, intervals, labels


def main(work):
    cal = calibrations()
    ev.truth = labels
    blind = prev.load((OUT/"final_blind.json").read_bytes())
    assert blind["code"]==code()
    rows,details,ci = [],[],[]
    for name in TESTS:
        h,z,g,c,rec = readback(work/"third",name)
        expect = blind["panels"][name]
        assert all(rec[k]==expect[k] for k in rec)
        for rate in RATES:
            x,w,cap,actions,sig = replay(h,z,g,c,rate,cal)
            assert sig==expect["tokens"][str(rate)]
            old,stats,(l,u,seen,remain) = ev.open_panel("joined" if name=="dent" else name,x,w)
            ref = ev.read(stats,actions["old.off"])
            if name.startswith("twins"):
                large = (u-l)>60
                gap = np.where(large,l,-1).max(1)-np.where(large,u,50000).min(1)
                eligible = ((large&seen).sum(1)==1)&((large&remain).sum(1)==1)
            for k,ix in actions.items():
                info = dict(scene=name,rate=rate,policy=k)
                actual = ev.read(stats,ix)
                start = actions[k.split(".")[0]+".off"] if "." in k else ix
                added = (start<0)&(ix>=0)
                assert np.all(ix[start>=0]==start[start>=0])
                assert np.all((ix.reshape(-1,128)>=0).sum(1)<=cap)
                comp = ev.compare(actual,ref)
                if k.startswith("old."):
                    assert comp["loss_long"]==comp["loss_short"]==comp["loss_single"]==0
                extra = {"added_"+n:int(vals[added].sum()) for n,vals in actual.items() if n in
                         ("long","short","repeat","normal")}
                assert int(added.sum())==sum(extra.values())+int(actual["spill"][added].sum())
                rows.append(dict(**info,**comp,**extra,cap=int(cap.sum()),miss_l=old["miss_l"],
                         fp_batches=int((actual["normal"].reshape(-1,128).sum(1)>0).sum())))
                if k in (PICK,AUX,"selective.v8") and rate in (0,1,64,128):
                    ci.extend(intervals(info,x,actual,ref,np.ones(len(x),bool)))
                if name.startswith("twins") and k in ("old.off",PICK,AUX,"vote8","old.raw","old.deep",
                                                     "old.v4","old.any","selective.v8","main.v8"):
                    for d in (4,15,60,240):
                        mask = eligible&(gap==d)
                        touched = actual["long"]>0
                        details.append(dict(**info,gap=d,eligible=int(mask.sum()),paid=int(touched[mask].sum()),
                            gain=int((mask&touched&(ref["long"]==0)).sum()),
                            loss=int((mask&~touched&(ref["long"]>0)).sum())))
    save("reserve",rows)
    save("reserve_gaps",details)
    save("reserve_intervals",ci)


if __name__=="__main__":
    main(Path(sys.argv[1]))
