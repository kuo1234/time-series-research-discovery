"""Independent challenge score and paired, identical-image counterfactual."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

from answer import (TESTS, MIX, CAL, calibration, source, replay, mix, RATES, MAIN, BASE,
                    np, prev, OUT, PICK)
from evaluate import labels, ev, save, intervals

KEYS = (BASE,MAIN,"area.solo","growth.solo","growth.always",PICK,"growth.vote16",
        "growth.matched_pair","growth.matched","growth.votes_only","breadth.vote8")


def main(work):
    primary,cals,hashes = calibration(work)
    blind = prev.load((OUT/"additional.json").read_bytes())
    assert source()==blind["code"] and cals==blind["cals"] and blind["claims"][CAL]==hashes
    ev.truth = labels
    totals,details,ci = [],[],[]
    for name in (*TESTS,MIX):
        h,z,g,parts = mix(work,name)
        claim = blind["claims"][name]
        assert parts==claim["parts"]
        for rate in RATES:
            x,w,depth,cap,actions,sig = replay(h,z,g,rate,primary,cals)
            assert sig==claim["tokens"][str(rate)]
            orig,stats,(l,u,seen,remain) = ev.open_panel("joined" if name=="dent" else name,x,w)
            ref = ev.read(stats,actions[BASE])
            votes = (depth.max(1)>=3).reshape(-1,128).sum(1)
            if name.startswith("twins"):
                alt,shadow,_ = ev.open_panel("joined",x,w)
                large = (u-l)>60
                # The exact same chosen point must now repeat a previously seen single event.
                gap = np.where(large,l,-1).max(1)-np.where(large,u,50000).min(1)
                eligible = ((seen&large).sum(1)==1)&((remain&large).sum(1)==1)
            for key,ix in actions.items():
                out = ev.read(stats,ix)
                info = dict(scene=name,rate=rate,policy=key)
                sends = out["sent"].reshape(-1,128).sum(1)
                assert (sends<=cap).all()
                if "matched" in key:
                    assert np.array_equal(sends,ref["sent"].reshape(-1,128).sum(1))
                witness = (ix>=5)&(depth[np.arange(len(ix)),np.maximum(0,ix-5)]>=3.)
                totals.append(dict(**info,**ev.compare(out,ref),cap=int(cap.sum()),
                        miss_l=orig["miss_l"],miss_s=orig["miss_s"],old_clean=orig["old_clean"],
                        fp_batches=int((out["normal"].reshape(-1,128).sum(1)>0).sum()),
                        vote8_batches=int((votes>=8).sum()),support=int(witness.sum()),
                        supported_fp=int((witness&(out["normal"]>0)).sum()),
                        supported_long=int((witness&(out["long"]>0)).sum())))
                if key==PICK and rate in (0,1,16,64,128):
                    ci.extend(intervals(info,x,out,ref,np.ones(len(x),bool)))
                if name.startswith("twins") and key in KEYS:
                    other = ev.read(shadow,ix)
                    for d in (4,15,60,240):
                        mask = eligible&(gap==d)
                        paid = (out["long"]>0)&mask
                        assert (other["repeat"][paid]>0).all()
                        details.append(dict(**info,gap=d,eligible=int(mask.sum()),
                             has_support=int((mask&(depth.max(1)>=3)).sum()),
                             paid=int(paid.sum()),paid_supported=int((paid&witness).sum()),
                             gain=int((paid&(ref["long"]==0)).sum()),
                             loss=int((mask&~paid&(ref["long"]>0)).sum()),
                             as_single_repeat=int(other["repeat"][paid].sum())))
    save("more",totals)
    save("more_gaps",details)
    save("more_intervals",ci)


if __name__=="__main__":
    main(Path(sys.argv[1]))
