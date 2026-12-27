"""Post-hoc equal-cost stress of pre-existing readers on both panels. No threshold search."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import score as sc
import events as ev
import reserve as res
import additional as ad
import generate as gen
import policy as pol
import exchange as ex
from vision import np,prev,OUT


def run(work):
    cuts=prev.load((OUT/"cuts.json").read_bytes())
    pick=prev.load((OUT/"choice.json").read_bytes())["chosen"]
    results,full,conf=[],[],[]
    for panel in list(sc.cm.dc.TEST)+list(ad.PANELS)[1:]:
        second=panel in ad.PANELS
        h,z=(ad.load if second else gen.panel_data)(work,panel)
        batch=pol.batches(len(h),110022 if second else 110013)
        bank,margin=pol.probe(h[:,3],z)
        primary=pol.table(z,pick,cuts)[:,:5]
        area=pol.table(z,"region.area.0.20",cuts)[:,:5]
        reads={"BANK":margin[:,None],"primary":primary,"area":area,
               "weaker":np.minimum(primary,area),"stronger":np.maximum(primary,area)}
        actions={}
        for pct in (1,2,5,10):
            cap=pol.quota(h[:,5],batch)*pct//100
            for name,s in reads.items():
                actions[pct,name]=pol.allocate(s,batch,cap,True)
                assert np.array_equal(pol.quota(actions[pct,name]>=0,batch),cap)
        extra=ex.experiments(h,z,batch,cuts,pick)
        old,stats,info=ev.open_panel(panel,h,z)
        original=ev.read(stats,np.where(bank,0,-1))
        for k in ("localfirst.link.0.5.5","localfirst.link.0.5.20","fill_margin","save.link.0.75.5"):
            a=extra[k]
            t=ev.read(stats,a)
            full.append(dict(panel=panel,method=k,**ev.compare(t,original)))
        for (pct,key),a in actions.items():
            t=ev.read(stats,a)
            b=ev.read(stats,actions[pct,"BANK"])
            results.append(dict(panel=panel,pct=pct,method=key,**ev.compare(t,b)))
            if pct==5 and key!="BANK":
                for row in sc.intervals(panel,h,old,t,b,batch):
                    conf.append(dict(method=key,**row))
    ev.save("fixed",results)
    ev.save("fixed_intervals",conf)
    ev.save("exchange_recheck",full)


if __name__=="__main__":
    run(Path(sys.argv[1]))
