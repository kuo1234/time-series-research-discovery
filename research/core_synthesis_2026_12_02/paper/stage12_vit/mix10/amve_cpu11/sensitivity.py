"""Robustness of the opened, selected (long-only) threshold to its normal sample."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import decide as dc
import events as ev
from vision import np,OUT,prev
from decide import pol,gen


def main(work):
    name=prev.load((OUT/"choice.json").read_bytes())["chosen"]
    assert name=="region.both.0.20"
    _,cal=gen.panel_data(work,"cal")
    raw=np.round(pol.scores(cal,"region","both",0)[:,:5].max(1),8)
    rng=np.random.default_rng(110023)
    n=2000
    thresholds=np.array([pol.threshold(rng.choice(raw,len(raw)),20) for j in range(n)])
    out=[]
    for panel in ("fresh","gain","wide","echo","reverse","twins","twinsgain"):
        h,z=gen.panel_data(work,panel)
        batch=pol.batches(len(h))
        keep,_=pol.probe(h[:,3],z)
        fee=pol.quota(keep,batch)
        scan=np.round(pol.scores(z,"region","both",0)[:,:5],8)
        merit=scan.max(1)
        # Threshold is shared across all long candidates. Rank within each batch is fixed.
        valid=pol.top(merit,batch,fee)
        chosen=np.where(valid&(merit>dc.cuts(work)["region.both.20"][0]),scan.argmax(1),-1)
        original=pol.allocate(pol.table(z,name,dc.cuts(work)),batch,fee)
        assert np.array_equal(chosen,original)
        old,st,_=ev.open_panel(panel,h,z)
        bank=ev.read(st,np.where(keep,0,-1))
        hit=ev.read(st,np.where(valid,scan.argmax(1),-1))
        groups=len(h)//64
        weights=rng.multinomial(groups,np.full(groups,1/groups),size=n)
        for key in ("long","short","repeat","normal","normal5","silent"):
            result=np.empty(n)
            for start in range(0,n,80):
                chunk=slice(start,start+80)
                diff=(merit>thresholds[chunk,None])*hit[key].astype(np.int8)-bank[key].astype(np.int8)
                result[chunk]=(diff.reshape(-1,groups,64).sum(2)*weights[chunk]).sum(1)
            lo,mid,hi=np.quantile(result,[.025,.5,.975])
            out.append(dict(panel=panel,metric=key,low=lo,median=mid,high=hi,
                            down=int((result<0).sum()),flat=int((result==0).sum()),up=int((result>0).sum())))
    ev.save("joint",out)


if __name__=="__main__":
    main(Path(sys.argv[1]))
