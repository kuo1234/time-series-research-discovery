"""Independent CPU10 commitments and stress tests for batch and peer dependence."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import decide as dc
from vision import ten,prev,OUT,np,POS,B,atomic,pack,digest,candidate
from generate import panel_data,images,SETS,world
from events import save


def verify_old(work,prior):
    h,z=panel_data(work,"prior")
    record=[(r,v,n,d,k,pts,float(z[i,0,POS]),float(z[i,0,B]))
            for i,(r,v,n,d,k,m,*pts) in enumerate(h.tolist())]
    path=OUT/"legacy.json"
    if prior is not None:
        rows,p,q=ten.load_panel(prior,"new")
        original=[(r,v,n,d,locks[0][1],locks[0][0]+[-1]*(2-len(locks[0][0])),float(p[i,1,1]),float(q[i,1,1]))
                  for i,(r,v,n,d,locks) in enumerate(rows)]
        assert original==record
        atomic(path,pack(dict(source=digest((ten.OUT/"new.json").read_bytes()),count=len(original),
                              positions_and_scores=digest(pack(original))))+b"\n")
    result=prev.load(path.read_bytes())
    assert result["source"]==digest((ten.OUT/"new.json").read_bytes())
    assert len(record)==result["count"]==32768 and digest(pack(record))==result["positions_and_scores"]
    print("all CPU10 locations, old prefixes, noise groups and scores agree")


def sensitivity(work):
    cuts=dc.cuts(work)
    tag=prev.load((OUT/"choice.json").read_bytes())["chosen"]
    pol=dc.pol
    rows=[]
    for panel in dc.TEST:
        h,z=panel_data(work,panel)
        bank,_=pol.probe(h[:,3],z)
        vals=pol.table(z,tag,cuts)
        local=np.where(vals.max(1)>0,vals.argmax(1),-1)
        order=pol.batches(len(z))
        n=pol.quota(bank,order)
        paid=pol.allocate(vals,order,n,True)
        chosen=pol.allocate(vals,order,n)
        rng=np.random.default_rng(110017)
        trial=rng.choice(len(z),len(z),replace=True)
        alternate=pol.table(z[trial],tag,cuts)
        assert np.array_equal(alternate,vals[trial])
        assert np.array_equal(np.where(alternate.max(1)>0,alternate.argmax(1),-1),local[trial])
        for method in ("identity","shuffle","companions"):
            batch=order if method=="identity" else order[:,::-1] if method=="shuffle" else pol.batches(len(z),110018)
            cap=pol.quota(bank,batch)
            assert cap.sum()==n.sum()
            act=pol.allocate(vals,batch,cap)
            alt=pol.allocate(vals,batch,cap,True)
            if method=="identity":
                assert np.array_equal(act,chosen)
            rows.append(dict(panel=panel,method=method,versions=len(z),coupled_changes=int((act!=chosen).sum()),
                         paid_changes=int((alt!=paid).sum()),local_changes=0,at_cap=int((pol.quota(act>=0,batch)==cap).sum()),
                         limited=int(((act<0)&(local>=0)).sum()),batches=len(batch),capacity=int(cap.sum())))
    save("companions",rows)


if __name__=="__main__":
    verify_old(Path(sys.argv[1]),Path(sys.argv[2]) if len(sys.argv)>2 else None)
    sensitivity(Path(sys.argv[1]))
