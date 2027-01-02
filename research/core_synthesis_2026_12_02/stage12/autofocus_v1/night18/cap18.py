"""Opening only. Extend the fixed-pool NIGHT16 MILP and verify actual witnesses."""
import sys,os,fcntl,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from host18 import H,Batch,m,np,read
from review_cases import Events,positions,single_thread,capacity16
from scipy.optimize import Bounds,LinearConstraint
from scipy.sparse import coo_matrix

def solve(e,pool,reference,keep,locked,fixed,known):
    starts=np.array(sorted(pool))
    points=np.array(positions(starts))
    assert 5<=len(starts)<=14 and min(np.diff(starts))>=61 and not e.block[points].any()
    must=e.hit(reference["marks"])-e.seen
    if keep!="all":
        must={t for t in must if keep=="long" and e.size[t]>=61}
    if not must<=e.hit(points):
        return dict(state="INFEASIBLE",missing=len(must-e.hit(points)))
    def verify(ws,marks):
        assert len(ws)==5 and len(marks)==25 and len(set(ws))==5
        assert set(locked)<=set(ws)<=set(pool) and set(fixed)<=set(marks)<=set(positions(ws))
        assert min(np.diff(sorted(marks)))>=3 and must<=e.hit(marks)
        return len(e.targets.intersection(marks))
    upper=min(25,len(e.targets.intersection(points)))
    if must<=e.hit(known["marks"]) and upper==len(e.targets.intersection(known["marks"])):
        return dict(state="OPTIMAL",value=verify(known["starts"],known["marks"]),gap=0,shortcut=1)
    n=len(starts)
    size=n+len(points)
    rr,cc,v,lo,hi=[],[],[],[],[]
    def add(cols,l,h,weight=None):
        rr.extend([len(lo)]*len(cols))
        cc.extend(cols)
        v.extend([1]*len(cols) if weight is None else weight)
        lo.append(l)
        hi.append(h)
    add(range(n),5,5)
    add(range(n,size),25,25)
    for t in locked:
        add([int(starts.searchsorted(t))],1,1)
    for t in fixed:
        add([n+int(points.searchsorted(t))],1,1)
    for i,p in enumerate(points):
        add([n+i,i//61],-np.inf,0,[1,-1])
        add(range(n+i,n+points.searchsorted(p+3)),0,1)
    for t in sorted(must):
        add(n+np.flatnonzero(e.ids[points]==t),1,np.inf)
    a=coo_matrix((v,(rr,cc)),shape=(len(lo),size)).tocsr()
    obj=np.array([0]*n+[-int(t in e.targets) for t in points])
    ans=single_thread(obj,integrality=np.ones(size),bounds=Bounds(0,1),
        constraints=LinearConstraint(a,lo,hi),options={"time_limit":60.,"mip_rel_gap":0.})
    if ans.status==2:
        return dict(state="INFEASIBLE",missing=0)
    if not ans.success:
        return dict(state="UNRESOLVED",upper=upper)
    z=np.rint(ans.x).astype(int)
    assert abs(ans.x-z).max()<1e-6 and min(z)==0 and max(z)==1 and ans.mip_gap<=1e-9
    val=verify(starts[z[:n]==1].tolist(),points[z[n:]==1].tolist())
    assert abs(val+ans.fun)<1e-6 and val<=upper
    return dict(state="OPTIMAL",value=val,gap=ans.mip_gap,shortcut=0)

def capacity(batch,k):
    d=batch.items[k]
    obj=batch.meta(k)
    c=obj["ctx"]
    boxes=obj["h"]["case"]["boxes"]
    first=read(m.B/d["lane"]/(k+".json"),d["meta"])["outside"]["first"]
    y=batch.labels(k)[0].astype(bool)
    e=Events(y,boxes,first,d["centers"])
    old=c["old"]
    pool=old+c["fresh"]
    ref=c["plans"]["W0_M0"]
    new=c["plans"]["W2_M1"]
    fixed=[t for t in ref["marks"] if any(l<=t<l+61 for l in old[:4])]
    out={}
    for keep in ("none","long","all"):
        for arm,options,locked,marks in (("ten",old,[],[]),("expanded",pool,[],[]),
                ("four",pool,old[:4],[]),("marks",pool,old[:4],fixed),("actual",new["starts"],[],[])):
            r=solve(e,options,ref,keep,locked,marks,new if arm=="actual" else ref)
            if arm=="ten":
                prior=batch.previous(k,"capacity")["data"]["CTX/5"]
                assert r["value"]==prior[keep] and r["state"]==prior[keep+"_status"]
            out[arm+"/"+keep]=r
        for a,b in (("expanded","ten"),("expanded","four"),("four","marks"),("four","actual")):
            x,z=[out[i+"/"+keep] for i in (a,b)]
            if "value" in z:
                assert x["value"]>=z["value"]
    for a in ("ten","expanded","four","marks","actual"):
        vals=[out[a+"/"+b].get("value",-1) for b in ("none","long","all")]
        assert vals==sorted(vals,reverse=True)
    return out

def worker(pin,job,fn):
    batch=Batch(pin)
    root=H/job
    root.mkdir(exist_ok=True)
    count=0
    for k in sorted(batch.keys,key=lambda k:-batch.items[k]["n"]):
        path=root/(k+".json")
        if path.exists():
            continue
        with path.with_suffix(".lock").open("a") as lock:
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if not path.exists():
                start=time.monotonic()
                batch.write(job,k,fn(batch,k),start)
                count+=1
    print("DONE",job,count)

if __name__=="__main__":
    assert __debug__
    os.umask(0o077)
    worker(sys.argv[1],"capacity",capacity)
