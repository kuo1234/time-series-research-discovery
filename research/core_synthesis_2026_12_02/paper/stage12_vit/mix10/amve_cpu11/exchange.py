"""Additional fixed-seat controls. No truths or identifiers in the exchange."""
import policy as pol
from vision import np,POS,B,NEAR,VALLEY,REGION,CONTEXT


def experiments(h,z,batch,cuts,tag):
    bank,margin=pol.probe(h[:,3],z)
    cap=pol.quota(bank,batch)
    old=pol.top
    initial=np.where(bank,0,-1).astype(np.int8)
    first=z[:,0,:]
    trust=np.minimum(first[:,NEAR],first[:,VALLEY])
    unsupported=(first[:,CONTEXT]<.12)&(first[:,B]>=3.5)
    out={}
    for risk in (5,20):
        v=pol.table(z,tag.rsplit(".",1)[0]+"."+str(risk),cuts)
        pick=v.argmax(1)
        priority=v.max(1)
        for allow in ("link","veto"):
            for threshold in (.25,.5,.75,.90):
                name=f"{allow}.{threshold}.{risk}"
                donor=bank & (((first[:,REGION]>0)&(trust>=threshold)) |
                             (unsupported if allow=="veto" else False))
                strength=np.where((allow=="veto")&unsupported,2-first[:,CONTEXT],trust)
                for mode in ("cross","localfirst"):
                    # Replace only a proposed donor, otherwise preserve exact BANK location.
                    local=donor & (priority>0) & (pick>0) & (mode=="localfirst")
                    vacant=donor & ~local
                    possible=(~bank)&(priority>0)
                    n=np.minimum(pol.quota(vacant,batch),pol.quota(possible,batch))
                    pay=old(np.where(vacant,strength,pol.NEG),batch,n)
                    take=old(np.where(possible,priority,pol.NEG),batch,n)
                    assert (pay<=vacant).all() and (take<=possible).all()
                    a=np.where(take|local,pick,np.where(pay,-1,initial)).astype(np.int8)
                    out[mode+"."+name]=a
                out["save."+name]=np.where(vacant,-1,a).astype(np.int8)
    score=pol.table(z,tag,cuts)
    chosen=pol.allocate(score,batch,cap)
    left=cap-pol.quota(chosen>=0,batch)
    unused=bank&(chosen<0)
    for name,s in (("margin",margin),("trust",trust),("signal",first[:,CONTEXT])):
        fill=old(np.where(unused,s,pol.NEG),batch,left)
        assert (fill<=unused).all()
        out["fill_"+name]=np.where(fill,initial,chosen).astype(np.int8)
    for name,a in out.items():
        if not name.startswith("save."):
            assert (pol.quota(a>=0,batch)==cap).all()
    return out


def budget(h,z,batch,cuts,tag):
    m=pol.table(z,tag,cuts)
    admitted,margin=pol.probe(h[:,3],z)
    q=pol.quota(h[:,5],batch)
    for k in (1,2,5,10):
        cap=q*k//100
        for force in (0,1):
            a=pol.allocate(m,batch,cap,force)
            b=pol.allocate(margin[:,None],batch,cap,force)
            yield k,force,int(cap.sum()),a,b
