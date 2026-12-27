"""Evaluation only. Labels are opened after sealed position hashes match."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import generate as gen
from vision import (np,POS,rules,digest,pack,OUT,atomic)
from generate import world
import csv
import io


def save(key,records):
    f=io.StringIO()
    w=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(records)
    atomic(OUT/(key+".csv"),f.getvalue().encode())


def truth(panel,r,v):
    if panel.startswith("twins"):
        n,a,b,s=gen.pair_layout(r,v//4)
        return n,([] if v%4==0 else ([s] if v%4>1 else [])+[a,b])
    return world.events(int(r),int(v))


def open_panel(panel,h,z):
    n=len(h)
    l=np.full((n,4),20000,int)
    u=l.copy()
    for i,(r,v,size,*_) in enumerate(h):
        k,events=truth(panel,int(r),int(v))
        assert k==size
        for j,(left,right) in enumerate(events):
            l[i,j],u[i,j]=left,right
    valid=u>l
    outside=valid.copy()
    for a,b in world.BOX:
        outside &= (l>=b)|(u<=a)
    fixed=np.column_stack((np.tile(world.D,(n,1)),h[:,6:]))
    hit=(l[:,None,:]<=fixed[:,:,None]) & (fixed[:,:,None]<u[:,None,:])
    seen=hit.any(1)
    remain=outside & ~seen
    w=u-l
    long=w>60
    prior_short=seen & ~long
    clean=~valid.any(1)
    old=dict(versions=n,clean=int(clean.sum()),centers=int((fixed>=0).sum()),
             windows=int(h[:,5].sum()),old_s=int(prior_short.sum()),old_i=int((seen&(w==1)).sum()),
             old_l=int((seen&long).sum()),miss_s=int((remain&~long).sum()),
             miss_l=int((remain&long).sum()),miss_i=int((remain&(w==1)).sum()),
             old_clean=int((clean&(h[:,5]>0)).sum()))
    c=z[:,:,POS].astype(int)
    touch=(l[:,None,:]<=c[:,:,None]) & (c[:,:,None]<u[:,None,:])
    assert (touch.sum(2)<=1).all()
    new=touch&remain[:,None,:]
    overlap=np.maximum(0,np.minimum(c[:,:,None]+3,u[:,None,:])-np.maximum(c[:,:,None]-2,l[:,None,:])).sum(2)
    existing=hit[:,2:,:]
    origin=(np.arange(2)[None,:]<h[:,4,None])[:,:,None]
    previous_long=(existing&origin).any(1)
    previous_short=(existing&~origin).any(1)
    stats=dict(sent=c>=0,normal=(c>=0)&~touch.any(2),empty=(c>=0)&(overlap==0),
               normal5=np.where(c>=0,5-overlap,0),clean_active=clean[:,None]&(c>=0),
               silent=(clean&(h[:,5]==0))[:,None]&(c>=0),
               repeat=(touch&seen[:,None,:]).any(2),
               repeat_short_only=(touch&(previous_short&~previous_long)[:,None,:]).any(2),
               spill=(touch&(~seen&~outside)[:,None,:]).any(2),
               long=(new&long[:,None,:]).any(2),short=(new&~long[:,None,:]).any(2),
               single=(new&(w==1)[:,None,:]).any(2),
               event=np.where(touch.any(2),touch.argmax(2),-1),position=c)
    assert np.all(stats["sent"].astype(int)==sum(stats[k].astype(int) for k in
                  ("normal","repeat","spill","long","short")))
    return old,stats,(l,u,seen,remain)


def read(stats,ix):
    rows=np.arange(len(ix))
    return {k:np.where(ix>=0,v[rows,ix],-1 if k in ("event","position") else 0) for k,v in stats.items()}


def counts(t):
    r={k:int(v.sum()) for k,v in t.items() if k not in ("position","event")}
    assert r["sent"]==sum(r[k] for k in ("repeat","long","short","normal","spill"))
    return r


def compare(t,base):
    result=counts(t)
    matches=t["event"]==base["event"]
    for k in ("long","short","single"):
        same=int((matches&(t[k]>0)&(base[k]>0)).sum())
        result["gain_"+k]=result[k]-same
        result["loss_"+k]=int(base[k].sum())-same
    result["new_fp"]=int(((t["normal"]>0)&(base["normal"]==0)).sum())
    return result
