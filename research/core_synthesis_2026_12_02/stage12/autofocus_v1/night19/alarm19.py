"""A19: fixed readout policies; score each event against M2 and J14 directly."""
import fcntl,os,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from native19 import H,Open,NEW,np,m,sha,old_receipt
from blind18 import rank17,track
from scipy.stats import rankdata
import attest17


def mapped(j,v):
    x=np.sort(j)
    u=np.interp(rankdata(v,method="average")-1,np.arange(len(j)),x)
    return u,dict(points=len(j),ties=len(j)-len(np.unique(v)),mapped_ties=len(j)-len(np.unique(u)),
                  histogram_changed=int((np.sort(u)!=x).sum()),histogram_l1=float(abs(np.sort(u)-x).sum()))


def parent_edges(t,base,view):
    l,r=rank17.runs(base["mask"]).T
    ev=np.repeat(np.arange(len(t.lo)),base["pieces"])
    box=np.arange(len(ev))+np.repeat(base["first"]-np.cumsum(base["pieces"])+base["pieces"],base["pieces"])
    lo=np.maximum(l[box],t.lo[ev])
    hi=np.minimum(r[box],t.hi[ev])
    cs=np.r_[0,view["mask"].cumsum()]
    kept=cs[hi]-cs[lo]
    long=t.length[ev]>=61
    assert np.all(hi>lo) and (hi-lo).sum()==base["covered"].sum()
    return dict(parents=len(l),edges=len(ev),original=(hi-lo).sum(),kept=kept.sum(),
                lost=(kept==0).sum(),shortened=(kept<hi-lo).sum(),long=long.sum(),
                lost_long=((kept==0)&long).sum(),shortened_long=((kept<hi-lo)&long).sum())


def measure(t,raw,score,mask):
    view=t.measure(score,mask)
    view["raw"]=t.measure(raw,mask)["exact"]
    return view


def compare(t,base,view):
    changes={}
    dense={"groups":len(t.dense)}
    for name,field in (("contact","hit"),("peak","exact"),("raw","raw")):
        x,z=base[field],view[field]
        for tag,group in t.group.items():
            changes[name+"_"+tag]=(z&group).sum()
            changes["lost_"+name+"_"+tag]=(x&~z&group).sum()
            changes["gain_"+name+"_"+tag]=(~x&z&group).sum()
        old=np.array([x[i:j+1].all() for i,j in t.dense],bool)
        new=np.array([z[i:j+1].all() for i,j in t.dense],bool)
        dense.update({name+"_old":old.sum(),name+"_new":new.sum(),name+"_lost":(old&~new).sum(),
                      name+"_gain":(~old&new).sum()})
    drop=(base["covered"]-view["covered"])[t.group["long"]]
    changes.update(less_long=(drop>0).sum(),drop_points_long=np.maximum(drop,0).sum(),
                   normal_drop=(~t.y&base["mask"]&~view["mask"]).sum(),
                   normal_add=(~t.y&~base["mask"]&view["mask"]).sum())
    return dict(gain_loss=changes,dense=dense,parent_edges=parent_edges(t,base,view))


def analyze(y,centers,old,new,legacy=None):
    t=m.alarm13.Truth(y,centers)
    curves={"M2":old["M2"],"J14":old["J14"],**new}
    histogram={}
    for a,v in new.items():
        curves["Q_"+a],histogram[a]=mapped(old["J14"],v)
    alarm,delta={},{}
    for mode in ("Bi","CAP240"):
        smooth={a:rank17.smooth(x,mode=="CAP240") for a,x in curves.items()}
        b=smooth["M2"]
        orig=b>m.score14.threshold(b)
        for p in ("0.1","0.01","0.001","points","boxes_points"):
            ref=orig if p in ("points","boxes_points") else b>m.score14.threshold(b,float(p))
            bases={"M2":measure(t,old["M2"],b,ref)}
            for a,v in curves.items():
                score,mask,info=track(smooth[a],(b,orig),p)
                w=info["weight"]
                raw=v if w==1 else old["M2"]+w*(v-old["M2"])
                view=measure(t,raw,score,mask)
                if a=="J14":
                    bases["J14"]=view
                key=f"{mode}/{p}/{a}"
                row=t.compare(bases["M2"],view)
                if a in ("M2","J14") and legacy is not None:
                    before=legacy[key]
                    assert all(row[k]==before[k] for k in row) and before["weight"]==w
                if p in ("points","boxes_points"):
                    assert row["same_points"] and (p=="points" or row["same_boxes"])
                for f in ("author_file","point_f1","one_file","max_gap_long","max_drop_fraction_long",
                          "max_lost_long","max_drop_points_long"):
                    row.pop(f)
                alarm[key]=dict(row,weight=w)
                for name,base in bases.items():
                    extra=compare(t,base,view)
                    if name=="M2":
                        assert extra["gain_loss"]["lost_contact_long"]==row["lost_long"]
                        assert extra["parent_edges"]["edges"]==alarm[f"{mode}/{p}/M2"]["edges"]
                    delta[key+"/"+name]=extra
    proof={a:attest17.trace(y,old["M2"],v) for a,v in new.items()}
    for a,cells in proof.items():
        for key,r in cells.items():
            item=delta[f"{key}/{a}/M2"]["gain_loss"]
            assert len(r["coverage_reduced"])==item["less_long"]
            for f,g in (("contact","contact"),("smooth","peak"),("raw","raw")):
                assert len(r[f]["lost_long"])==item[f"lost_{g}_long"]
    return dict(alarm=alarm,delta=delta,histogram=histogram,proof=proof)


def worker(pin):
    b=Open(pin)
    dest=H/"alarm"
    dest.mkdir(exist_ok=True)
    count=0
    for k in sorted(b.keys,key=lambda k:-b.items[k]["n"]):
        path=dest/(k+".json")
        if path.exists():
            continue
        with path.with_suffix(".lock").open("a") as lock:
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if path.exists():
                continue
            start=time.monotonic()
            y,_,old=m.arrays(k,b.items[k])
            legacy=old_receipt(b,b.ledger,k,"alarm")["alarm"]
            data=analyze(y.astype(bool),b.items[k]["centers"],old,b.predictions(k),legacy)
            m.prior.write(path,dict(pin=pin,key=k,code=sha(__file__),pred=b.blind[k]["pred"],
                                   data=data,seconds=time.monotonic()-start))
            count+=1
    print("DONE alarm",count)


if __name__=="__main__":
    assert __debug__
    os.umask(0o077)
    worker(sys.argv[1])
