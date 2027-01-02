"""A21. Compare every mask directly to both references, retaining event evidence."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import eval21
from native21 import NEW,H,m,prev,shadow20,np,load,digest
from setup21 import blind18
import alarm19

MODES=("Bi","CAP240")
POLICIES=("0.1","0.01","0.001","points","boxes_points")
MAIN=("0.1","points")
ARMS=("M2","J14",*NEW)
FIELDS=(("contact","hit"),("peak","exact"),("raw","raw"))

def delta(t,base,v):
    out=alarm19.compare(t,base,v)
    gap=t.lo[1:]-t.hi[:-1]
    adjacent=(t.length[1:]<=60)&(t.length[:-1]<=60)
    for label,l,h in (("gap1",1,2),("gap2_4",2,5),("gap5_59",5,60),("gap60_239",60,240)):
        ix=adjacent&(gap>=l)&(gap<h)
        out["dense"][label+"_total"]=ix.sum()
        for name,key in FIELDS:
            def both(r):
                x=r[key]
                return (x[:-1]&x[1:])[ix]
            a,z=both(base),both(v)
            for tag,w in (("old",a),("new",z),("lost",a&~z),("gain",~a&z)):
                out["dense"][f"{name}_{label}_{tag}"]=w.sum()
    return out

def evidence(t,view):
    # The event index is its position in the ordered run list.
    out={k:np.flatnonzero(view[k]).tolist() for _,k in FIELDS}
    out["covered"]=view["covered"].tolist()
    out["boxes"]=blind18.rank17.runs(view["mask"]).tolist()
    assert sum(out["covered"])==int((t.y&view["mask"]).sum())
    return out

def analyze(y,centers,x,legacy=None):
    t=m.alarm13.Truth(y,centers)
    alarm,changes,trace,cross={},{},{},{}
    proof={a:[] for a in x}
    for mode in MODES:
        smooth={a:blind18.rank17.smooth(v,mode=="CAP240") for a,v in x.items()}
        b=smooth["M2"]
        orig=b>m.score14.threshold(b)
        for pol in POLICIES:
            views={}
            for a,v in x.items():
                score,mask,info=blind18.track(smooth[a],(b,orig),pol)
                w=info["weight"]
                assert pol=="boxes_points" or w==1
                raw=v if w==1 else x["M2"]+w*(v-x["M2"])
                view=views[a]=alarm19.measure(t,raw,score,mask)
                base=views["M2"]
                key=f"{mode}/{pol}/{a}"
                row=t.compare(base,view)
                for f in ("author_file","point_f1","one_file","max_gap_long","max_drop_fraction_long",
                          "max_lost_long","max_drop_points_long"):
                    row.pop(f)
                alarm[key]=dict(row,weight=w)
                if legacy is not None and a in ("J14","M2"):
                    assert alarm[key]==legacy[key]
                if pol in ("points","boxes_points"):
                    assert row["same_points"] and (pol=="points" or row["same_boxes"])
                if pol in MAIN:
                    proof[a].append(shadow20.cell(t,base,view))
                trace[key]=evidence(t,view)
                if a in ("P21","T21") and pol in MAIN:
                    for tag,raw2,z,u in (("fixed",x["M2"],b,base["mask"]),("peak",raw,score,base["mask"]),
                                         ("mask",x["M2"],b,mask),("both",raw,score,mask)):
                        alt=alarm19.measure(t,raw2,z,u)
                        r=t.compare(base,alt)
                        cross[key+"/"+tag]={f:r[f] for f in ("tp11","fp11","fn11","tp_points","normal",
                            "fn_points","points","boxes","empty","edges","missed","peak_hits","peak_normal")}
                        for name,field in FIELDS:
                            for g,ix in t.group.items():
                                cross[key+"/"+tag][name+"_"+g]=int((ix&alt[field]).sum())
            for a,v in views.items():
                for ref in ("M2","J14"):
                    d=delta(t,views[ref],v)
                    assert d["parent_edges"]["edges"]==alarm[f"{mode}/{pol}/{ref}"]["edges"]
                    assert d["parent_edges"]["lost_long"]>=d["gain_loss"]["lost_contact_long"]
                    changes[f"{mode}/{pol}/{a}/{ref}"]=d
    assert all(shadow20.admissible(proof["M2"]))
    return dict(alarm=alarm,delta=changes,trace=trace,cross=cross,proof=proof)

def setup(b):
    b.prior_alarm=load(prev.H/"alarm.json",b.ledger20["books"]["alarm"])["files"]

def inspect(b,k):
    y,_,x=m.arrays(k,b.items[k])
    z=b.ranks(k)
    x={a:x[a] if a in ("M2","J14") else z[a] for a in ARMS}
    assert all(digest(x[a])==b.host["files"][k]["pins"][a] for a in ("M2","J14"))
    legacy=load(prev.H/"alarm"/(k+".json"),b.prior_alarm[k])["data"]["alarm"]
    return analyze(y.astype(bool),b.items[k]["centers"],x,legacy)

if __name__=="__main__":
    eval21.run("alarm",inspect,*sys.argv[1:],setup=setup)
