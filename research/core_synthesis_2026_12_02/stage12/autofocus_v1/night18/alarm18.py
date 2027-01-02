"""Post-opening alarm proof, fixed parent attribution and graph decomposition."""
import sys,os
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
from cap18 import worker,m,np
from blind18 import rank17,track,NEW
import attest17

def graph(t,a,b):
    nodes=sorted((l,r,i) for i,row in enumerate((a,b)) for l,r in rank17.runs(row["mask"]))
    parts=[]
    end=-1
    for l,r,i in nodes:
        if l>=end:
            parts.append([[],[]])
        parts[-1][i].append((l,r))
        end=max(r,end)
    out=Counter(old_boxes=len(a["peaks"]),new_boxes=len(b["peaks"]),
        old_empty=int((a["degree"]==0).sum()),new_empty=int((b["degree"]==0).sum()),
        lost_last=int((a["hit"]&~b["hit"]).sum()),new_event=int((b["hit"]&~a["hit"]).sum()),
        extra_fragments=int(((b["pieces"]>a["pieces"])&a["hit"]).sum()),
        normal_add=int((~t.y&b["mask"]&~a["mask"]).sum()),normal_drop=int((~t.y&a["mask"]&~b["mask"]).sum()),
        reduced=int((b["covered"]<a["covered"]).sum()),increased=int((b["covered"]>a["covered"]).sum()))
    for x,y in parts:
        tag="g"+str(min(2,len(x)))+str(min(2,len(y)))
        out[tag]+=1
        out[tag+"_empty"]+=int(not any(t.y[l:r].any() for l,r in x+y))
        out[tag+"_before"]+=len(x)
        out[tag+"_after"]+=len(y)
    return out

def cross(t,b,v,orig,mask):
    out={}
    for tag,z in (("old",b),("new",v)):
        for name,view in (("old",orig),("new",mask)):
            p=t.measure(z,view)["exact"]
            for g,group in t.group.items():
                out[name+"_mask_"+tag+"_score_"+g]=int((group&p).sum())
    return out

def restore(boxes,n):
    m=np.zeros(n,bool)
    for l,r in boxes:
        m[l:r]=True
    assert rank17.runs(m).tolist()==boxes
    return m

def analyze(batch,k):
    d=batch.items[k]
    y,_,old=m.arrays(k,d)
    y=y.astype(bool)
    curves=dict(M2=old["M2"],J14=old["J14"],**batch.new(k))
    t=m.alarm13.Truth(y,d["centers"])
    plans=batch.meta(k)["alarm"]
    legacy=batch.previous(k,"alarm")["data"]["alarm"]
    alarm,components,peaks,trim={},{},{},{}
    fixed={}
    for mode in ("Bi","CAP240"):
        b=rank17.smooth(curves["M2"],mode=="CAP240")
        fixed[mode]=t.measure(b,b>m.score14.threshold(b))
        orig=fixed[mode]["mask"]
        for a,raw in curves.items():
            z=rank17.smooth(raw,mode=="CAP240")
            for p in ("0.1","0.01","0.001","points","boxes_points"):
                key=f"{mode}/{p}/{a}"
                score,mask,info=track(z,(b,orig),p)
                assert info==plans[key]
                ref=orig if p in ("points","boxes_points") else b>m.score14.threshold(b,float(p))
                before=t.measure(b,ref)
                after=t.measure(score,mask)
                row=t.compare(before,after)
                weight=info["weight"]
                if a in ("M2","J14"):
                    assert dict(row,weight=weight)==legacy[key+"/M2"]
                if p in ("points","boxes_points"):
                    assert row["same_points"] and (p=="points" or row["same_boxes"])
                adjusted=raw if weight==1 else curves["M2"]+weight*(raw-curves["M2"])
                raw0=t.measure(curves["M2"],ref)["exact"]
                raw1=t.measure(adjusted,mask)["exact"]
                for g,group in t.group.items():
                    row["lost_raw_"+g]=int((group&raw0&~raw1).sum())
                    row["gain_raw_"+g]=int((group&raw1&~raw0).sum())
                    row["raw_"+g]=int((group&raw1).sum())
                for tag,x,z1 in (("contact",before["hit"],after["hit"]),("peak",before["exact"],after["exact"]),("raw",raw0,raw1)):
                    row["dense_lost_"+tag]=sum(int(x[l:r+1].all() and not z1[l:r+1].all()) for l,r in t.dense)
                row.update(weight=weight,threshold=info["cut"],normal_add=int((mask&~ref&~y).sum()),
                    normal_drop=int((ref&~mask&~y).sum()))
                alarm[key]=row
                components[key]=graph(t,before,after)
                peaks[key]={"smooth_"+f:u for f,u in cross(t,b,score,ref,mask).items()}
                peaks[key].update({"raw_"+f:u for f,u in cross(t,curves["M2"],adjusted,ref,mask).items()})
        for arm in ("trim","opposite"):
            mask=restore(plans[mode][arm],len(y))
            assert not (mask&~orig).any() and rank17.covers(orig,mask)
            row=t.compare(fixed[mode],t.measure(b,mask))
            assert not row["lost_long"]
            row.update(plans[mode]["counts"])
            row["removed"]=int(orig.sum()-mask.sum())
            row["normal_removed"]=int((orig&~mask&~y).sum())
            bound=0
            for l,r in rank17.runs(orig):
                limit=min(5,(r-l)//10)
                bound+=int((~y[l:l+limit]).sum()+(~y[r-limit:r]).sum())
            row["normal_upper"]=bound
            assert row["normal_removed"]<=bound
            trim[mode+"/"+arm]=row
        assert trim[mode+"/trim"]["removed"]==trim[mode+"/opposite"]["removed"]
    components["Bi_CAP/0.1/M2"]=graph(t,fixed["Bi"],fixed["CAP240"])
    proof={a:attest17.trace(y,curves["M2"],curves[a]) for a in ("R18","R18_BAND")}
    for a,values in proof.items():
        for key,r in values.items():
            row=alarm[key+"/"+a]
            assert len(r["coverage_reduced"])==row["less_long"]
            for field,col in (("contact","lost_long"),("smooth","lost_peak_long"),("raw","lost_raw_long")):
                assert len(r[field]["lost_long"])==row[col]
    return dict(alarm=alarm,components=components,peak_cross=peaks,trim=trim,proof=proof)

if __name__=="__main__":
    assert __debug__
    os.umask(0o077)
    worker(sys.argv[1],"alarm",analyze)
