"""Post-opening diagnostics. Event identities never leave the scoring host."""
import numpy as np
from bind17 import B,H,read,NEW,s
from review_cases import Events,limits
from evidence16 import alarms
from post17 import outside_audit,rank_audit,BASE,EXT
from rank17 import mid,runs,smooth
import alarm13,score14
from score17 import record


def funnel(e,ref,f,ink,step):
    marks=sorted(ref["marks"])
    was=e.hit(marks)-e.seen
    out=dict(swapped=int(step is not None))
    for tag in ("geometry","keep_long","keep_all","keep_all_from_normal"):
        for stage in ("possible","visual","chosen"):
            out[tag+"_"+stage]=0
    for l in ref["starts"]:
        group=[p for p in marks if l<=p<l+61]
        for drop in group[1:-1]:
            other=[p for p in marks if p!=drop]
            lost=was-e.hit(other)
            if any(e.size[t]==1 for t in lost):
                continue
            tags=["geometry"]
            if not any(e.size[t]>=61 for t in lost):
                tags.append("keep_long")
            if not lost:
                tags.append("keep_all")
                if not e.y[drop]:
                    tags.append("keep_all_from_normal")
            for p in (e.targets-set(marks)).intersection(range(l,l+61)):
                if any(abs(p-q)<3 for q in other):
                    continue
                for tag in tags:
                    out[tag+"_possible"]=1
                    if f[drop]<.75 and f[p]>=.95 and ink[p]>=.90 and ink[p]+.05>=ink[drop]:
                        out[tag+"_visual"]=1
                        if step and step["drop"]==drop and step["add"]==p:
                            out[tag+"_chosen"]=1
    return out


def locate(k,d,e,x,plan,legacy):
    old=plan["output"]
    new=read(H/"loc"/(k+".json"),d["loc"]["meta"])["outside"]
    rows,upper=outside_audit(e,old,new)
    assert len(rows)==21 and len(legacy)==12 and all(rows[t]==v for t,v in legacy.items())
    f=np.minimum(mid(x["fine"]),mid(x["local"]))
    ink=mid(x["ink"])
    dense,swap={},{}
    empty=dict(starts=[],marks=[])
    for i in (1,3,5):
        ref=old.get(f"CTX/{i}",empty)
        r=funnel(e,ref,f,ink,new[f"C17/{i}"]["step"])
        assert all(r[a+"_possible"]==b for a,b in upper[i].items())
        assert r["geometry_chosen"]==max(0,rows[f"C17/{i}"]["single"]-rows[f"CTX/{i}"]["single"])
        swap[str(i)]=r
    for key,row in rows.items():
        ref="CTX/"+key.split("/")[1]
        spec=new.get(key,old.get(key,empty))
        for prefix in ("","visible_"):
            for group in ("single","short2","long"):
                assert row[prefix+group]-rows[ref][prefix+group]==row[prefix+"gain_"+group]-row[prefix+"lost_"+group]
        for kind,groups in e.groups.items():
            z=e.dense(kind,spec)
            before,after=[e.initial|e.hit(v["marks"]) for v in (old.get(ref,empty),spec)]
            z["lost_full"]=z["gain_full"]=z["lost_any"]=z["gain_any"]=0
            for group in groups:
                ids=set(e.ids[group])
                for name,test in (("full",ids.issubset),("any",lambda a:bool(a&ids))):
                    z["lost_"+name]+=int(test(before) and not test(after))
                    z["gain_"+name]+=int(test(after) and not test(before))
            dense[key+"/"+kind]=z
    return dict(outside=rows,dense=dense,swap=swap,targets=len(e.targets))


def cross(truth,curves,rows):
    out={}
    for mode in ("Bi","CAP240"):
        m=curves["M2"]
        b=smooth(m,mode=="CAP240")
        cut=score14.threshold(b)
        fixed=b>cut
        n=int(fixed.sum())
        boxes=len(runs(fixed))
        for policy in ("0.1","points","boxes_points"):
            orig=fixed if policy=="0.1" else alarm13.top(b,n)
            assert np.array_equal(orig,fixed)
            before=truth.measure(b,orig)
            raw0=truth.measure(m,orig)["exact"]
            for a,v in curves.items():
                h=smooth(v,mode=="CAP240")
                mask=h>score14.threshold(h) if policy=="0.1" else alarm13.top(h,n)
                key=f"{mode}/{policy}/{a}"
                base=rows[key+"/M2"]
                if policy=="boxes_points":
                    h,mask,w=alarm13.equal_boxes(b,h,mask,n,boxes)
                    assert w==base["weight"]
                    v=m+w*(v-m) if w!=1 else v
                after=truth.measure(h,mask)
                assert truth.compare(before,after)=={k:t for k,t in base.items() if k!="weight"}
                raw=truth.measure(v,mask)
                z=dict(same_peak=int((raw["peaks"]==after["peaks"]).sum()),boxes=len(raw["peaks"]))
                variants=dict(old_old=before,old_new=truth.measure(h,orig),new_old=truth.measure(b,mask),
                    new_new=after,raw_old_old=truth.measure(m,orig),raw_old_new=truth.measure(v,orig),
                    raw_new_old=truth.measure(m,mask),raw_new_new=raw,locked=truth.measure(h,h>cut))
                for group,g in truth.group.items():
                    for tag,t in variants.items():
                        z[tag+"_"+group]=int((g&t["exact"]).sum())
                    for tag,t in dict(lost_raw=raw0&~raw["exact"],gain_raw=raw["exact"]&~raw0,
                        reduced=after["covered"]<before["covered"],locked_hit=variants["locked"]["hit"],
                        gone=~after["hit"],neither=after["hit"]&~after["exact"]&~raw["exact"],
                        smooth_only=~after["exact"]&raw["exact"],raw_only=after["exact"]&~raw["exact"]).items():
                        if tag in ("gone","neither","smooth_only","raw_only"):
                            t=t&(before["exact"]|raw0)
                        z[tag+"_"+group]=int((g&t).sum())
                out[key]=z
    return out


def oracle(k,pin,y,curves):
    vals={a:v["metrics"]["VUS-PR"] for a,v in record("native",k,pin)["data"].items()}
    led,ceilings=rank_audit(y,curves,vals)
    union=tuple(dict.fromkeys(("M2",)+BASE+EXT))
    pools=dict(old=("M2",)+BASE,new=("M2",)+EXT,union=union,extended=union+tuple(a for a in NEW if a!="R17_SHIFT"))
    for policy,tables in ceilings.items():
        for name,table in tables.items():
            feasible=list(pools[name])
            for level,row in table.items():
                def valid(a):
                    for key,r in led[a].items():
                        if policy=="fixed" and key.endswith("points"):
                            continue
                        if level=="coverage" and r["coverage_reduced"]:
                            return False
                        if level in ("contact","smooth","raw") and r[level]["lost_long"]:
                            return False
                    return True
                feasible=list(filter(valid,feasible))
                best=sorted(feasible,key=vals.get,reverse=True)
                assert "M2" in best and len(best)==row["eligible"] and best[0]==row["winner"]
                row.update(gap=vals[best[0]]-vals[best[1]] if len(best)>1 else None,
                           without_m2=max((vals[a] for a in best if a!="M2"),default=vals["M2"]))
    return dict(led=led,ceilings=ceilings)


def run(job,k,d,y,curves,pin):
    if job=="oracle":
        return oracle(k,pin,y,curves)
    with np.load(s.check(B/"visual"/(k+".npz"),d["visual"])) as z:
        x=dict(z)
    boxes=x["boxes"]
    assert np.array_equal(curves["M2"],x["d"])
    plan=read(B/d["lane"]/(k+".json"),d["meta"])["outside"]
    if job=="capacity":
        return {f"{arm}/{i}":limits(y,boxes,plan["first"],plan.get("pools",{}).get(arm,[]),
            plan["output"].get(f"CTX/{i}",dict(starts=[],marks=[])),x["ink"]) for arm in ("CTX","B16") for i in (1,3,5)}
    legacy=read(B/"alarm"/(k+".json"),d["alarm"])["data"]
    if job=="locate":
        return locate(k,d,Events(y,boxes,plan["first"],d["centers"]),x,plan,legacy["outside"])
    assert job=="alarm"
    t=alarm13.Truth(y,d["centers"])
    rows=alarms(curves,t,alarm13,score14.threshold)
    assert len(rows)==720 and len(legacy["alarm"])==510 and all(rows[key]==r for key,r in legacy["alarm"].items())
    b=smooth(curves["M2"],False)
    assert np.array_equal(runs(b>score14.threshold(b)),np.asarray(boxes).reshape(-1,2))
    return dict(alarm=rows,cross=cross(t,curves,rows))
