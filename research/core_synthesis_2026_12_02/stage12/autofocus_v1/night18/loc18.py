"""Private geometric audit of C18 and the separately paid H18 slates."""
import os,sys
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
from cap18 import Events,positions,worker,m,read,np
from blind18 import bridge18
import open18

def groups(e):
    out={name:[set(e.ids[g]) for g in rows] for name,rows in e.groups.items()}
    out.update({a:[] for a in ("gap1","gap2_4","gap5_59","gap60_239")})
    runs=m.alarm13.runs(e.y)
    for i,((l,r),(a,b)) in enumerate(zip(runs,runs[1:])):
        if max(r-l,b-a)>60 or a-r>=240:
            continue
        name="gap1" if a-r==1 else "gap2_4" if a-r<5 else "gap5_59" if a-r<60 else "gap60_239"
        out[name].append({i+1,i+2})
    return out

def dense(groups,before,hit):
    out={}
    for name,events in groups.items():
        old={i for i,g in enumerate(events) if g<=before}
        curr={i for i,g in enumerate(events) if g<=hit}
        out[name]=dict(groups=len(events),any_hit=sum(bool(g&hit) for g in events),
                       old_full=len(old),full=len(curr),gain_full=len(curr-old),lost_full=len(old-curr))
    return out

def edges(e,windows,points):
    return {(l,r,int(e.ids[p])) for l,r in windows for p in points if l<=p<r and e.ids[p] and e.size[e.ids[p]]>=61}

def handoff(e,meta,d0,group):
    h=meta["h"]
    case=h["case"]
    peaks=h["peaks"]
    parents=case["boxes"]
    old=case["keep"]
    assert set(old)==set(d0+case["anchors"]+meta["ctx"]["plans"]["W0_M0"]["marks"])
    assert peaks["raw"]==case["anchors"] and h["seal"]==bridge18.seal(case)
    cells=open18.cells(len(e.y),m.alarm13.runs(e.y),d0,peaks["raw"],peaks["smooth"],old)
    assert sum(cells.values())==len(e.size)-1
    first=case["options"][:1]
    choices=[r[a] for r in first for a in ("stay","other")]
    pool=[p for row in case["options"] for p,_ in row["pool"]]
    first_pool=[p for row in first for p,_ in row["pool"]]
    all_peaks=set(t for seq in peaks.values() for t in seq)
    near=lambda anchors:{a+j for a in anchors for j in range(-2,3)}
    blocked=near(old)
    legal=sorted(all_peaks-blocked)
    assert set(choices)<=set(first_pool)<=set(pool)<=set(legal)
    retained=e.hit(old)
    base_edges=edges(e,parents,old)
    funnel={}
    for stage,pts in dict(all=all_peaks,legal=legal,dual=pool,first=first_pool,
            offered=choices,sent=[],parsed=[],switched=[],final=choices[:1]).items():
        hit=e.hit(list(pts))-retained
        funnel[stage]=dict(candidates=len(pts),eligible=int(bool(pts)),new=len(hit),
            p0_blocked=len(set(pts)&near(case["anchors"])),d0_blocked=len(set(pts)&near(d0)),**e.types(hit))
    def option(p):
        hit=set() if p is None else e.hit([p])
        pairs=set() if p is None else edges(e,parents,[p])-base_edges
        return hit-retained,pairs,int(p is not None and not hit)
    stay=choices[0] if choices else None
    was,keep_edges,_=option(stay)
    ceiling={}
    for stage,pts in dict(all_legal=legal,dual=pool,first=first_pool,offered=choices,sendable=choices).items():
        for protect in ("free","long","all"):
            options=[]
            for p in [None,*pts]:
                ids,ep,normal=option(p)
                if protect!="free" and (not keep_edges<=ep or any(e.size[t]>=61 for t in was-ids)):
                    continue
                if protect=="all" and not was<=ids:
                    continue
                options.append(dict(e.types(ids),new=len(ids),normal=normal,paid=int(p is not None)))
            assert options
            best=max(options,key=lambda r:(r["new"],r["single"],r["short2"],-r["normal"]))
            ceiling[stage+"/"+protect]=dict(**{"max_"+a:max(z[a] for z in options)
                 for a in ("single","short2","long","new")},min_normal=min(z["normal"] for z in options),
                 **{"joint_"+a:v for a,v in best.items()},witness=1)
    results={}
    for a in ("stay","other"):
        p=first[0][a] if first else None
        if p is not None:
            assert bridge18.apply(case,a,h["seal"])==sorted(old+[p])
        ids,ep,normal=option(p)
        seen=int(p is not None and e.ids[p] in retained)
        assert normal+seen+len(ids)==case["k"]
        second=int(bool(ids) and e.y[first[0]["anchor"]])
        results[a]=dict(paid=case["k"],normal=normal,repeat=seen,new=len(ids),first=len(ids)-second,
            second=second,lost_edges=len(keep_edges-ep),gain_edges=len(ep-keep_edges),
            near_miss=int(p is not None and not e.y[p] and e.y[max(0,p-2):p+3].any()),
            visible=len(e.hit(list(range(first[0]["lo"],first[0]["hi"])))-retained) if first else 0,
            **e.types(ids),**e.types(was-ids,"lost_"),**e.types(ids-was,"gain_"))
        results[a]["dense"]=dense(group,retained|was,retained|ids)
    return dict(cells={"/".join(k):v for k,v in cells.items()},funnel=funnel,ceiling=ceiling,handoff=results)

def locate(batch,k):
    d=batch.items[k]
    obj=batch.meta(k)
    c=obj["ctx"]
    boxes=obj["h"]["case"]["boxes"]
    prior=read(m.B/d["lane"]/(k+".json"),d["meta"])["outside"]
    y=batch.labels(k)[0].astype(bool)
    e=Events(y,boxes,prior["first"],d["centers"])
    group=groups(e)
    out=handoff(e,obj,d["centers"],group)
    ref=c["plans"]["W0_M0"]
    assert ref==prior["output"]["CTX/5"]
    base=e.hit(ref["marks"])-e.seen
    before=e.hit(positions(ref["starts"]))-e.seen
    def links(spec):
        return edges(e,[(l,l+61) for l in spec["starts"]],spec["marks"])
    def state(spec):
        exact=e.targets.intersection(spec["marks"])
        seen=e.targets.intersection(positions(spec["starts"]))
        return dict(outside=e.targets-seen,visible=seen-exact,exact=exact)
    old=state(ref)
    data={}
    for a,spec in c["plans"].items():
        z=e.measure(spec)
        if a=="W0_M0":
            legacy=batch.previous(k,"locate")["data"]["outside"]["CTX/5"]
            assert all(legacy[f]==z[f] for f in ("single","normal","paid","repeat_global","new","visible_single"))
        hit=e.hit(spec["marks"])-e.seen
        cover=e.hit(positions(spec["starts"]))-e.seen
        name=a.split("_")[0]
        extra=c["controls"].get(name,c["fresh"] if name=="W2" else [])
        selected=c["old"]+extra
        z.update(targets=len(e.targets),positive=int(bool(e.targets)),pool=len(e.targets.intersection(positions(selected))),
            changed_window=int(ref["starts"]!=spec["starts"]),changed_marks=int(set(ref["marks"])!=set(spec["marks"])),
            added_windows=len(extra),missing_controls=len(c["fresh"])-len(extra) if name in c["controls"] else 0,
            lost_long_edges=len(links(ref)-links(spec)),gain_long_edges=len(links(spec)-links(ref)),
            **e.types(hit-base,"gain_"),**e.types(base-hit,"lost_"),
            **e.types(cover-before,"gain_visible_"),**e.types(before-cover,"lost_visible_"))
        flow={i+"_to_"+j:len(xs&ys) for i,xs in old.items() for j,ys in state(spec).items()}
        assert sum(flow.values())==z["targets"] and z["paid"]==z["normal"]+z["repeat_global"]+z["new"]==25
        data[a]=dict(metrics=z,flow=flow,dense=dense(group,e.initial|e.hit(ref["marks"]),e.initial|e.hit(spec["marks"])))
    return dict(outside=data,**out)

if __name__=="__main__":
    assert __debug__
    os.umask(0o077)
    worker(sys.argv[1],"loc",locate)
