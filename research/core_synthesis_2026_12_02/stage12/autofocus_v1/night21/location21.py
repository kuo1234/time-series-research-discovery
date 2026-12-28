"""L21. Keep actual payments, visible candidates, and supplemental payments separate."""
from pathlib import Path
import sys,math
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common21 import H,loc,np,load
from setup21 import loc18,blind18
import eval21,post21

def visible(e,starts):
    return e.targets.intersection(loc18.positions(starts))

def edges(e,r):
    return loc18.edges(e,[(a,a+61) for a in r["starts"]],r["marks"])

def group_counts(groups,old,new):
    return {f"{g}_{f}":n for g,d in loc18.dense(groups,old,new).items() for f,n in d.items()}

def tolerances(points,targets):
    pts=np.array(sorted(points))
    goals=np.array(sorted(targets))
    out={}
    for t in (0,1,2):
        out[f"within{t}"]=int((pts.searchsorted(goals+t,side="right")>pts.searchsorted(goals-t)).sum())
    return out

def measure(e,o,r,d0,groups):
    b,z=e.measure(o),e.measure(r)
    old,hit=e.hit(o["marks"]),e.hit(r["marks"])
    p,q=edges(e,o),edges(e,r)
    base=visible(e,o["starts"])
    exact=e.targets.intersection(o["marks"])
    take=e.targets.intersection(r["marks"])
    now=visible(e,r["starts"])
    z.update(targets=len(e.targets),target_file=int(bool(e.targets)),visible_miss=len(base-exact),
             invisible=len(e.targets-base),recovered=len(take&base-exact),newly_seen=len(take-base),
             normal_more=int(z["normal"]>b["normal"]),repeat_more=int(z["repeat_global"]>b["repeat_global"]),
             normal_delta=z["normal"]-b["normal"],repeat_delta=z["repeat_global"]-b["repeat_global"],
             changed=int(set(o["marks"])!=set(r["marks"])),edits=len(set(r["marks"])-set(o["marks"])),
             long_edges=len(p),lost_long_edges=len(p-q),gain_long_edges=len(q-p),
             **tolerances(r["marks"],e.targets),**e.types(hit-old,"gain_"),**e.types(old-hit,"lost_"),
             **e.types(old-hit-e.initial,"d0_lost_"),**e.types(hit-old-e.initial,"d0_gain_"),
             **e.types(old-hit-e.seen,"outside_lost_"),**e.types(hit-old-e.seen,"outside_gain_"),
             **group_counts(groups,e.initial|old,e.initial|hit))
    for state,orig in (("miss",base-exact),("outside",e.targets-base),("exact",exact)):
        for name,dest in (("miss",now-take),("outside",e.targets-now),("exact",take)):
            z[state+"_to_"+name]=len(orig&dest)
    assert z["paid"]==25==z["normal"]+z["repeat_global"]+z["new"]
    assert z["single"]==z["within0"]==len(take)
    assert z["single"]-b["single"]==z["gain_single"]-z["lost_single"]
    ref=post21.compare(e.y,o["starts"],o["marks"],r["starts"],r["marks"],d0)
    for name,pre in (("all_lost","lost_"),("union_lost","d0_lost_"),("union_gain","d0_gain_")):
        assert ref[name]==[z[pre+kind] for kind in ("single","short2","long")]
    assert ref["lost_long_edges"]==z["lost_long_edges"] and ref["normal_delta"]==z["normal_delta"]
    z["d0_repeat_delta"]=ref["repeat_delta"]
    return z

def choices(o,r,actual):
    swaps={a:p for a,d,p in r["attempts"]} if not r["fallback"] else {}
    for w in sorted(o["starts"]):
        marks={p for p in o["marks"] if w<=p<w+61}
        if w not in swaps:
            yield [sorted(marks)]
        else:
            yield [sorted(marks-{d}|{p}) for p,d,msg in r["trace"][str(w)] if msg=="legal"
                   and (not actual or p==swaps[w])]

def alternatives(e,o,r,actual):
    # Count complete valid slates, summing the number of exact singletons in each.
    states={-3:(1,0,0,[])}
    total=1
    for part in choices(o,r,actual):
        total*=len(part)
        nxt={}
        for prev,(count,score,best,witness) in states.items():
            for marks in part:
                if marks and marks[0]-prev<3:
                    continue
                end=marks[-1] if marks else prev
                hit=len(e.targets.intersection(marks))
                n,c,m,old=nxt.get(end,(0,0,-1,None))
                nxt[end]=(n+count,c+score+hit*count,max(m,best+hit),witness+marks if best+hit>m else old)
        states=nxt
    count=sum(v[0] for v in states.values())
    assert 0<count<=total
    _,_,value,pts=max(states.values(),key=lambda v:v[2])
    assert value>=len(e.targets.intersection(r["marks"]))
    assert value==e.measure(dict(starts=o["starts"],marks=pts))["single"]
    return dict(valid=count,rejected=total-count,expected=sum(v[1] for v in states.values())/count,
                best=value),pts

def proposals(e,o,r):
    bywindow={int(w):v for w,v in r["offers"].items()}
    offers=sum(bywindow.values(),[])
    legal={p for row in r["trace"].values() for p,d,why in row if why=="legal"}
    old=set(o["marks"])
    miss=visible(e,o["starts"])-old
    edits=set(r["marks"])-old
    c=Counter(why for row in r["trace"].values() for p,d,why in row)
    result=dict(windows=5,offers=len(offers),empty=sum(not v for v in bywindow.values()),
          zero_donor=sum(bool(v) and not legal.intersection(v) for v in bywindow.values()),
          legal=len(legal),attempts=len(r["attempts"]),fallback=int(r["fallback"]),edits=len(edits),
          visible_miss=len(miss),offered=len(miss.intersection(offers)),feasible=len(miss&legal),
          proposed=sum(p in miss for _,_,p in r["attempts"]),paid_exact=len(miss&edits),
          donated=sum(d in e.targets for _,d,_ in r["attempts"]) if not r["fallback"] else 0,
          **{"check_"+k:c[k] for k in ("near","zero","fixed","score","geometry","legal")})
    for j in range(2):
        pts=[v[j] for v in bywindow.values() if len(v)>j]
        result[f"offers_{j+1}"]=len(pts)
        result[f"miss_{j+1}"]=len(miss.intersection(pts))
    for a,v in bywindow.items():
        assert len(v)<=2 and all(a<=p<a+61 for p in v)
    assert result["offered"]>=result["feasible"]>=result["proposed"]>=result["paid_exact"]
    witness={}
    for label,actual in (("donors",True),("reselect",False)):
        data,witness[label]=alternatives(e,o,r,actual)
        result.update({label+"_"+k:v for k,v in data.items()})
    return result,witness

def flow(e,v,sup,arm,r):
    o=v["o"]
    a="P21" if arm=="MIS_ORDER" else arm
    fifth=o["starts"][4]
    old={p for p in o["marks"] if fifth<=p<fifth+61}
    assert len(old)==r["quota"]
    newpool=visible(e,r["extra"])
    selected=visible(e,r["starts"])
    oldpool=visible(e,v["ctx"])
    extra=e.targets-oldpool
    chosen=e.targets.intersection(r["marks"])
    assert newpool<=extra and chosen<=selected
    return dict(raw=len(sup["raw"][a]),matched=len(r["extra"]),raw_targets=len(visible(e,sup["raw"][a])),
        old_pool=len(oldpool),outside=len(extra),in_pool=len(newpool),selected=len(selected&extra),
        quota_ok=len(selected&extra) if r["reason"]!="quota" else 0,paid=len(chosen&extra),
        moved=int(r["changed"]),nominal=r["quota"],transferred=int(r["changed"])*r["quota"],
        quota_rejected=int(r["reason"]=="quota"),fifth_exact=len(e.targets&old),
        lost_fifth=len((e.targets&old)-chosen),**e.types(e.hit(list(old))-e.hit(r["marks"]),"lost_"))

def inside(e,c,groups,p):
    charge=c["k"]
    assert charge==int(p is not None)
    before=e.hit(c["keep"])
    opts=c["options"][:1]
    old=[w["stay"] for w in opts]
    cur=[] if p is None else [p]
    if cur:
        assert opts[0]["lo"]<=p<opts[0]["hi"] and all(abs(q-p)>=3 for q in c["keep"])
    a,z=e.hit(old)-before,e.hit(cur)-before
    normal=int(bool(cur) and not e.y[p])
    repeat=int(bool(cur) and e.ids[p] in before)
    assert normal+repeat+len(z)==charge
    second=int(bool(z) and e.y[opts[0]["anchor"]])
    domain=[j for w in opts for j in range(w["lo"],w["hi"])]
    blocked={j+i for j in c["keep"] for i in range(-2,3)}
    legal=sorted(set(domain)-blocked)
    available=e.hit(domain)-before
    pairs=loc18.edges(e,c["boxes"],old)-loc18.edges(e,c["boxes"],c["keep"])
    return dict(paid=charge,changed=int(old!=cur),normal=normal,repeat=repeat,new=len(z),
        first=len(z)-second,second=second,slots=len(domain),blocked=len(domain)-len(legal),
        visible=len(available),excluded=len(available-e.hit(legal)),
        lost_long_edges=len(pairs-loc18.edges(e,c["boxes"],cur)),
        **e.types(z),**e.types(a-z,"lost_"),**e.types(z-a,"gain_"),
        **group_counts(groups,before|a,before|z))

def inspect(b,k):
    v,sup,fix,trans=eval21.read_slates(b,k)
    c,o=v["case"],v["o"]
    d0=b.items[k]["centers"]
    assert blind18.bridge18.seal(c)==b.meta(k)["h"]["seal"]
    y=b.labels(k)[0].astype(bool)
    e=loc18.Events(y,c["boxes"],v["first"],d0)
    groups=loc18.groups(e)
    paid={"Z0/O":measure(e,o,o,d0,groups)}
    offers,move,proof={},{},{}
    for a,r in fix["z0"].items():
        paid["Z0/"+a]=measure(e,o,r,d0,groups)
        offers[a],proof[a]=proposals(e,o,r)
        assert paid["Z0/"+a]["gain_single"]==offers[a]["paid_exact"]
    for a,r in trans.items():
        move[a]=flow(e,v,sup,a,r)
        paid["Z1/"+a]=measure(e,o,r,d0,groups)
        paid["Z1/"+a+"_ink"]=measure(e,o,dict(r,marks=r["ink"]),d0,groups)
    stay=c["options"][0]["stay"] if c["k"] else None
    h={"stay":inside(e,c,groups,stay)}
    for a,d in fix["inside"].items():
        for name,p in d.items():
            h[a+"/"+name]=inside(e,c,groups,p)
    return dict(paid=paid,inside=h,proposals=offers,transfer=move,witness=proof,
                baseline=dict(events=len(e.size)-1,targets=len(e.targets),visible=len(visible(e,o["starts"])),
                    exact=len(e.targets.intersection(o["marks"])),blocked=len(e.seen),d0=len(e.initial)))

if __name__=="__main__":
    eval21.run("location",inspect,*sys.argv[1:],setup=eval21.decisions)
