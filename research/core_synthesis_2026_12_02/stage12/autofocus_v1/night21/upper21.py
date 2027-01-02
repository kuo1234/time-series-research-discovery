"""U21. Post-opening upper bounds only. A separate check reads each integer witness."""
import sys,math
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
from location21 import loc18,loc,visible,edges,H,load,np,eval21
from common21 import arrays,sha
from review_cases import single_thread
from scipy.optimize import Bounds,LinearConstraint
from scipy.sparse import coo_matrix

LEVELS=("free","long","all","cost")

def verify(e,o,pool,level,r,locked=(),edits=None,quota=False,p0=()):
    ws,pts=r["starts"],r["marks"]
    old=loc.ctx_windows(len(e.y),o["marks"],o["starts"])
    parts=loc.ctx_windows(len(e.y),pts,ws)
    assert set(locked)<=set(ws)<=set(pool)
    assert all(old[w]==parts[w] for w in locked)
    if quota:
        assert [len(old[w]) for w in o["starts"]]==[len(parts[w]) for w in ws]
    if edits is not None:
        assert ws==o["starts"]
        for w,q in parts.items():
            added=set(q)-set(old[w])
            lost=set(old[w])-set(q)
            assert len(added)==len(lost)<=1
            if added:
                p,d=added.pop(),lost.pop()
                assert d in edits[p] and d not in p0 and min(abs(p-i) for i in o["marks"])>=3
                assert loc.covered(d,q,p0,len(e.y))
    a,b=e.measure(o),e.measure(r)
    before,after=e.hit(o["marks"]),e.hit(pts)
    if level!="free":
        assert edges(e,o)<=edges(e,r)
        assert not any(e.size[i]>=61 for i in before-after)
    if level in ("all","cost"):
        assert before<=after and (e.initial|before)<=(e.initial|after)
        assert all(not r["lost_full"] for r in loc18.dense(loc18.groups(e),e.initial|before,e.initial|after).values())
    if level=="cost":
        for name in ("normal","repeat_global","repeated"):
            assert b[name]<=a[name]
        assert b["normal"]+len(after-e.initial)>=a["normal"]+len(before-e.initial)
    assert b["single"]==len(e.targets.intersection(pts))
    return int(b["single"])

def solve(e,o,pool,level,known,locked=(),edits=None,quota=False,p0=()):
    assert level in LEVELS and 5<=len(pool)<=14 and loc.spaced(pool,61)
    assert not e.block[loc18.positions(pool)].any()
    pool=list(pool)
    pre=loc.ctx_windows(len(e.y),o["marks"],o["starts"])
    goals=visible(e,pool)
    opt=dict(locked=locked,edits=edits,quota=quota,p0=p0)
    def checked(r):
        return verify(e,o,pool,level,r,**opt)
    if quota:
        assert known["starts"]==pool and len(pool)==5
    fixed=set(p for w in locked for p in pre[w])
    choices=[p for w in pool for p in range(w,w+61) if (w not in locked or p in fixed)
             and (edits is None or p in o["marks"] or edits.get(p))]
    eligible=goals.intersection(choices)
    trials=[]
    def record(r):
        value=checked(r)
        got=e.targets.intersection(r["marks"])
        assert got<=eligible
        trials.append(dict(starts=r["starts"],marks=r["marks"],value=value))
        return got
    if known["starts"]==o["starts"] and known["marks"]==o["marks"]:
        got=record(known)
    else:
        got=set()
        if level=="free":
            got=record(known)
    def finish(status,bound):
        assert not trials or status!="INFEASIBLE"
        value=max((r["value"] for r in trials),default=None)
        if status=="OPTIMAL":
            assert value is not None
            bound=value
        return dict(status=status,points=len(choices),windows=len(pool),visible=len(goals),
                    targets=len(e.targets),eligible=len(eligible),forced=len(got),value=value,
                    upper=bound,gap=None if value is None else bound-value,witness=trials,
                    forced_complete=int(status!="UNRESOLVED"))
    if trials and eligible<=got:
        return finish("OPTIMAL",len(got))
    marks=set(o["marks"])
    must=e.hit(o["marks"]) if level in ("all","cost") else set()
    required=edges(e,o) if level!="free" else set()
    if not {a for a,_,_ in required}<=set(pool) or not must<=e.hit(choices):
        return finish("INFEASIBLE",None)
    windows={w:i for i,w in enumerate(pool)}
    point={p:i+len(pool) for i,p in enumerate(sorted(choices))}
    by_event=defaultdict(list)
    for p,i in point.items():
        if e.ids[p]:
            by_event[int(e.ids[p])].append(i)
    size=len(pool)+len(point)
    event={}
    if level=="cost":
        event={k:size+i for i,k in enumerate(by_event)}
        size+=len(event)
    rows,cols,weights,lo,hi=[],[],[],[],[]
    def add(ix,l,h,v=None):
        ix=list(ix)
        rows.extend([len(lo)]*len(ix))
        cols.extend(ix)
        weights.extend([1]*len(ix) if v is None else v)
        lo.append(l)
        hi.append(h)
    add(windows.values(),5,5)
    add(point.values(),25,25)
    for w in locked:
        add([windows[w]],1,1)
    for p in fixed:
        add([point[p]],1,1)
    for j,(w,i) in enumerate(windows.items()):
        ix=[point[p] for p in range(w,w+61) if p in point]
        for u in ix:
            add([u,i],-1,0,[1,-1])
        if quota:
            k=len(pre[o["starts"][j]])
            add(ix,k,k)
        if edits is not None:
            add([point[p] for p in pre[w]],max(0,len(pre[w])-1),len(pre[w]))
    for p,i in point.items():
        add([point[j] for j in range(p,p+3) if j in point],0,1)
        if edits is not None and p not in marks:
            # A new point requires exactly one eligible donor to be absent.
            options=[point[d] for d in set(edits[p])]
            add([i,*options],0,len(options))
    for k in must:
        add(by_event[k],1,25)
    for a,b,k in required:
        add([point[p] for p in range(a,b) if p in point and e.ids[p]==k],1,25)
    if level=="cost":
        for k,i in event.items():
            occ=by_event[k]
            add([i,*occ],-25,0,[1]+[-1]*len(occ))
            add([i,*occ],0,25,[25]+[-1]*len(occ))
        normal=[i for p,i in point.items() if not e.y[p]]
        before=e.measure(o)
        add(normal,0,before["normal"])
        for exclude in (e.seen,e.initial,set()):
            add([*normal,*(i for k,i in event.items() if k not in exclude)],
                before["normal"]+len(e.hit(o["marks"])-exclude),25)
    mat=coo_matrix((weights,(rows,cols)),shape=(len(lo),size)).tocsr()
    model=LinearConstraint(mat,lo,hi)
    def maximize(goals):
        cost=np.zeros(size)
        cost[[point[p] for p in goals]]=-1
        res=single_thread(cost,integrality=np.ones(size),bounds=Bounds(0,1),constraints=model,
                          options=dict(time_limit=60.,mip_rel_gap=0.))
        if res.status==2:
            return "INFEASIBLE",None,None
        if res.x is None:
            return "UNRESOLVED",None,min(len(goals),25)
        x=np.rint(res.x).astype(int)
        assert max(abs(x-res.x))<1e-6 and np.all((x==0)|(x==1))
        trial=dict(starts=[w for w,i in windows.items() if x[i]],marks=[p for p,i in point.items() if x[i]])
        hit=record(trial)
        assert abs(len(hit&goals)+res.fun)<1e-6
        if res.success:
            assert abs(res.mip_gap)<1e-9
            return "OPTIMAL",hit,len(hit&goals)
        return "UNRESOLVED",hit,min(len(goals),25)
    status,hit,upper=maximize(eligible)
    if hit is not None:
        got.update(hit)
    if status!="OPTIMAL":
        return finish(status,upper)
    # Maximize over as-yet unsupported targets. An optimum of zero proves that
    # no solution can force any remaining target, even one at a time.
    while eligible-got:
        status,hit,_=maximize(eligible-got)
        if status!="OPTIMAL":
            return finish("UNRESOLVED",upper)
        if not hit-got:
            break
        got.update(hit)
    assert max(t["value"] for t in trials)==upper
    return finish("OPTIMAL",upper)

def edit_pools(e,o,p0,r,tracks):
    logged=defaultdict(list)
    for rows in r["trace"].values():
        for p,d,why in rows:
            if why=="legal":
                logged[p].append(d)
    strict,any_score=defaultdict(list),defaultdict(list)
    pre=loc.ctx_windows(len(e.y),o["marks"],o["starts"])
    for a,old in pre.items():
        for p in range(a,a+61):
            if min(abs(p-q) for q in o["marks"])<3:
                continue
            for d in old:
                if d in p0:
                    continue
                after=(set(old)-{d})|{p}
                # Check interval coverage by the closest mark on each side.
                left=max((q for q in after|set(p0) if q<d),default=-1)
                right=min((q for q in after|set(p0) if q>d),default=len(e.y))
                if right-left>61:
                    continue
                any_score[p].append(d)
                if tracks[a][p-a]>tracks[a][d-a]:
                    strict[p].append(d)
    offers=sum(r["offers"].values(),[])
    assert {p:d for p,d in strict.items() if p in offers}==logged
    return dict(offers=logged,score=strict,geometry=any_score)

def inside(e,c,limit,guard):
    if not c["k"]:
        return dict(status="OPTIMAL",value=0,upper=0,gap=0,forced=0,points=0,targets=0,
                    forced_complete=1,witness=[],windows=0,visible=0,eligible=0)
    first=c["options"][0]
    stay=first["stay"]
    before=e.hit(c["keep"])
    was=e.hit([stay])-before
    domain=list(range(first["lo"],first["hi"]))
    blocked={p+j for p in c["keep"] for j in range(-2,3)}
    options=[stay,first["other"]] if limit else domain
    legal=[p for p in options if p not in blocked]
    assert stay in legal
    def cost(p):
        return (int(not e.ids[p]),int(e.ids[p] in before))
    feasible=[p for p in legal if guard=="free" or (was<=e.hit([p]) and
              (guard!="cost" or all(u<=v for u,v in zip(cost(p),cost(stay)))))]
    hits=e.hit(feasible)-before
    reps={int(e.ids[p]):p for p in feasible if e.ids[p] in hits}
    witness=list(reps.values()) or [stay]
    assert all(p in legal and min(abs(p-q) for q in c["keep"])>=3 for p in witness)
    assert e.hit(witness)-before==hits
    return dict(status="OPTIMAL",points=len(legal),windows=1,visible=len(e.hit(domain)-before),
                targets=len(e.hit(domain)-before),forced=len(hits),eligible=len(e.hit(legal)-before),
                value=int(bool(hits)),upper=int(bool(hits)),gap=0,forced_complete=1,witness=witness)

def setup(b):
    eval21.decisions(b)
    b.zoom=load(H/"base21_read/done.json",b.op21["books"]["base21_read"])["files"]
    for name in ("ledger.json","alarm/done.json","location/done.json"):
        book=load(H/name,sha(H/name))
        assert book["pin"]==b.pin and set(book["files"])==set(b.keys)

def inspect(b,k):
    v,sup,fix,tr=eval21.read_slates(b,k)
    c,o=v["case"],v["o"]
    e=loc18.Events(b.labels(k)[0].astype(bool),c["boxes"],v["first"],b.items[k]["centers"])
    data={}
    zoom={}
    for w in o["starts"]:
        start=loc.zoom_start(w,len(e.y))
        key=f"{k}_{start}"
        zoom[start]=arrays(H/"base21_read"/(key+".npz"),b.zoom[key]["output"])["Z21"]
    tracks=loc.tracks(len(e.y),o["starts"],zoom)
    candidates=edit_pools(e,o,c["anchors"],fix["z0"]["Z21"],tracks)
    for level in LEVELS:
        for tag,edits in candidates.items():
            data[f"Z0/{tag}/{level}"]=solve(e,o,o["starts"],level,o,edits=edits,quota=True,p0=c["anchors"])
        old=v["ctx"]
        locked=o["starts"][:4]
        selected=tr["P21"]
        for tag,pool,keep,known,quota in (
                ("actual",selected["starts"],locked,selected,True),
                ("ten",old,[],o,False),("expanded",old+sup["raw"]["P21"],[],o,False),
                ("four",old+sup["raw"]["P21"],locked,o,False),
                ("matched",old+sup["pools"]["P21"],locked,o,False)):
            data[f"Z1/{tag}/{level}"]=solve(e,o,pool,level,known,locked=keep,quota=quota)
        for a in ("P21_MIS","RAND","SHIFT"):
            data[f"Z1/{a}/{level}"]=solve(e,o,old+sup["pools"][a],level,o,locked=locked)
    for limit,tag in ((True,"two"),(False,"all")):
        for guard in ("free","all","cost"):
            data[f"H21/{tag}/{guard}"]=inside(e,c,limit,guard)
    for key in list(data):
        if key.endswith("/free") and not key.startswith("H21/"):
            vals=[data[key[:-4]+g] for g in LEVELS]
            values=[r["value"] if r["value"] is not None else -1 for r in vals if r["status"]!="UNRESOLVED"]
            assert values==sorted(values,reverse=True)
    return data

if __name__=="__main__":
    eval21.run("upper",inspect,*sys.argv[1:],setup=setup)
