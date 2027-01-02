"""Post-S2 reader for persisted U21 solutions. Does not call the MILP or its verifier."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common21 import H,loc,load,arrays,sha
from location21 import loc18,eval21

def check_slate(e,o,pool,level,row,locked=(),edits=None,quota=False,p0=()):
    original=loc.ctx_windows(len(e.y),o["marks"],o["starts"])
    candidates={p for a in pool for p in range(a,a+61)}
    assert len(candidates)==61*len(pool) and not e.block[list(candidates)].any()
    choices={p for a in pool for p in range(a,a+61) if p in o["marks"] or
             (a not in locked and (edits is None or edits.get(p)))}
    assert (row["targets"],row["visible"],row["eligible"])==(
        len(e.targets),len(e.targets&candidates),len(e.targets&choices))
    assert (row["points"],row["windows"])==(len(choices),len(pool))
    def counts(points):
        hits=e.hit(points)
        normal=sum(not e.y[p] for p in points)
        return [normal,*(25-normal-len(hits-t) for t in (set(),e.seen,e.initial))]
    def long_edges(parts):
        return {(a,i) for a,points in parts.items() for i in e.hit(points) if e.size[i]>=61}
    reached=set()
    best=None
    for w in row["witness"]:
        pts,ws=w["marks"],w["starts"]
        part=loc.ctx_windows(len(e.y),pts,ws)
        assert set(locked)<=set(ws)<=set(pool) and set(pts)<=choices
        assert all(part[a]==original[a] for a in locked)
        if quota:
            assert ws==pool and [len(part[a]) for a in ws]==[len(original[a]) for a in o["starts"]]
        if edits is not None:
            for a,q in part.items():
                lost=set(original[a])-set(q)
                gain=set(q)-set(original[a])
                assert len(lost)==len(gain)<=1
                if gain:
                    p,d=gain.pop(),lost.pop()
                    assert d in edits[p] and d not in p0 and min(abs(p-j) for j in o["marks"])>=3
                    assert loc.covered(d,q,p0,len(e.y))
        if level!="free":
            assert long_edges(original)<=long_edges(part)
        if level in ("all","cost"):
            assert e.hit(o["marks"])<=e.hit(pts)
        if level=="cost":
            assert all(v<=base for v,base in zip(counts(pts),counts(o["marks"])))
        hit=e.targets.intersection(pts)
        assert w["value"]==len(hit)
        reached.update(hit)
        best=len(hit) if best is None else max(best,len(hit))
    state=row["status"]
    assert state in ("OPTIMAL","INFEASIBLE","UNRESOLVED")
    assert row["forced_complete"]==int(state!="UNRESOLVED")
    assert row["forced"]==len(reached) and row["value"]==best
    if state=="INFEASIBLE":
        assert best is None and row["upper"] is row["gap"] is None
    else:
        assert (best or 0)<=row["upper"]<=min(25,row["eligible"])
        assert row["gap"]==(None if best is None else row["upper"]-best)
        assert state!="OPTIMAL" or row["gap"]==0
    return len(row["witness"])

def check_inside(e,c,tag,level,row):
    assert row["status"]=="OPTIMAL" and row["gap"]==0 and row["forced_complete"]==1
    if not c["k"]:
        assert not row["witness"] and all(row[k]==0 for k in ("points","windows","targets","forced","value","upper","eligible","visible"))
        return 0
    opt=c["options"][0]
    stay=opt["stay"]
    keep=e.hit(c["keep"])
    domain=range(opt["lo"],opt["hi"])
    free={p for p in domain if (tag=="all" or p in (stay,opt["other"])) and all(abs(p-q)>=3 for q in c["keep"])}
    prior=e.hit([stay])-keep
    legal=set()
    for p in free:
        if level!="free" and not prior<=e.hit([p])-keep:
            continue
        if level=="cost" and ((e.y[stay] and not e.y[p]) or (e.ids[stay] not in keep and e.ids[p] in keep)):
            continue
        legal.add(p)
    answer=e.hit(list(legal))-keep
    assert stay in legal and row["witness"] and set(row["witness"])<=legal
    assert e.hit(row["witness"])-keep==answer and len(answer)==row["forced"]
    assert row["upper"]==row["value"]==int(bool(answer))
    assert row["points"]==len(free) and row["eligible"]==len(e.hit(list(free))-keep)
    assert row["targets"]==row["visible"]==len(e.hit(list(domain))-keep) and row["windows"]==1
    return len(row["witness"])

def setup(b):
    eval21.decisions(b)
    b.upper_pin=sha(H/"upper/done.json")
    book=load(H/"upper/done.json",b.upper_pin)
    assert book["pin"]==b.pin and book["code"]==sha(H/"upper21.py") and set(book["files"])==set(b.keys)
    b.upper_files=book["files"]
    b.zoom=load(H/"base21_read/done.json",b.op21["books"]["base21_read"])["files"]

def inspect(b,k):
    v,sup,fix,tr=eval21.read_slates(b,k)
    c,o=v["case"],v["o"]
    e=loc18.Events(b.labels(k)[0].astype(bool),c["boxes"],v["first"],b.items[k]["centers"])
    raw=load(H/"upper"/(k+".json"),b.upper_files[k])
    assert raw["pin"]==b.pin and raw["key"]==k and raw["truth"]==b.items[k]["truth"]
    rows=raw["data"]
    out={}
    edits={tag:{} for tag in ("offers","score","geometry")}
    for a,points in loc.ctx_windows(len(e.y),o["marks"],o["starts"]).items():
        i=loc.zoom_start(a,len(e.y))
        key=f"{k}_{i}"
        x=arrays(H/"base21_read"/(key+".npz"),b.zoom[key]["output"])["Z21"][a-i:a-i+61]
        offers=loc.offers(x,a)
        assert offers==fix["z0"]["Z21"]["offers"][str(a)]
        for p in range(a,a+61):
            if min(abs(p-q) for q in o["marks"])<3:
                continue
            for d in points:
                if d in c["anchors"] or not loc.covered(d,(set(points)-{d})|{p},c["anchors"],len(e.y)):
                    continue
                edits["geometry"].setdefault(p,[]).append(d)
                if x[p-a]>x[d-a]:
                    edits["score"].setdefault(p,[]).append(d)
                    if p in offers:
                        edits["offers"].setdefault(p,[]).append(d)
    for level in ("free","long","all","cost"):
        for tag,choices in edits.items():
            name=f"Z0/{tag}/{level}"
            out[name]=check_slate(e,o,o["starts"],level,rows[name],edits=choices,quota=True,p0=c["anchors"])
        for tag in ("actual","ten","expanded","four","matched","P21_MIS","RAND","SHIFT"):
            name=f"Z1/{tag}/{level}"
            pool=list(v["ctx"])
            if tag=="actual":
                pool=tr["P21"]["starts"]
            elif tag in ("expanded","four"):
                pool+=sup["raw"]["P21"]
            elif tag!="ten":
                pool+=sup["pools"]["P21" if tag=="matched" else tag]
            locked=[] if tag in ("ten","expanded") else o["starts"][:4]
            out[name]=check_slate(e,o,pool,level,rows[name],locked=locked,quota=tag=="actual")
        if level!="long":
            for tag in ("two","all"):
                name=f"H21/{tag}/{level}"
                out[name]=check_inside(e,c,tag,level,rows[name])
    assert len(out)==50 and rows.keys()==out.keys()
    return dict(upper=b.upper_pin,receipt=b.upper_files[k],checked=out)

if __name__=="__main__":
    eval21.run("witness",inspect,*sys.argv[1:],setup=setup)
