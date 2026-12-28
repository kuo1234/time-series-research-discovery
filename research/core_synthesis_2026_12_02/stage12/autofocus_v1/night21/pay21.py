"""Blind proposals: separate supply, existing-window edits and paid window transfers."""
from pathlib import Path
import sys,time,resource
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common21 import H,env,loc,s,np,legal,sha,load,arrays,write,restrict,encode,digest

SUPPLY=("P21","P21_MIS","SHIFT","RAND")
OLD=("ink","J14","C20","C_BREAK","C_SHIFT")

def streams(x):
    p=x["P21"]
    return dict(P21=p,P21_MIS=x["P21_MIS"],SHIFT=np.roll(p,len(p)//2),RAND=p)

def random_pool(domain,rng):
    out=[]
    for i in rng.permutation(domain):
        if all(abs(i-j)>=61 for j in out):
            out.append(int(i))
            if len(out)==4:
                break
    return out

def supply(v,x,random):
    case=v["case"]
    boxes,ctx,first=case["boxes"],v["ctx"],v["first"]
    n=case["n"]
    domain=legal(n,boxes,first,ctx)
    proposals={a:loc.supply(z,boxes,first,ctx) for a,z in streams(x).items() if a!="RAND"}
    proposals["RAND"]=random
    for pool in proposals.values():
        assert loc.spaced(pool,61) and len(pool)<=4 and all(i in domain for i in pool)
    common=min(map(len,proposals.values()))
    return dict(raw=proposals,count=common,pools={a:r[:common] for a,r in proposals.items()},
                legal=len(domain),domain=digest(domain))

def donor_options(n,old,part,p0,a,t,offers):
    """Independent enumeration, with a trace for each rejected donor."""
    ans=[]
    trace=[]
    for i,p in enumerate(offers):
        if min(abs(p-q) for q in old)<3:
            trace.append([p,None,"near"])
            continue
        if not part[a]:
            trace.append([p,None,"zero"])
        for d in part[a]:
            remaining=(set(part[a])-{d})|{p}|set(p0)
            if d in p0:
                msg="fixed"
            elif t[p-a]<=t[d-a]:
                msg="score"
            elif any(not any(q in remaining for q in range(l,l+61))
                     for l in range(max(0,d-60),min(n-61,d)+1)):
                msg="geometry"
            else:
                msg="legal"
                ans.append((i,float(t[d-a]),d,p))
            trace.append([p,d,msg])
    return sorted(ans),trace

def replace(v,tracks):
    case,o=v["case"],v["o"]
    starts,old=o["starts"],o["marks"]
    n,p0=case["n"],case["anchors"]
    res=loc.replace(n,starts,old,p0,tracks)
    part=loc.ctx_windows(n,old,starts)
    trace={}
    swaps=[]
    for a in part:
        opts,trace[a]=donor_options(n,old,part,p0,a,tracks[a],res["offers"][a])
        if opts:
            swaps.append((a,*opts[0][2:]))
    assert swaps==res["attempts"]
    trial=sorted((set(old)-{d for _,d,_ in swaps})|{p for _,_,p in swaps})
    assert (len(trial)<25 or not loc.spaced(trial))==res["fallback"]
    assert res["marks"]==(sorted(old) if res["fallback"] else trial)
    return dict(res,starts=starts,trace=trace)

def secondary(case,x):
    out={}
    for name,z in x.items():
        if name=="ink":
            continue
        q=loc.secondary(case,z)
        if q is None:
            out[name]=dict(two=None,all=None)
            continue
        r=case["options"][0]
        stay,other=r["stay"],r["other"]
        two=other if z[other]>z[stay] else stay
        assert r["lo"]<=q<r["hi"] and z[q]>=z[two] and all(abs(p-q)>=3 for p in case["keep"])
        out[name]=dict(two=two,all=q)
    return out

def fixed(v,x,zoom):
    n=v["case"]["n"]
    starts=v["o"]["starts"]
    assert n>=120 and len(starts)==5 and v["case"]["boxes"] and v["first"] is not None
    tracks={a:loc.tracks(n,starts,{i:d[a] for i,d in zoom.items()}) for a in (*s.MICRO,"Z60_REPEAT")}
    tracks.update({a:{w:x[a][w:w+61] for w in starts} for a in (*OLD,*s.MAIN)})
    return dict(z0={a:replace(v,d) for a,d in tracks.items()},inside=secondary(v["case"],x))

def transfer(v,x,zoom,pools):
    n=v["case"]["n"]
    ws=v["o"]["starts"]
    old=v["o"]["marks"]
    first=[p for p in old if any(a<=p<a+61 for a in ws[:4])]
    out={}
    for a,z in {**streams(x),"MIS_ORDER":x["P21_MIS"]}.items():
        extra=pools["P21" if a=="MIS_ORDER" else a]
        t=loc.tracks(n,ws+extra,{i:d["Z21"] for i,d in zoom.items()})
        r=loc.window_trial(n,ws,old,extra,z,t)
        marks=list(first)
        last=r["starts"][-1]
        for j in sorted(range(last,last+61),key=lambda j:-x["ink"][j]):
            if len(marks)<25 and all(abs(j-p)>=3 for p in marks):
                marks.append(j)
        assert set(first)<=set(r["marks"]) and len(marks)==25
        loc.ctx_windows(n,marks,r["starts"])
        offers={w:loc.offers(t[w],w) for w in [ws[-1],*extra]}
        out[a]=dict(r,ink=sorted(marks),offers=offers,extra=extra,
                    values={w:[float(z[p]) for p in pts] for w,pts in offers.items()})
    return out

def read_tracks(name,k):
    return arrays(H/name/(k+".npz"),books[name]["files"][k]["output"])

def one(k):
    begin=time.process_time()
    v=geo[k]
    n=v["case"]["n"]
    y=read_tracks("g21_read",k)
    if mode=="supply":
        result=supply(v,y,randoms[k])
    else:
        x={a:y[a] for a in s.ARMS}
        x.update(arrays(H/"historical"/(k+".npz"),index[k]["tracks"]))
        assert set(x)==set(s.ARMS)|set(OLD) and all(z.shape==(n,) for z in x.values())
        zoom={}
        for a in v["o"]["starts"]:
            i=loc.zoom_start(a,n)
            zoom[i]=read_tracks("base21_read",f"{k}_{i}")
        if mode=="fixed":
            result=fixed(v,x,zoom)
        else:
            supply_record=load(H/"supply"/(k+".json"),books["supply"]["files"][k])
            pools=supply_record["pools"]
            for a in set(sum(pools.values(),[])):
                i=loc.zoom_start(a,n)
                if i not in zoom:
                    zoom[i]=read_tracks("extra21_read",f"{k}_{i}")
            result=transfer(v,x,zoom,pools)
    p=dest/(k+".json")
    if not p.exists():
        write(p,result)
    assert p.read_bytes()==encode(result)
    return k,sha(p),time.process_time()-begin,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

def run(action,s0,idx,workers,*pins):
    global mode,dest,books,index,geo,randoms
    env()
    start=time.time()
    mode=action
    dest=H/action
    names=["g21_read"]
    if action!="supply":
        names.append("base21_read")
    if action=="transfer":
        names.extend(["supply","fixed","extra21_read"])
    assert len(names)==len(pins) and action in ("supply","fixed","transfer")
    dest.mkdir(exist_ok=True)
    assert not (dest/"done.json").exists()
    allow=[dest,H/"geometry",*[H/n for n in names]]
    if action!="supply":
        allow.append(H/"historical")
    restrict(allow,[H/"render"])
    books={n:load(H/n/"done.json",pin) for n,pin in zip(names,pins)}
    assert all(d["s0"]==s0 for d in books.values())
    index=load(H/"geometry/index.json",idx)
    geo={k:load(H/"geometry"/(k+".json"),d["geometry"]) for k,d in index.items()}
    assert len(index)==870 and index.keys()==books["g21_read"]["files"].keys()
    if action=="supply":
        rng=np.random.Generator(np.random.PCG64(2103))
        randoms={}
        for k in sorted(index):
            v=geo[k]
            randoms[k]=random_pool(legal(v["case"]["n"],v["case"]["boxes"],v["first"],v["ctx"]),rng)
    with ProcessPoolExecutor(int(workers)) as pool:
        fwd=list(pool.map(one,sorted(index)))
        back=list(pool.map(one,sorted(index,reverse=True)))
    assert [a[:2] for a in fwd]==[a[:2] for a in reversed(back)]
    files={k:h for k,h,*_ in fwd}
    crop=None
    if action=="supply":
        crops={}
        for k,v in geo.items():
            n=v["case"]["n"]
            base={loc.zoom_start(a,n) for a in v["o"]["starts"]}
            raw=load(dest/(k+".json"),files[k])["raw"]
            crops[k]=sorted({loc.zoom_start(a,n) for a in sum(raw.values(),[])}-base)
        crop=write(dest/"crops.json",crops)
        print("EXTRA",crop,sum(map(len,crops.values())))
    print("PAID",mode,write(dest/"done.json",dict(s0=s0,stage=action,inputs=dict(zip(names,pins)),
          files=files,crop=crop,index=idx,start=start,utc=time.time(),cpu=sum(z[2] for z in fwd+back),
          rss=max(z[3] for z in fwd+back))))

if __name__=="__main__":
    run(*sys.argv[1:])
