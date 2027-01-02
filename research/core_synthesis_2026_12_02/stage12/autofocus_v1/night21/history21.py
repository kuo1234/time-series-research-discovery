"""Historical-only checks. No reads of NIGHT21 images, proposals, ranks or decisions."""
import sys,time,resource
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common21 import H,P,np,loc,env,sha,load,write,encode,digest
from setup21 import parent,prev,shadow20,blind18,loc18
from scipy.stats import rankdata
from blind20 import p
import d20,alarm19

NAMES=("J14","C20","C_BREAK","C_SHIFT")
ROOT=H/"history"

def passes(v):
    z=(v-v.min())/np.ptp(v) if np.ptp(v) else np.zeros_like(v)
    cuts=np.sort(z)[::-1][np.linspace(0,len(z)-1,250).astype(int)]
    return np.searchsorted(cuts[::-1],z,side="right")

def first_peaks(score,k):
    peaks=np.flatnonzero((score>np.r_[-np.inf,score[:-1]]) & (score>=np.r_[score[1:],-np.inf]))
    order=np.lexsort((peaks,-score[peaks]))
    return peaks[order[:k]]

def queries(y,j,masks,records):
    """Restrict every comparison, including shifted destinations, to the same eligible points."""
    if 60 not in records:
        return {}
    r=records[60]
    m=len(y)//60
    ids,sizes,_=d20.grid(y,60)
    peak=j[:m*60].reshape(m,60).max(1)
    bins=np.floor(5*(rankdata(peak)-.5)/m).astype(int)
    trust=np.r_[False,r["trust"],False]
    which={i:"cross" if len(events)>1 else "normal" if not events else
        "single" if sizes[next(iter(events))]==1 else "short" if sizes[next(iter(events))]<=60 else
        "interior" if y[i*60:(i+1)*60].all() else "boundary" for i,events in enumerate(ids)}
    flags=np.zeros((2,len(j)),bool)
    flags[:,:60*m]=np.repeat(r["flags"][:,[1,3]].T,60,axis=1)
    arms=dict(C20=flags[0],C_BREAK=flags[1],SHIFT60=np.roll(flags[0],len(j)//2),
              C_SHIFT=masks["C_SHIFT"],untriggered=~(flags[0]|flags[1]))
    out={}
    for i in np.flatnonzero(trust):
        key=f"{which[i]}/{bins[i]}"
        out.setdefault(key,[]).append(int(i))
    return {k:{name:np.concatenate([60*i+np.flatnonzero(mask[i*60:(i+1)*60]) for i in indices])
               for name,mask in arms.items()} for k,indices in out.items()}

def sample(ix,n,tag):
    if not n:
        return ix[:0]
    if tag=="early":
        return ix[:n]
    if tag=="late":
        return ix[-n:]
    assert tag=="even"
    return ix[np.linspace(0,len(ix)-1,n).astype(np.int64)]

def c20(e,j,masks,records,curves):
    groups=queries(e.y,j,masks,records)
    if not groups:
        return {}
    n=len(j)
    raw=rankdata(j)
    start=passes(j)
    # Fixed pre-existing number of P0 points, with equal, first-on-plateau peak slates.
    smooth=blind18.rank17.smooth(j,False)
    count=len(blind18.rank17.runs(smooth>prev.m.score14.threshold(smooth)))
    old=first_peaks(j,count)
    def hit(points,tol):
        return e.hit(np.unique(np.clip(points[:,None]+np.arange(-tol,tol+1),0,n-1)))
    prior=[hit(old,t) for t in range(3)]
    results={}
    for arm in next(iter(groups.values())):
        for tag in ("raw","early","late","even"):
            selected={}
            mask=np.zeros(n,bool)
            for key,d in groups.items():
                m=min(map(len,d.values()))
                ix=d[arm] if tag=="raw" else sample(d[arm],m,tag)
                assert not mask[ix].any()
                mask[ix]=True
                selected[key]=ix
            if arm=="untriggered":
                v=j
            elif tag=="raw" and arm=="C_SHIFT":
                v=curves[arm]
            else:
                v=p.edit(j,mask,1)
            delta=passes(v)-start
            peaks=first_peaks(v,count)
            hits=[hit(peaks,t) for t in range(3)]
            rows={}
            for key,ix in selected.items():
                relevant=e.hit(ix)
                change=delta[ix]
                z=dict(points=len(ix),positive=int(e.y[ix].sum()),supported=int(bool(len(ix))),
                       rank_sum=float(raw[ix[e.y[ix]]].sum()/n),enter=int(change.clip(min=0).sum()),
                       exit=int((-change).clip(min=0).sum()),events=len(relevant),peak_slots=count,
                       duplicate=int(e.y[ix].sum())-len(relevant))
                for t in range(3):
                    new,oldset=hits[t]&relevant,prior[t]&relevant
                    z.update({f"gain{t}":len(new-oldset),f"lost{t}":len(oldset-new),f"kept{t}":len(new&oldset)})
                rows[key]=z
            results[arm+"/"+tag]=dict(rows=rows,ids={k:sorted(map(int,e.hit(ix))) for k,ix in selected.items()},
                 peaks=peaks.tolist(),slots=count,mask=digest(mask),new=sorted(map(int,hits[0]-prior[0])),
                 lost=sorted(map(int,prior[0]-hits[0])),old=sorted(map(int,prior[0])))
    return results

def proof(y,centers,x):
    truth=prev.m.alarm13.Truth(y,centers)
    result={a:[] for a in x}
    for cap in (False,True):
        b=blind18.rank17.smooth(x["M2"],cap)
        orig=b>prev.m.score14.threshold(b)
        base=alarm19.measure(truth,x["M2"],b,orig)
        for a,v in x.items():
            z=blind18.rank17.smooth(v,cap)
            for pol in ("0.1","points"):
                score,mask,_=blind18.track(z,(b,orig),pol)
                view=alarm19.measure(truth,v,score,mask)
                cell=shadow20.cell(truth,base,view)
                result[a].append(dict(cell=cell,positive=int((orig&y).sum()),retained=int((orig&mask&y).sum()),
                    normal=int((mask&~y).sum()),old_normal=int((orig&~y).sum())))
    for a,rows in result.items():
        assert len(rows)==4
        if a in shadow20.LIBRARY:
            assert shadow20.admissible([d["cell"] for d in rows])==old_proof[a]
    return result

def inspect(k):
    global old_proof
    t0=time.process_time()
    path=ROOT/(k+".json")
    if path.exists():
        h=sha(path)
        assert load(path,h)["s0"]==s0
        return k,h
    d=b.items[k]
    y,_,old=b.all_old(k)
    y=y.astype(bool)
    fresh,masks,records=b.fresh(k)
    x={shadow20.legacy(a):v for a,v in old.items()}
    x.update(fresh)
    al=load(prev.H/"alarm"/(k+".json"),alarm["files"][k])
    old_proof=al["proof"]
    meta=b.meta(k)
    case=meta["h"]["case"]
    ref=blind18.read(prev.m.B/d["lane"]/(k+".json"),d["meta"])["outside"]
    o=ref["output"]["CTX/5"]
    e=loc18.Events(y,case["boxes"],ref["first"],d["centers"])
    prior=e.measure(o)
    alt={}
    for a in NAMES:
        z=x[a]
        t={w:z[w:w+61] for w in o["starts"]}
        trial=loc.replace(len(y),o["starts"],o["marks"],case["anchors"],t)
        marks=trial["marks"]
        new=e.measure(dict(starts=o["starts"],marks=marks))
        alt[a]=dict(inside=loc.secondary(case,z),marks=marks,metrics=new,
            gain=len(e.targets.intersection(marks)-set(o["marks"])),
            lost=len(e.targets.intersection(o["marks"])-set(marks)))
    data=dict(proof=proof(y,d["centers"],x),c20=c20(e,x["J14"],masks,records,x),
              ctx=prior,targets=len(e.targets),alt=alt)
    prev.m.prior.write(path,dict(key=k,s0=s0,pin=b.pin,code=sha(__file__),data=data,
                       cpu=time.process_time()-t0,rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    return k,sha(path)

def run(pin,n):
    global s0,b,alarm
    env()
    start=time.time()
    s0=pin
    cfg=load(H/"freeze.json",s0)
    audit,b,book=parent()
    assert cfg["prior_zip"]==prev.sha(prev.H/"release_b6bd272e0869/night20_results_v1.zip")
    alarm=load(prev.H/"alarm.json",book["books"]["alarm"])
    ROOT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(int(n)) as pool:
        files=dict(pool.map(inspect,sorted(b.keys,key=lambda k:-b.items[k]["n"])))
    assert len(files)==870
    print("D21",write(ROOT/"done.json",dict(files=files,pin=b.pin,s0=s0,code=sha(__file__),
          start=start,utc=time.time())))

if __name__=="__main__":
    run(*sys.argv[1:])
