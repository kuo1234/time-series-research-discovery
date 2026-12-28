"""Opened diagnostics for the fixed phase panel and all unsmoothed ranking curves."""
import sys
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common21 import H,s,np,arrays,load,axis
from native21 import NEW,m,prev
from scipy.stats import rankdata
import eval21,d20,phase21

def peak(v):
    j=int(v.argmax())
    end=np.flatnonzero(v[j:]!=v[j])
    return j,int(end[0]) if len(end) else len(v)-j

def phase(y,global_scores,x,images):
    single=y&~np.r_[False,y[:-1]]&~np.r_[y[1:],False]
    out={}
    for w in s.GLOBAL:
        ids,cols=phase21.aligned(w)
        assert np.array_equal(ids,x[f"ids{w}"]) and np.array_equal(cols,x[f"cols{w}"])
        t=x[f"t{w}"]
        for arm in s.MAIN:
            for l in s.LAYERS:
                key=f"{arm}_{w}_{l}_"
                for tag in ("base","left","right","dup","aligned","wrong","repeat","shuffle","grid"):
                    if tag=="grid" and l!=4:
                        continue
                    r=Counter(frames=len(t),included=len(ids)*len(t),excluded=(w-len(ids))*len(t),
                              no_support=0,same=0,plateau=0,transition=0,exact=0,single_frames=0,
                              signed=0,absolute=0,within1=0,within2=0,peak_positive=0,offset=0,mae=0.,score_mae=0.)
                    for i,a in enumerate(t):
                        pos=ids+a
                        u=x[key+"base"][i]
                        if tag=="grid":
                            z=global_scores[f"{arm}_{w}_both"][pos]
                            u=global_scores[f"{arm}_{w}_a"][pos]
                            r["no_support"]+=(~global_scores[f"dual{w}"][pos]).sum()
                        else:
                            z=x[key+tag][i]
                            members=("left","right") if tag in ("aligned","wrong") else ("dup",) if tag=="repeat" else (tag,)
                            if tag!="wrong":
                                r["mae"]+=sum(x[f"mae_{w}_{l}_{n}"][i] for n in members)/len(members)
                            else:
                                center=images[f"base{w}_{l}"][i,cols[1]]
                                r["mae"]+=sum(np.abs(images[f"{n}{w}_{l}"][i,cols[1]]-center).mean(dtype=float)
                                              for n in members)/len(members)
                        j,width=peak(z)
                        old,_=peak(u)
                        r["same"]+=int(j==old)
                        r["transition"]+=int(cols[1,j]!=cols[1,old])
                        r["offset"]+=int(pos[j]-pos[old])
                        r["plateau"]+=width
                        r["score_mae"]+=float(np.mean(abs(z-u)))
                        r["peak_positive"]+=int(y[pos[j]])
                        single_pos=pos[single[pos]]
                        if len(single_pos):
                            error=pos[j]-single_pos
                            dt=int(error[np.argmin(abs(error))])
                            r.update(single_frames=1,exact=int(dt==0),within1=int(abs(dt)<=1),
                                     within2=int(abs(dt)<=2),signed=dt,absolute=abs(dt))
                    if tag in ("dup","repeat","base"):
                        assert r["same"]==len(t) and r["score_mae"]==r["mae"]==0
                    out[f"{arm}/{l}/{w}/{tag}"]=dict(r)
    return out

def support(y,base,tracks):
    n=len(y)
    t=m.alarm13.Truth(y)
    zone=np.zeros(n,np.int8)
    for l,h in zip(t.lo,t.hi):
        zone[l:h]=1 if h-l==1 else 2 if h-l<=60 else 3
        if h-l>60:
            zone[l+30:h-30]=4
    assert (zone>0).sum()==y.sum()
    ref=m.alarm13.top(base,max(1,n//100))
    masks={}
    for w in s.GLOBAL:
        starts,_,b=axis(n,w)
        inside=np.zeros(n,bool)
        for a in starts[b]:
            inside[a:a+w]=(s.columns(w)>0)&(s.columns(w)<14)
        masks[w]=inside
    rows={}
    for a in ("J14",*NEW):
        v=base if a=="J14" else tracks[a]
        paid=m.alarm13.top(v,int(ref.sum()))
        pct=rankdata(v)/n
        bins={z:zone==i for i,z in enumerate(("normal","single","short2","long_boundary","long_inner"))}
        if a in s.MAIN:
            for w in s.GLOBAL:
                win=tracks[a+"_winner"]==w
                both=tracks[f"dual{w}"]
                bins[f"{w}_both"]=win&both
                bins[f"{w}_one"]=win&~both
                bins[f"{w}_interior"]=win&masks[w]
                bins[f"{w}_available"]=both
                assert not np.any(masks[w]&~both)
        for name,ix in bins.items():
            rows[a+"/"+name]=dict(points=ix.sum(),positive=(ix&y).sum(),pct=pct[ix].sum(),
                paid=(paid&ix).sum(),before=(ref&ix).sum(),kept=(paid&ix&ref).sum(),
                positive_paid=(paid&ix&y).sum(),positive_before=(ref&ix&y).sum(),
                positive_kept=(ref&paid&ix&y).sum(),positive_pct=pct[ix&y].sum())
        spans=np.diff(np.r_[0,np.flatnonzero(v[1:]!=v[:-1])+1,n])
        peaks=np.flatnonzero((v>np.r_[-np.inf,v[:-1]])&(v>=np.r_[v[1:],-np.inf]))
        k=len(m.alarm13.runs(base>m.score14.threshold(base)))
        chosen=np.sort(peaks[np.argsort(-v[peaks],kind="stable")[:k]])
        single=t.singles
        profile=dict(samples=n,runs=len(spans),flat_points=spans[spans>1].sum(),sum_square=(spans**2).sum(),
                     singles=len(single),budget=k,selected=len(chosen),positive=y[chosen].sum(),
                     signed=0,absolute=0,nearest=0,exact=0,within1=0,within2=0)
        if len(chosen):
            j=chosen.searchsorted(single)
            left=chosen[np.maximum(0,j-1)]-single
            right=chosen[np.minimum(len(chosen)-1,j)]-single
            dt=np.where(abs(left)<=abs(right),left,right)
            profile.update(nearest=len(dt),signed=dt.sum(),absolute=abs(dt).sum(),exact=(dt==0).sum(),
                           within1=(abs(dt)<=1).sum(),within2=(abs(dt)<=2).sum())
        rows[a+"/peaks"]=profile
    return rows

def setup(b):
    b.phases=load(H/"phase21_read/done.json",b.op21["books"]["phase21_read"])["files"]
    b.phase_gpu=load(H/"phase21/done.json",b.op21["books"]["phase21"])["files"]
    assert set(b.phases)==b.repeat

def inspect(b,k):
    y,_,legacy=m.arrays(k,b.items[k])
    y=y.astype(bool)
    x=b.ranks(k)
    r=d20.pair_rows(y,legacy["J14"],{a:x[a] for a in NEW})
    r["support"]=support(y,legacy["J14"],x)
    r["phase"]={}
    if k in b.phases:
        d=arrays(H/"phase21_read"/(k+".npz"),b.phases[k]["output"])
        gpu=load(H/"phase21"/(k+".json"),b.phase_gpu[k])
        images=arrays(H/"phase21"/(k+".npz"),gpu["out"])
        r["phase"]=phase(y,x,d,images)
    return r

if __name__=="__main__":
    eval21.run("diagnose",inspect,*sys.argv[1:],setup=setup)
