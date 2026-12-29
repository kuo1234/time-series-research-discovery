"""Candidates from a single anonymous array. No dataset metadata or event input."""
import os
for var in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[var]="1"
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results"
sys.path.insert(0,str(ROOT.parent/"amve_cpu10"))
import predict as ten
from predict import np, rules, prev, pack, digest, atomic
from scipy.ndimage import uniform_filter1d

BANK = prev.load((ten.OUT/"cal.json").read_bytes())["fit"]
REF = tuple(np.array(q)[:,None] for q in BANK)
CUT = {k: a[1][1] for g,k,q,n,r,a in prev.load((ten.OUT/"thresholds.json").read_bytes())
       if g=="NOISE" and q==5}
POS,B,DIST,VALLEY,NEAR,CONTEXT,STEP,WIDTH,SHORT,REGION,SHAPE=range(11)
COUNT=6


def candidate(x, check=False):
    # The original output runs first, exactly as in CPU10. Do not feed any result back.
    mu,s=rules.location(x)
    legacy=rules.route((x-mu)/s)
    pts=rules.choose(legacy)
    k=int(legacy[0].max()>=3.5)
    lock=(pts,k)
    legal=ten.allowed(x.shape[1],lock)[1]
    y=x[4:]
    z=np.clip((y-REF[0])/REF[1],0,12)
    n=y.shape[1]
    coarse=np.minimum(z[0],z[1]) if n>=2640 else z[0]
    bank=np.maximum(ten.sustained(coarse),ten.sustained(z[2]))
    noise=int(np.searchsorted([1.15,1.45],np.median(ten.texture(y))))
    out=np.zeros((COUNT,11))
    out[:,POS]=-1
    out[:,B]=-1
    # Local component and saddle evidence use the visual long lanes only.
    light=y.mean(0)
    ridge=uniform_filter1d(light,size=19)
    short=x[:4].mean(0)
    # Split windows into islands. Compare nearby shoulders of each plausible island.
    # Old anchors never change, even when a whole island is rejected.
    old=np.asarray(pts,dtype=int)
    def describe(c,score,short_score=0.):
        if old.size:
            dist=int(np.min(np.abs(old-c)))
        else:
            dist=n+1
        high=max(0.1,float(ridge[c]))
        cutoff=max(1.1,.43*high)
        l,r=c-30,c+31
        if ridge[c]>=cutoff:
            left=np.flatnonzero(ridge[:c]<cutoff)
            right=np.flatnonzero(ridge[c:]<cutoff)
            l=min(l,int(left[-1]+1) if left.size else 0)
            r=max(r,c+int(right[0]) if right.size else n)
        # Core area and both shoulders, with a small transition gap.
        inner=slice(l+6,r-6)
        u=short[inner]
        v=light[inner]
        a=u.mean()
        h=v.mean()
        flanks=[]
        if l>=31:
            flanks.append(slice(max(0,l-125),l-7))
        if r<=n-31:
            flanks.append(slice(r+7,min(n,r+125)))
        da=a-np.mean([short[w].mean() for w in flanks]) if flanks else a
        dh=h-np.mean([light[w].mean() for w in flanks]) if flanks else h
        # Compare the two halves independently to reduce reliance on a single high stroke.
        middle=len(u)//2
        shape=da-.5*abs(u[:middle].mean()-u[middle:].mean())
        saddle=-1.
        near=-1.
        in_region=0
        for p in pts:
            a0,b0=sorted((p,c))
            low=float(ridge[a0+min(6,(b0-a0)//3):b0+1-min(6,(b0-a0)//3)].min())
            side=float(ridge[p])
            near=max(near,side/high)
            saddle=max(saddle,low/max(1.7,high))
            if l-4<=p<r+4:
                in_region=1
        return [int(c),round(float(score),8),dist,saddle,near,da,dh,r-l,short_score,in_region,shape],l,r
    avail=bank[legal-30].copy()
    for j in range(COUNT-1):
        i=avail.argmax()
        if avail[i]<0:
            break
        c=int(legal[i])
        out[j],l,r=describe(c,avail[i])
        # Alternate islands, not the same high plateau sampled every 61 points.
        avail[(legal>=min(c-60,l)) & (legal<max(c+61,r))]=-1
    # An optional left-over map peak is a separate ablation. Same 61-point geometry.
    c=int(legal[legacy[1][legal].argmax()])
    out[-1]=describe(c,bank[c-30],float(legacy[1][c]))[0]
    if check:
        locks=ten.frozen(x)
        loc,vals,sig=ten.long_maps(y,REF,locks)
        assert locks[0]==lock and noise==sig
        assert loc[1,1]==out[0,POS] and vals[1,1]==out[0,B]
        assert np.all(np.isin(out[out[:,POS]>=0,POS],legal))
    return [n,noise,k,len(pts),*(pts+[-1]*(2-len(pts)))],out
