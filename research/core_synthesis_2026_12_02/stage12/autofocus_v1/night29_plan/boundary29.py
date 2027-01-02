"""Local boundary proposal and restricted ranking. Training-free CPU reference."""
from dataclasses import dataclass
import numpy as np
from field29 import vec, pct, WIDTHS


def peaks(x, threshold):
    """Left representative of a local maximum plateau. Invalid/edge sides are censored."""
    z=np.asarray(x,float)
    edges=np.r_[0,np.flatnonzero(z[:-1]!=z[1:])+1,len(z)]
    l,r=edges[:-1],edges[1:]
    ok=(l>0)&(r<len(z))
    l,r=l[ok],r[ok]
    return l[(z[l]>=threshold)&(z[l]>z[l-1])&(z[l]>z[r])]


def contrast(grid):
    """Return candidate cut coordinates (right hand side begins here), and strength."""
    v=grid.cols.reshape(-1,30)
    pre=np.vstack((np.zeros((1,30)),np.cumsum(v,axis=0)))
    strength=np.zeros(len(v))
    if len(v)==0:
        return np.empty(0,int),np.empty(0,float)
    for h in (2,4,8):
        t=np.arange(h,len(v)-h+1)
        norm=np.linalg.norm((pre[t+h]-2*pre[t]+pre[t-h])/h,axis=1)
        crossed=((t-h)//15!=(t+h-1)//15)
        # h=8 has no within-frame windows. Rank this group separately.
        for m in (crossed,~crossed):
            if m.sum()>=8:
                strength[t[m]]=np.maximum(strength[t[m]],pct(norm[m]))
    where=peaks(strength,.90)
    return int(grid.starts[0])+where*grid.pitch,strength[where]


def align(first,second,pitch):
    """Match within a pitch in both directions, collapse duplicates at integer midpoint."""
    found={}
    for (a,f),(b,g) in ((first,second),(second,first)):
        for i,t in enumerate(a):
            lo,hi=np.searchsorted(b,[t-pitch,t+pitch+1])
            if hi>lo:
                j=min(range(lo,hi),key=lambda j:(-g[j],abs(t-b[j]),b[j]))
                x=int((t+b[j])//2)
                found[x]=max(found.get(x,0.),min(float(f[i]),float(g[j])))
    return np.array(sorted(found),int),found


class Means:
    def __init__(self,grid):
        self.grid=grid
        v=grid.cols.reshape(-1,30)
        self.prefix=np.vstack((np.zeros((1,30)),np.cumsum(v,axis=0)))

    def margin(self,l,r):
        g=self.grid
        if len(g.starts)==0:
            return None
        p,start=g.pitch,int(g.starts[0])
        # Select columns whose centers fall in [l,r).
        i=(l-start-p//2+p-1)//p
        j=(r-start-p//2+p-1)//p
        size=j-i
        end=((j+14)//15)*15
        begin=(i//15)*15
        if size<2 or begin-size<0 or end+size>=len(self.prefix):
            return None
        def mean(a):
            return (self.prefix[a+size]-self.prefix[a])/size
        left,center,right=mean(begin-size),mean(i),mean(end)
        a=min(np.linalg.norm(center-left),np.linalg.norm(center-right))
        b=np.linalg.norm(left-right)
        return float((a-b)/(a+b)) if a+b>0 else 0.


@dataclass(frozen=True)
class Box:
    anchor:int
    left:int
    right:int
    width:int
    quality:float


def proposals(bank,anchors,require_return=True):
    """All old anchors are queried, each receives at most one interval. No ground truth."""
    cuts,stats={},{}
    n=bank[60,0].n
    for w in WIDTHS:
        a,b=bank[w,0],bank[w,1]
        if a.n!=n or b.n!=n or a.width!=w or b.width!=w:
            raise ValueError('inconsistent grid')
        if len(a.starts) and len(b.starts) and (int(a.starts[0])-int(b.starts[0]))%w==0:
            raise ValueError('duplicate phase')
        cuts[w]=align(contrast(a),contrast(b),a.pitch)
        stats[w]=Means(a),Means(b)
    fine,q=cuts[60]
    def refine(x,p):
        a,b=np.searchsorted(fine,[x-p,x+p+1])
        if a>=b:
            return x
        return min(fine[a:b],key=lambda y:(-q[y],abs(x-y),y))
    out=[]
    old=set()
    for anchor in anchors:
        t=int(anchor)
        if not 0<=t<n or t!=anchor or t in old:
            raise ValueError('invalid anchor list')
        old.add(t)
        candidates=[]
        for w in WIDTHS:
            pos,weight=cuts[w]
            j=np.searchsorted(pos,t,side='right')
            for a in pos[max(0,j-2):j]:
                for b in pos[j:j+2]:
                    l,r=(a,b) if w==60 else (refine(a,w//15),refine(b,w//15))
                    if not (l<=t<r and r-l<=8*w):
                        continue
                    u,v=(z.margin(int(l),int(r)) for z in stats[w])
                    if u is None or v is None or (require_return and min(u,v)<=0):
                        continue
                    strength=min(weight[a],weight[b])
                    if require_return:
                        strength*=min(u,v)
                    candidates.append(Box(t,int(l),int(r),w,float(strength)))
        if candidates:
            out.append(min(candidates,key=lambda z:(-z.quality,z.right-z.left,z.left,z.width)))
    return out


def variant(boxes,n,mode):
    if mode not in ('edge','center','mirror'):
        raise ValueError('mode')
    out=[]
    for b in boxes:
        k=b.right-b.left
        t=b.anchor
        l={'edge':b.left,'center':t-(k-1)//2,'mirror':2*t+1-b.right}[mode]
        l=max(0,min(l,n-k))
        out.append(Box(t,l,l+k,b.width,b.quality))
    return out


def local(base, boxes):
    """Non-overlapping transactions; local ranks only. Freeze entire top tie set."""
    x=vec(base)
    y=x.copy()
    used=np.zeros(len(x),bool)
    log=[]
    top=x.max()
    for b in sorted(boxes,key=lambda b:(-b.quality,b.right-b.left,b.left,b.anchor)):
        l,r=b.left,b.right
        if not (0<=l<=b.anchor<r<=len(x) and 0<=b.quality<=1):
            raise ValueError('box')
        pad=(r-l+3)//4
        a,h=l-pad,r+pad
        if a<0 or h>len(x) or used[a:h].any():
            continue
        used[a:h]=True
        ids=np.arange(a,h)
        ids=ids[x[ids]!=top]
        if len(ids)>1:
            inside=(ids>=l)&(ids<r)
            priority=pct(x[ids])+.25*b.quality*inside
            dest=ids[np.lexsort((ids,-x[ids],-priority))]
            y[dest]=np.sort(x[ids])[::-1]
        log.append((int(a),int(l),int(r),int(h)))
    return y,log
