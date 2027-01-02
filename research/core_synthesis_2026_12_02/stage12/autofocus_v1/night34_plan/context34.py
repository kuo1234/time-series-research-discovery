"""B24 support census and isolated W90 marker refinement. No fitting."""
import numpy as np
from common34 import check, digest, columns
from multiscale import ranks


def dwell(data, full=False):
    """A B24 tile is five W240 columns. Three complete tiles share a frame."""
    b,v=data['cuts'],data['mean']
    check(b.ndim==1 and b.dtype.kind=='i' and len(b)>=2 and b[0]==0 and b[-1]%3==0
          and (np.diff(b)>=2).all(), 'B24 complete grid')
    check(v.shape==(len(b)-1,896 if full else 900) and v.dtype.kind=='f' and np.isfinite(v).all(), 'B24 means')
    check(len(v)<=193, 'B24 cut limit')
    v=v.astype(float)
    ix=np.arange(1,len(v)-1,dtype=int)
    # Footprints include both neighbours, then round OUT to whole input frames.
    left,right = b[ix-1]//3, (b[ix+2]-1)//3
    length=np.diff(b)
    dist=np.maximum(0.,np.sum(v*v,1)[:,None]+np.sum(v*v,1)[None,:]-2*v@v.T)
    near=np.minimum(dist[ix,ix-1],dist[ix,ix+1])
    count=np.zeros((len(ix),3),np.int64)
    refs=np.full((len(ix),3,19),-1,np.int64)
    tails=np.full((len(ix),4),np.nan)
    for k,j in enumerate(ix):
        valid=(dist[j,ix]<.5*np.minimum(near,near[k])) & ((right<left[k])|(left>right[k]))
        # Entrance/exit similarity uses the adjacent segment's distance to S.
        entry=dist[j-1,ix-1]<.5*np.minimum(dist[j-1,j],dist[ix-1,ix])
        leave=dist[j+1,ix+1]<.5*np.minimum(dist[j+1,j],dist[ix+1,ix])
        # Independent triplets selected without looking at exit agreement.
        def disjoint(mask):
            last=-1
            use=[]
            for h in np.flatnonzero(mask):
                if left[h]>last:
                    use.append(h)
                    last=right[h]
            return np.array(use,dtype=int)
        state=disjoint(valid)
        src=disjoint(valid&entry)
        dst=src[leave[src]]
        for t,pool in enumerate((state,src,dst)):
            count[k,t]=len(pool)
            if len(pool)>=19:
                refs[k,t]=ix[pool[:19]]
        if count[k].min()<19:
            continue
        for t,pool in enumerate(refs[k]):
            tails[k,t]=(1+np.sum(length[pool]>=length[j]))/20
        # Rotate exit membership over the same independent entrance pool.
        # All exits matching gives no identifying variation; keep control missing.
        if len(dst)<len(src):
            shifts=[]
            for shift in range(1,len(src)):
                chosen=src[np.roll(leave[src],shift)][:19]
                shifts.append((1+np.sum(length[ix[chosen]]>=length[j]))/20)
            tails[k,3]=np.mean(shifts)
    return dict(parent=np.array(digest(data)), segment=ix, count=count, refs=refs, tails=tails)


def requests(short):
    # Two W90 views. DOT starts are original coordinates on the 8-point grid.
    a=short['DOT']
    check(a.ndim==1 and a.dtype.kind=='i' and len(a)<=4 and (a%8==0).all() and
          (np.diff(np.sort(a))>=64).all() and (a>=120).all() and (a+52<=short['n']).all(), 'DOT seats')
    return np.column_stack((a-41,a-38))


def refine(short, packet):
    starts=requests(short)
    check(packet['parent'].item()==digest(short) and packet['starts'].dtype.kind=='i'
          and np.array_equal(packet['starts'],starts), 'unsealed queries')
    crops=columns(packet['views'],(len(starts),2,3,15,30))
    out=dict(parent=np.array(digest(short)),views=np.array(digest(packet)))
    tie=np.array([3,4,2,5,1,6,0,7])
    score=[]
    for a, pair, positions in zip(short['DOT'],crops,starts):
        scores=[ranks(view)[:,(a+np.arange(8)-t)//6-1] for t,view in zip(positions,pair)]
        score.append(np.minimum(*scores).max(0))
    v=np.array(score).reshape(-1,8)
    for key,values in (('W90',v),('MIRROR',v[:,::-1])):
        out[key]=short['DOT']+tie[values[:,tie].argmax(1)]
    out['CENTER']=short['DOT']+3
    return out


def supported_pairs(segments,blind,res,y):
    """ISOLATED ONLY. Case/control inventory after blind episode support is sealed."""
    from common34 import runs, vector, top
    check(blind['parent'].item()==digest(segments),'triplet parent')
    n=len(y)
    check(y.shape==(n,) and np.isin(y,[0,1]).all(),'labels')
    vector(res,n)
    b=segments['cuts']
    check(b[-1]//3==n//240,'W240 grid')
    v=segments['mean'].astype(float)
    t=b*80
    ix=blind['segment']
    candidates=ix[np.isfinite(blind['tails']).all(1)]
    q=np.r_[0,np.cumsum(y.astype(int))]
    old=top(res)
    length=np.diff(t)
    negative=[h for h in candidates if q[t[h+1]]==q[t[h]]]
    # Same center-state distance contract as the blind census.
    near={h:min(np.sum((v[h]-v[h+j])**2) for j in (-1,1)) for h in candidates}
    earlier={h:float(res[t[h]:t[h+1]].max()) for h in candidates}
    order=np.sort(res)
    rank={h:float(np.searchsorted(order,z,'right')/n) for h,z in earlier.items()}
    used=set()
    pairs=[]
    for a,z in runs(y):
        if not (61<=z-a<=960) or old[a:z].any():
            continue
        j=int(np.searchsorted(t,(a+z-1)//2,side='right')-1)
        if j not in near or j in used or 2*(min(z,t[j+1])-max(a,t[j]))<z-a:
            continue
        opts=[]
        for h in negative:
            if h in used or (b[h+2]-1)//3>=b[j-1]//3 and (b[j+2]-1)//3>=b[h-1]//3:
                continue
            if 10*abs(length[h]-length[j])>length[j] or min(9,int(rank[h]*10))!=min(9,int(rank[j]*10)):
                continue
            delta=np.sum((v[h]-v[j])**2)
            # A pair with both neighbours equivalent cannot isolate the context.
            def same_neighbour(step):
                gap=np.sum((v[h+step]-v[j+step])**2)
                scale=min(np.sum((v[i+step]-v[i])**2) for i in (j,h))
                return gap<.5*scale
            if same_neighbour(-1) and same_neighbour(1):
                continue
            if delta<min(near[h],near[j])/2:
                opts.append((delta,abs(length[h]-length[j]),abs(rank[h]-rank[j]),h))
        if opts:
            h=min(opts)[-1]
            used.update((j,h))
            pairs.append((j,h))
    return np.array(pairs,dtype=np.int64).reshape(-1,2)


def token_confirmation(segments, projected):
    """XT consumes only the same B24 cuts and existing unit-token segment means."""
    check(np.array_equal(segments['cuts'],projected['cuts']),'changed B24 boundaries')
    out=dwell(projected,full=True)
    out['b24']=np.array(digest(segments))
    return out
