"""Phase-matched tile geometry. Missing query sides are also hidden on every donor."""
import numpy as np
from review25 import need


def tiles(n, box, split=True, edges=True):
    """Do not use partial support. All donor spans avoid the entire parent and query flanks.
    Return list of (geom, left_seen, right_seen). Negative query indices never occur.
    """
    l,r,p = map(int,box)
    need(0 <= l <= p < r <= n, 'coordinates')
    for parts in ([1,2,4] if split else [1]):
        if parts > 1 and (r-l)//parts < 8:
            break
        bounds = np.linspace(l,r,parts+1,dtype=int)
        result = []
        for a,b in zip(bounds[:-1],bounds[1:]):
            c = max(8,int(b-a))
            if n < c:
                return None
            u = int(np.clip(a-(c-(b-a))//2,0,n-c))
            f = min(64,max(8,(c+3)//4))
            left = u >= f
            right = u+c+f <= n
            if (not edges and not (left and right)) or not (left or right):
                break
            j = f if left else 0
            z = f if right else 0
            w = j+c+z
            lower,upper = min(l,u-j),max(r,u+c+z)
            t = np.r_[np.arange(lower-w,-1,-w,dtype=np.int64)[::-1],
                      np.arange(upper,n-w+1,w,dtype=np.int64)]
            if len(t) < 8:
                break
            if len(t) > 24:
                t = t[np.linspace(0,len(t)-1,24,dtype=int)]
            s = np.r_[u-j,t]
            # A tile without the original peak takes its own center by geometry.
            peak = p if a <= p < b else (a+b-1)//2
            h = min(16,c)
            offset = min(max(0, peak-u-h//2),c-h)
            g = np.stack([s,s+j,s+j+c,s+w,s+j+offset,s+j+offset+h],axis=1)
            result.append((g,bool(left),bool(right)))
        if len(result)==parts:
            return result
    return None
