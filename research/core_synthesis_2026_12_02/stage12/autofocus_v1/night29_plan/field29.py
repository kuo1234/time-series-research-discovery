"""Anchor-free visual recurrence on regular L4 grids. No ranking, tags or raw signals."""
from dataclasses import dataclass
import math
import numpy as np

WIDTHS = (60, 240, 960)
ARMS = ('field','freq','span','shuffle')


def vec(x, n=None):
    a = np.asarray(x)
    if (a.ndim!=1 or a.size==0 or a.dtype.kind not in 'iuf' or
            not np.isfinite(a).all() or n is not None and len(a)!=n):
        raise ValueError('aligned finite vector required')
    return a.astype(np.float64,copy=False)


def pct(x):
    a = vec(x)
    _,ix,k = np.unique(a,return_inverse=True,return_counts=True)
    return ((np.cumsum(k)-.5*k)/len(a))[ix.reshape(-1)]


@dataclass(frozen=True)
class Grid:
    n: int
    width: int
    starts: np.ndarray
    cols: np.ndarray

    def __post_init__(self):
        a,z = np.asarray(self.starts),np.asarray(self.cols)
        if (self.width not in WIDTHS or self.n<1 or a.ndim!=1 or a.dtype.kind not in 'iu'
                or (len(a)>0 and (a[0]<0 or int(a[-1])+self.width>self.n))
                or np.any(np.diff(a.astype(np.int64))!=self.width)
                or z.shape!=(len(a),15,30) or z.dtype.kind not in 'iuf'
                or not np.isfinite(z).all()):
            raise ValueError('regular contiguous frames only; remove extra tail before use')
        object.__setattr__(self,'starts',a.astype(np.int64,copy=False))
        object.__setattr__(self,'cols',z.astype(float,copy=False))

    @property
    def pitch(self):
        return self.width//15

    def paint(self, x):
        a = vec(x,15*len(self.starts))
        t = int(self.starts[0])
        out = np.full(self.n,np.nan)
        out[t:t+len(a)*self.pitch] = np.repeat(a,self.pitch)
        return out


def confinement(g,k,s):
    """Negative log CDF of inclusive span of k distinct frames among g."""
    if not (1<=k<=s<=g and (k!=1 or s==1)):
        raise ValueError('invalid frame support')
    if k==1 or s==g:
        return 0.
    # count = C(s-1,k-1) * ((g-s+1)+(s-k)/k)
    def logchoose(n,r):
        return math.lgamma(n+1)-math.lgamma(r+1)-math.lgamma(n-r+1)
    return max(0.,logchoose(g,k)-logchoose(s-1,k-1)-math.log((g-s+1)+(s-k)/k))


def one_code(code, perm):
    """All occurrences in one frame count once. Permute frame positions, not features."""
    z = np.asarray(code)
    if z.ndim!=2 or z.shape[1]!=15 or z.dtype.kind not in 'iu' or np.any((z<0)|(z>=64)):
        raise ValueError('6-bit visual codes')
    g = len(z)
    if g<1 or np.asarray(perm).dtype.kind not in 'iu' or not np.array_equal(np.sort(perm),np.arange(g)):
        raise ValueError('frame permutation')
    present = np.zeros((g,64),bool)
    present[np.arange(g)[:,None],z] = True
    tab = np.zeros((4,64))
    for h in np.flatnonzero(present.any(axis=0)):
        t = np.flatnonzero(present[:,h])
        k = len(t)
        freq = math.log(g/k)
        def score(ix):
            return math.log1p(confinement(g,k,int(ix.max()-ix.min()+1)))
        c = score(t)
        tab[:,h] = (freq+c,freq,c,freq+score(np.asarray(perm)[t]))
    return tab[:,z]


def view(grid):
    g = len(grid.starts)
    if g<4:
        return None
    x = grid.cols-np.median(grid.cols,axis=0)
    x = x.reshape(-1,30)
    accum = np.zeros((len(ARMS),len(x)))
    keys = np.random.Generator(np.random.PCG64(2910)).standard_normal((16,30,6))
    order = np.random.Generator(np.random.PCG64(2911)).permutation(g)
    for a in keys:
        bits = (x@a)>0
        code = (bits@(1<<np.arange(6))).reshape(g,15)
        accum += one_code(code,order).reshape(len(ARMS),-1)
    return {k:grid.paint(pct(v/len(keys))) for k,v in zip(ARMS,accum)}


def field(bank):
    """bank[(width,phase)] -> Grid. No support contributes neutral 0.5."""
    if set(bank)!={(w,p) for w in WIDTHS for p in (0,1)} or len({g.n for g in bank.values()})!=1:
        raise ValueError('six views required')
    n=bank[60,0].n
    total = {k:np.zeros(n) for k in ARMS}
    counts = np.zeros(n,dtype=np.int16)
    for (w,p),g in sorted(bank.items()):
        if w!=g.width:
            raise ValueError('width mismatch')
        if p and len(g.starts) and len(bank[w,0].starts) and (
                (int(g.starts[0])-int(bank[w,0].starts[0]))%w==0):
            raise ValueError('duplicate phase')
        scores = view(g)
        if scores is not None:
            live = np.isfinite(scores['field'])
            counts += live
            for k in ARMS:
                total[k][live] += scores[k][live]
    return {k:np.divide(v,counts,out=np.full(n,.5),where=counts>0)
            for k,v in total.items()},counts


def soft_order(base,evidence,valid):
    """Geometric mean of two descending midranks, preserving old score multiset."""
    x = vec(base)
    e = vec(evidence,len(x))
    v = np.asarray(valid)
    if v.shape!=x.shape or v.dtype.kind!='b':
        raise ValueError('support')
    ids = np.flatnonzero(v & (x<x.max()))
    out = x.copy()
    if len(ids)>1 and np.ptp(e[ids])>0:
        a,b = x[ids],e[ids]
        priority = (1-pct(a))*(1-pct(b))
        dest = np.lexsort((ids,-a,priority))
        out[ids[dest]] = np.sort(a)[::-1]
    return out
