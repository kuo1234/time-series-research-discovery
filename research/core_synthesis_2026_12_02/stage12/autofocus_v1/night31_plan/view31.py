"""Geometry and accounting only. No reconstruction of missing image evidence."""
import numpy as np
from fusion31 import WIDTHS, require, vec


def pitch(w):
    require(type(w) is int and w in WIDTHS, "width")
    return w//15


def offsets(w):
    p = pitch(w)
    h = p//2
    return {"PAIR": (0,h), "LITERAL": (0,1,2,3), "EVEN": (0,2,4,6),
            "FOUR": tuple(j*p//4 for j in range(4)),
            "REPEAT": (0,h,p,p+h), "FULL": tuple(range(p)),
            "FULL_REPEAT": tuple(j*h for j in range(p))}


def grid(n,w):
    pitch(w)
    require(type(n) is int and n>0, "length")
    return tuple(range(o,n-w+1,w) for o in (0,w//2))


def axis_images(n,w):
    return sum(len(v) for v in grid(n,w))


def geometry(n,w,c,name):
    require(type(c) is int and type(n) is int and n>0, "integer coordinates")
    off = offsets(w)[name]
    starts = c - w//2 + np.array(off, dtype=np.int64)
    points = np.arange(c-4, c+5)
    col = (points[None,:] - starts[:,None])//pitch(w)
    require(starts.min() >= 0 and starts.max()+w <= n, "incomplete frame")
    require(((col>=1) & (col<=13)).all(), "not interior")
    return starts, points, col


def choose(base, excluded, w, c, name, energy):
    x = vec(base)
    eligible = ~vec(excluded,len(x),True)
    starts, ids, cols = geometry(len(x),w,c,name)
    v = np.asarray(energy)
    require(v.shape==(len(starts),13) and v.dtype.kind in "fiu" and
            np.isfinite(v).all() and (v>=0).all(), "13 column energies per image")
    keep = eligible[ids]
    if not keep.any():
        return -1, 0, 0
    ids, cols = ids[keep], cols[:,keep]
    before = (v[:,:,None] < v[:,None,:]).sum(1)
    same = (v[:,:,None] == v[:,None,:]).sum(1)
    quality = np.take_along_axis((before + (same+1)*.5)/13,cols-1,axis=1).min(0)
    t = ids[np.lexsort((ids,-x[ids],-quality))[0]]
    return int(t), int((quality==quality.max()).sum()), len(np.unique(cols.T,axis=0))


def matrix():
    for w in WIDTHS:
        for name, off in offsets(w).items():
            _, _, col = geometry(300,w,150,name)
            yield (w, pitch(w), name, " ".join(map(str,off)), len(off),
                   len(set(i%pitch(w) for i in off)),len(np.unique(col.T,axis=0)))


if __name__=="__main__":
    import csv,sys
    f=csv.writer(sys.stdout,lineterminator="\n")
    f.writerow(["width","pitch","method","offsets","images","residues","cells_9"])
    f.writerows(matrix())
