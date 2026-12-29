"""REL4 host kernel. Private indices only. No labels, event IDs, or raw samples."""
from itertools import product
from operator import index
import json
import numpy as np
from scipy.stats import rankdata


def choose(v, start, before, others, edits=2, lock=False):
    """Cardinality and spacing constrained DP. Exact optimum of this visual proxy."""
    k = len(before)
    required = {min(before),max(before)} if lock and before else set()
    # (remaining blocked positions, selected count, insertions) -> score, tuple
    layer = {(0,0,0):(0,())}
    for i in range(start,start+61):
        tab = {}
        for (gap,n,used),(value,points) in layer.items():
            for on in (False,True):
                if not on and i in required:
                    continue
                if on and (gap or n>=k or any(abs(i-t)<3 for t in others)):
                    continue
                extra = used+int(on and i not in before)
                if extra>edits:
                    continue
                key = (2 if on else max(0,gap-1),n+int(on),extra)
                cand = (value+int(v[i]) if on else value, points+(i,) if on else points)
                if key not in tab or (-cand[0],cand[1])<(-tab[key][0],tab[key][1]):
                    tab[key] = cand
        layer = tab
    return min((-value,used,points) for (_,n,used),(value,points) in layer.items() if n==k)[2]


def valid(points):
    return len(points)==25 and all(b-a>=3 for a,b in zip(points,points[1:]))


def build(starts, marks, ink, fine, local, lock=False):
    s = sorted(map(index,starts))
    pts = tuple(sorted(map(index,marks)))
    x = [np.asarray(t,dtype=float) for t in (ink,fine,local)]
    n = len(x[0])
    if len(s)!=5 or s[0]<0 or s[-1]+61>n or any(b-a<61 for a,b in zip(s,s[1:])):
        raise ValueError("five legal nonoverlapping windows required")
    if not valid(pts) or any(not any(a<=i<a+61 for a in s) for i in pts):
        raise ValueError("invalid CTX receipt")
    if any(v.shape!=(n,) or not np.isfinite(v).all() for v in x):
        raise ValueError("bad maps")
    a,b,c = [(rankdata(v)-.5)/n for v in x]
    maps = [np.rint(1e6*v).astype(int) for v in (.5*a+.5*np.minimum(b,c), .25*a+.75*c)]
    result = []
    for t in s:
        before = tuple(p for p in pts if t<=p<t+61)
        others = [p for p in pts if p not in before]
        prop = [choose(v,t,before,others,lock=lock) for v in maps]
        options = list(dict.fromkeys([before,*prop]))
        result.append(dict(start=t, choices=options, vit=options.index(prop[0]), local=options.index(prop[1])))
    return result


def combine(rows, indices):
    if len(rows)!=5 or len(indices)!=5:
        raise ValueError("budget")
    out = []
    for row,i in zip(rows,indices):
        if type(i) is not int or not 0<=i<len(row["choices"]):
            raise ValueError("index")
        before = row["choices"][0]
        v = row["choices"][i]
        if len(v)!=len(before) or len(set(v)-set(before))>2 or not all(row["start"]<=p<row["start"]+61 for p in v):
            raise ValueError("changed window or payment")
        out.extend(v)
    if not valid(out):
        raise ValueError("cross-window conflict")
    return tuple(out)


def feasible(rows):
    for ids in product(*(range(len(r["choices"])) for r in rows)):
        try:
            x = combine(rows,ids)
        except ValueError as e:
            if str(e)!="cross-window conflict":
                raise
            continue
        yield ids,x


def project(rows, votes):
    # Prefer most supported windows, then most original windows, then stable indices.
    if len(votes)!=5 or any(type(i) is not int or not 0<=i<len(r["choices"]) for r,i in zip(rows,votes)):
        raise ValueError("invalid vote list")
    return min((sum(j!=i for i,j in zip(votes,ids)),sum(i!=0 for i in ids),ids,x)
               for ids,x in feasible(rows) if all(i in (0,j) for i,j in zip(ids,votes)))[2:]


def consensus(views, size):
    """Each receipt is (view, ordered indices on the image, stop reason, JSON string).
    Host verifies each image digest and the mapping before calling."""
    names = "ABC"[:size]
    if size not in (2,3) or len(views)!=4 or {r[0] for r in views}!={"F0","F1","R0","R1"}:
        raise ValueError("view set")
    result = []
    for _,order,finish,text in views:
        if sorted(order)!=list(range(size)):
            raise ValueError("mapping")
        if finish!="stop" or type(text) is not str:
            return 0,"technical"
        try:
            obj = json.loads(text,object_pairs_hook=tuple)
        except (ValueError,RecursionError):
            return 0,"technical"
        if obj not in [(("pick",letter),) for letter in names+"U"]:
            return 0,"invalid"
        key = obj[0][1]
        result.append(-1 if key=="U" else order[names.index(key)])
    if len(set(result))!=1 or result[0]==-1:
        return 0,"abstain"
    return result[0],"agree"
