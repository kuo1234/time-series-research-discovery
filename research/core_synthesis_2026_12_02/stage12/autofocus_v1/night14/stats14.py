"""Paired source inference and equal-rank movement on the original time axis."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'night13'))
import ranktables as prior


def paired(sources):
    names,ix = np.unique(sources,return_inverse=True)
    n = len(names)
    assert n>=2
    draws = np.random.default_rng(14).integers(n,size=(10000,n))
    weights = np.zeros((len(draws),n))
    np.add.at(weights,(np.arange(len(draws))[:,None],draws),1.)
    return ix,np.bincount(ix),weights


def stats(c,x):
    row = prior.stats(c,x)
    row['tie'] = len(c[1])-row['positive']-row['negative']
    return row


def groups(rows):
    masks = prior.partitions(rows)
    sub = np.array([r['n']<2640 for r in rows])
    return dict(masks,substitute=sub,two_scales=~sub)


def top(v):
    order = np.empty(len(v),int)
    order[np.argsort(-v,kind='stable')] = np.arange(len(v))
    return order


def geometry(y):
    ids = np.cumsum(np.diff(y.astype(int),prepend=0)>0)*y
    return ids,prior.classification(y),y & (np.bincount(ids)[ids]==1)


def region_moves(y,a,b,k,geom=None):
    ids,regions,single = geom if geom is not None else geometry(y)
    old,new = a<k,b<k
    before,after = set(ids[old])-{0},set(ids[new])-{0}
    enter,leave = new&~old,old&~new
    assert enter.sum()==leave.sum()
    out = dict(k=k,enter=int(enter.sum()),gain=len(after-before),lost=len(before-after),
               old=len(before),new=len(after),true=int(y[new].sum()),prior_true=int(y[old].sum()))
    for tag,where in [('in',enter),('out',leave)]:
        bins = np.bincount(regions[where],minlength=5)
        for name,n in zip(('exterior','valley','edge','core','short'),bins,strict=True):
            out[tag+'_'+name] = int(n)
        out[tag+'_single'] = int(single[where].sum())
    return out
