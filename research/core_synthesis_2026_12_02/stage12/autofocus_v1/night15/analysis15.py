"""Shared scoring-side statistics. Every input vector is one observation per file."""
import csv
from pathlib import Path
import numpy as np


def cluster(names):
    labels, ix, counts = np.unique(names, return_inverse=True, return_counts=True)
    n = len(labels)
    draws = np.random.default_rng(15).multinomial(n, [1/n]*n, size=10000)
    return ix, counts, draws


def stats(c, x):
    ix, counts, draws = c
    sums = np.bincount(ix, weights=x)
    means = sums/counts
    raw = draws@sums / (draws@counts)
    macro = draws@means / len(counts)
    lo,hi = np.quantile(raw,[.025,.975])
    elo,ehi = np.quantile(macro,[.025,.975])
    omit = (sums.sum()-sums)/(len(x)-counts)
    pos = np.argsort(-sums,kind="stable")[:2]
    keep = ~np.isin(ix,pos[sums[pos]>0])
    p = (1+np.count_nonzero(abs(raw-x.mean()) >= abs(x.mean())))/(1+len(draws))
    return dict(mean=x.mean(), lo=lo, hi=hi, equal=means.mean(), equal_lo=elo, equal_hi=ehi,
                positive=int((sums>0).sum()), negative=int((sums<0).sum()), tie=int((sums==0).sum()),
                loo_min=omit.min(), loo_max=omit.max(), trim=x[keep].mean() if keep.any() else "NA",
                wins=int((x>0).sum()), losses=int((x<0).sum()), ties=int((x==0).sum()),
                worst=x.min(), worst10=np.sort(x)[:10].mean(), best=x.max(), p=p)


def holm(p):
    order = np.argsort(p, kind="stable")
    adj = np.empty(len(p))
    adj[order] = np.minimum(1.,np.maximum.accumulate(np.asarray(p)[order]*np.arange(len(p),0,-1)))
    return adj


def family(rows, label):
    for row,value in zip(rows,holm([r["p"] for r in rows]),strict=True):
        row.update(family=label, holm=value)


def select(z, arms, eligible):
    """Post-hoc bound. First available maximum; fall back only if none eligible."""
    v = np.array([z[a] for a in arms])
    chosen = np.where(eligible.any(axis=0),np.where(eligible,v,-np.inf).argmax(axis=0),len(arms))
    v = np.vstack([v,z["M2"]])
    return np.array(list(arms)+["M2"])[chosen], v[chosen,np.arange(len(chosen))]


def dense(y):
    ids = np.cumsum(np.diff(y.astype(int),prepend=0)>0)*y
    ix = np.flatnonzero(y & (np.bincount(ids)[ids] == 1))
    flags = np.zeros(len(y), bool)
    close = np.diff(ix) <= 60
    flags[ix[:-1][close]] = flags[ix[1:][close]] = True
    return flags


def gate(g):
    g = np.asarray(g)
    return (g>0).astype(int)+(g>=.5)+(g==1)


def head(arm,ref="absolute",policy="get_metrics",panel="U350",n=350):
    return dict(panel=panel, arm=arm, reference=ref, policy=policy, n=n, status="OK" if n else "EMPTY")


def save(path, records):
    fields = list(dict.fromkeys(k for r in records for k in r))
    assert records and all({"panel","arm","reference","policy","n","status"} <= r.keys() for r in records)
    with Path(path).open("x",encoding="utf8",newline="") as f:
        w = csv.DictWriter(f,fieldnames=fields,restval="NA",lineterminator="\n")
        w.writeheader()
        w.writerows(records)
