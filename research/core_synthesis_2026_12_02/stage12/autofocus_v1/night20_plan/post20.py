"""Evaluation process only, after S2. Never import from the blind predictor.

An inversion is negative > positive. Costs use integer half-pair units.
The last two columns partition net CHANGE by whether the old scores were tied.
They do not decompose AP or VUS-PR, or distinguish gross swaps within strict pairs.
"""
import numpy as np


def _cost(pos, neg):
    u = np.sort(neg)
    left, right = (np.searchsorted(u, pos, side=s) for s in ("left","right"))
    return int((2*len(u)-left-right).sum()), int((right-left).sum())


def _strata(y):
    pos = np.flatnonzero(y)
    lab = np.zeros(len(y), dtype=int)
    ends = np.flatnonzero(np.diff(np.r_[False,y,False].astype(int))).reshape(-1,2)
    width = np.diff(ends,axis=1).ravel()
    lab[pos] = np.repeat(np.where(width==1,1,np.where(width<=60,2,3)), width)
    t = np.arange(len(y))
    ext = np.r_[-len(t)-61, pos, 2*len(t)+61]
    k = np.searchsorted(ext, t)
    near = np.minimum(t-ext[k-1], ext[k]-t) <= 60
    return lab, near


def pairs(y, base, new):
    y, base, new = map(np.asarray, (y, base, new))
    if (y.ndim != 1 or not len(y) or not np.isin(y,[0,1]).all() or
            any(x.shape != y.shape or not np.isfinite(x).all() for x in (base,new))):
        raise ValueError("post20 inputs")
    y = y.astype(bool)
    lab, near = _strata(y)
    result = []
    for zone, neg in (("near", ~y & near), ("far", ~y & ~near)):
        for g in (1,2,3):
            pos = lab == g
            a,b = base[pos],base[neg]
            c,d = new[pos],new[neg]
            count = len(a)*len(b)
            before, tied = _cost(a,b)
            after, _ = _cost(c,d)
            # Lexicographic ordering leaves old STRICT comparisons untouched.
            if tied:
                joint = np.rec.fromarrays([base,new], names="old,new")
                refined, _ = _cost(joint[pos],joint[neg])
            else:
                refined = before
            result.append(dict(zone=zone, group=g, pairs=count, old_tied=tied,
                               old_cost2=before, new_cost2=after, tie_delta2=refined-before,
                               strict_delta2=after-refined))
    return result


def selfcheck():
    rng = np.random.default_rng(20)
    y = np.zeros(411, dtype=int)
    y[0] = 1
    y[64:67] = 1
    y[340:] = 1
    for q in (y,y*0,y*0+1):
        for k in (1,3,50):
            a,b = rng.integers(k,size=(2,len(y)))
            rows = pairs(q,a,b)
            assert sum(r["pairs"] for r in rows) == q.sum()*(len(q)-q.sum())
            lab, near = _strata(q.astype(bool))
            for r in rows:
                i = np.flatnonzero(lab==r["group"])
                j = np.flatnonzero((q==0)&(near==(r["zone"]=="near")))
                old,new = (1+np.sign(x[j]-x[i,None]) for x in (a,b))
                assert int((old==1).sum()) == r["old_tied"]
                assert old.sum() == r["old_cost2"] and new.sum() == r["new_cost2"]
                assert (new-old)[old==1].sum() == r["tie_delta2"]
                assert (new-old)[old!=1].sum() == r["strict_delta2"]
    print("PASS post-only pair decomposition vs explicit enumeration")


if __name__ == "__main__":
    selfcheck()
