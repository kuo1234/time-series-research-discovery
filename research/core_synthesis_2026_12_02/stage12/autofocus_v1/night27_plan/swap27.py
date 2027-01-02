"""Blind positional accounting. No mutation of the M2/O/score inputs."""
import numpy as np
from core27 import four, top, runs, score, ids, mask, peak_ids


def donors(base, strength, fixed, parents, protected, code="floor"):
    """Base determines membership. Strength determines representatives and donor priority."""
    b = score(base)
    x = score(strength,len(b))
    old = top(b,code)
    blocked = mask(fixed,len(b)).copy()
    frame = mask(parents,len(b))
    if protected:
        blocked |= frame | ~four(b).all(0) | (b==b.max()) | (x==x.max())
    supply = []
    for l,r in runs(old):
        first = l + np.argmax(x[l:r])
        points = np.array([l,r-1]) if protected else np.arange(l,r)
        valid = points[(points!=first)&~blocked[points]]
        if valid.size:
            supply.append(min(valid, key=lambda t:(x[t],-t)))
    return np.asarray(sorted(supply, key=lambda t:(x[t],-t)),int)


def exchange(old, fixed, incoming, outgoing, limit=None):
    """Static prefix exchange for D27 and for the P27-Z replay. Private log per offer."""
    before = mask(old,len(old))
    lock = mask(fixed,len(old))
    offer, donor = ids(incoming,len(old)),ids(outgoing,len(old))
    if np.any(~before[donor] | lock[donor]):
        raise ValueError("illegal donor")
    if limit is not None and (not isinstance(limit,(int,np.integer)) or limit<0):
        raise ValueError("bad limit")
    after,log,paid = before.copy(), [], []
    eligible_index = -1
    for t in offer:
        if not lock[t] and not before[t]:
            eligible_index += 1
        if lock[t]:
            stage = "locked"
        elif before[t]:
            stage = "already"
        elif not len(donor):
            stage = "no_donor"
        elif eligible_index>=len(donor):
            stage = "exhausted"
        elif limit is not None and eligible_index>=limit:
            stage = "trimmed"
        else:
            d = int(donor[len(paid)])
            paid.append((d,int(t)))
            after[d],after[t] = False,True
            stage = "paid"
        log.append((int(t),stage))
    if after.sum()!=before.sum() or np.any((after!=before)&lock):
        raise RuntimeError("budget or lock")
    return after, paid, log


def zoom_replay(j14, w_rx, historical_lock, offers):
    """P27-Z. offers[(width, arm)] is one legal index per common center, in sealed order."""
    b = score(j14)
    old = top(b)
    fixed = mask(historical_lock,len(b))
    widths = (15,30,60)
    if set(offers)!={(w,k) for w in widths for k in ("image","old","shift")}:
        raise ValueError("need all nine arms")
    seq = {k:ids(v,len(b)) for k,v in offers.items()}
    if len({len(v) for v in seq.values()})!=1 or any(old[v].any() for v in seq.values()):
        raise ValueError("center alignment / historical outside-pool requirement")
    d = donors(b,w_rx,fixed,np.zeros_like(fixed),False)
    full = {k:exchange(old,fixed,v,d) for k,v in seq.items()}
    counts = {k:len(v[1]) for k,v in full.items()}
    common = min(counts.values())
    same = {w:min(n for (a,_),n in counts.items() if a==w) for w in widths}
    usable = np.logical_and.reduce([~fixed[v] for v in seq.values()])
    return {"full":full,
            "within":{k:exchange(old,fixed,v,d,same[k[0]]) for k,v in seq.items()},
            "all_nine":{k:exchange(old,fixed,v,d,common) for k,v in seq.items()},
            "same_centers":{k:exchange(old,fixed,v[usable],d) for k,v in seq.items()}}


def regions(tracks,w_rx,code="floor"):
    """D27-R. First round of ONE_FILL. Four nominations share a common time axis."""
    if len(tracks)!=4:
        raise ValueError("J14/RX/RMS/MORPH required")
    x = score(w_rx)
    count = np.sum([top(score(v,len(x)),code) for v in tracks],axis=0)
    k = int(top(x,code).sum())
    p = peak_ids(count>0,x)
    p = p[np.lexsort((p,-x[p]))][:k]
    return p,count[p]>=2


def zoom_votes(width30,other,n):
    p,q = ids(width30,n),ids(other,n)
    if p.shape!=q.shape:
        raise ValueError("one vote per common center")
    return p,p==q


def factorial(base,strength,fixed,parents,offers,agreement,code="floor"):
    """2x2, matched prefixes, and two random controls for the strict cell.
    Return private (new mask, donor/recipient pairs, per-offer stage) per cell.
    """
    b = score(base)
    old = top(b,code)
    fixed = mask(fixed,len(b))
    z = ids(offers,len(b))
    agree = mask(agreement,len(z))
    dst = {"raw":z,"agree":z[agree]}
    src = {k:donors(b,strength,fixed,parents,k=="edge",code) for k in ("legacy","edge")}
    cells = {(m,n):exchange(old,fixed,v,d) for m,v in dst.items() for n,d in src.items()}
    k = min(len(e[1]) for e in cells.values())
    common = {(m,n):exchange(old,fixed,v,d,k) for m,v in dst.items() for n,d in src.items()}
    rng = np.random.default_rng(2701)
    # Hold the opposite side fixed. Allow all legal first-round targets for the
    # ungated recipient null, all eligible legacy donors for the donor null.
    legal = z[~(old[z]|fixed[z])]
    random_in = rng.permutation(legal)
    random_out = rng.permutation(src["legacy"])
    null = {"entry":exchange(old,fixed,random_in,src["edge"],k),
            "donor":exchange(old,fixed,dst["agree"],random_out,k)}
    if any(len(v[1])!=k for v in (*common.values(),*null.values())):
        raise RuntimeError("unmatched payments")
    return cells,common,null


def score_swaps(base, fixed, parents, entries):
    """A27 only. Admit an edit only if the new floor set changes exactly as charged."""
    x = score(base)
    lock = mask(fixed,len(x))
    p = ids(entries,len(x))
    if len(p)>4:
        raise ValueError("four disjoint proposals at most")
    d = list(donors(x,x,lock,parents,True))
    original = top(x)
    old, out, log = original.copy(), x.copy(), []
    for t in p:
        if old[t] or lock[t]:
            log.append((int(t),None,"blocked"))
            continue
        # Try only the weakest strict donor. Do not shop for a better tie.
        i = next((i for i,j in enumerate(d) if out[j]>out[t]),None)
        if i is None:
            log.append((int(t),None,"no_strict_donor"))
            continue
        j = int(d[i])
        proposed = old.copy()
        proposed[j],proposed[t] = False,True
        out[t],out[j] = out[j],out[t]
        if np.array_equal(top(out),proposed):
            old = proposed
            d.pop(i)
            log.append((int(t),j,"paid"))
        else:
            out[t],out[j] = out[j],out[t]
            log.append((int(t),j,"tie_revert"))
    if (not np.array_equal(np.sort(x),np.sort(out)) or not np.array_equal(x[lock],out[lock])
            or not np.array_equal(x==x.max(),out==out.max()) or not np.array_equal(top(out),old)):
        raise RuntimeError("A27 score ledger")
    return out,log
